import argparse
import csv
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch


def add_path(path):
    if not path:
        return
    path = str(Path(path).resolve())
    if path not in sys.path:
        sys.path.insert(0, path)


def parse_input_size(text):
    vals = [int(v.strip()) for v in text.split(',')]
    if len(vals) == 3:
        return (1, vals[0], vals[1], vals[2])
    if len(vals) == 4:
        return tuple(vals)
    raise ValueError('--input_size must be C,H,W or N,C,H,W')


def count_params(model):
    return sum(p.numel() for p in model.parameters()) / 1e6


def extract_state_dict(ckpt, param_key='auto'):
    if param_key and param_key != 'auto':
        return ckpt if param_key == 'none' else ckpt[param_key]
    if isinstance(ckpt, dict):
        for key in ['params_ema', 'params', 'model', 'state_dict', 'net', 'net_g']:
            if key in ckpt and isinstance(ckpt[key], dict):
                return ckpt[key]
    return ckpt


def maybe_load_checkpoint(model, checkpoint, param_key='auto', strict=False):
    if not checkpoint:
        return
    if not os.path.exists(checkpoint):
        print(f'[load] checkpoint not found, skip loading weights: {checkpoint}')
        return
    ckpt = torch.load(checkpoint, map_location='cpu')
    state = extract_state_dict(ckpt, param_key)
    cleaned = {}
    for k, v in state.items():
        cleaned[k[len('module.'):] if k.startswith('module.') else k] = v
    missing, unexpected = model.load_state_dict(cleaned, strict=strict)
    if missing or unexpected:
        print(f'[load] missing={len(missing)}, unexpected={len(unexpected)}')


def build_swinir(method):
    repo = method.get('repo_root')
    add_path(repo)
    args = method.get('args', {})
    module = importlib.import_module(args.get('module', 'models.network_swinir'))
    cls = getattr(module, args.get('class_name', 'SwinIR'))
    task = args.get('task', 'classical_sr')
    scale = int(args.get('scale', 4))
    if task != 'classical_sr':
        raise ValueError('This SwinIR adapter is intended for KAIR classical_sr x4 models.')
    return cls(
        upscale=scale,
        in_chans=3,
        img_size=int(args.get('img_size', args.get('training_patch_size', 64))),
        window_size=int(args.get('window_size', 8)),
        img_range=1.,
        depths=args.get('depths', [6, 6, 6, 6, 6, 6]),
        embed_dim=int(args.get('embed_dim', 180)),
        num_heads=args.get('num_heads', [6, 6, 6, 6, 6, 6]),
        mlp_ratio=float(args.get('mlp_ratio', 2)),
        upsampler=args.get('upsampler', 'pixelshuffle'),
        resi_connection=args.get('resi_connection', '1conv'),
    )


def build_edsr_or_rdn(method, model_name):
    repo = Path(method.get('repo_root', '.')).resolve()
    add_path(repo)
    add_path(repo / 'src')
    args_dict = {
        'scale': [int(method.get('args', {}).get('scale', 4))],
        'rgb_range': int(method.get('args', {}).get('rgb_range', 1)),
        'n_colors': int(method.get('args', {}).get('n_colors', 3)),
        'n_resblocks': int(method.get('args', {}).get('n_resblocks', 16)),
        'n_feats': int(method.get('args', {}).get('n_feats', 64)),
        'res_scale': float(method.get('args', {}).get('res_scale', 1.0)),
        'G0': int(method.get('args', {}).get('G0', 64)),
        'RDNkSize': int(method.get('args', {}).get('RDNkSize', 3)),
        'RDNconfig': method.get('args', {}).get('RDNconfig', 'B'),
    }
    module = importlib.import_module(f'model.{model_name.lower()}')
    return module.make_model(SimpleNamespace(**args_dict))


def build_basicsr_yaml(method):
    repo = method.get('repo_root')
    add_path(repo)
    import yaml
    with open(method['opt'], 'r', encoding='utf-8') as f:
        opt = yaml.safe_load(f)
    from basicsr.archs import build_network
    return build_network(opt['network_g'])


def build_import_class(method):
    repo = method.get('repo_root')
    add_path(repo)
    add_path(Path(repo) / 'src' if repo else None)
    args = method.get('args', {})
    module = importlib.import_module(args['module'])
    cls = getattr(module, args['class_name'])
    return cls(**args.get('init_kwargs', {}))


def build_model(method):
    adapter = method['adapter'].lower()
    if adapter == 'swinir':
        return build_swinir(method)
    if adapter == 'edsr':
        return build_edsr_or_rdn(method, 'edsr')
    if adapter == 'rdn':
        return build_edsr_or_rdn(method, 'rdn')
    if adapter == 'basicsr_yaml':
        return build_basicsr_yaml(method)
    if adapter == 'import_class':
        return build_import_class(method)
    raise ValueError(f'Unknown adapter: {adapter}')


def measure_flops(model, x, device):
    model = model.eval().to(device)
    x = x.to(device)
    try:
        from fvcore.nn import FlopCountAnalysis
        flops = FlopCountAnalysis(model, x).total()
        return flops / 1e9, 'fvcore'
    except Exception as fvcore_error:
        try:
            from thop import profile
            flops, _ = profile(model, inputs=(x,), verbose=False)
            return flops / 1e9, 'thop'
        except Exception as thop_error:
            print(f'[flops] unavailable: fvcore={fvcore_error}; thop={thop_error}')
            return None, 'none'


@torch.no_grad()
def measure_runtime_memory(model, x, device, warmup=10, repeat=50):
    model.eval().to(device)
    x = x.to(device)
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        for _ in range(warmup):
            _ = model(x)
        torch.cuda.synchronize(device)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeat):
            _ = model(x)
        end.record()
        torch.cuda.synchronize(device)
        ms = start.elapsed_time(end) / repeat
        mem = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        return ms, mem
    for _ in range(warmup):
        _ = model(x)
    t0 = time.perf_counter()
    for _ in range(repeat):
        _ = model(x)
    ms = (time.perf_counter() - t0) * 1000.0 / repeat
    return ms, None


def profile_one(method, input_size, device, warmup, repeat):
    torch.backends.cudnn.benchmark = True
    model = build_model(method)
    maybe_load_checkpoint(
        model,
        method.get('checkpoint'),
        method.get('param_key', 'auto'),
        bool(method.get('strict_load', False)),
    )
    model.eval()
    x = torch.randn(*input_size)
    params_m = count_params(model)

    flops_model = build_model(method)
    maybe_load_checkpoint(
        flops_model,
        method.get('checkpoint'),
        method.get('param_key', 'auto'),
        bool(method.get('strict_load', False)),
    )
    flops_g, flops_backend = measure_flops(flops_model, x, device)
    del flops_model
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    runtime_model = build_model(method)
    maybe_load_checkpoint(
        runtime_model,
        method.get('checkpoint'),
        method.get('param_key', 'auto'),
        bool(method.get('strict_load', False)),
    )
    ms, mem_mb = measure_runtime_memory(runtime_model, x, device, warmup, repeat)
    return {
        'Method': method['name'],
        'Params (M)': params_m,
        'FLOPs (G)': flops_g,
        'FLOPs Backend': flops_backend,
        'Time (ms)': ms,
        'Memory (MB)': mem_mb,
        'PSNR (dB)': method.get('psnr'),
    }


def format_float(v, digits=3):
    if v is None or v == '':
        return ''
    return f'{float(v):.{digits}f}'


def write_outputs(rows, out_csv, out_md):
    fields = ['Method', 'Params (M)', 'FLOPs (G)', 'Time (ms)', 'Memory (MB)', 'PSNR (dB)', 'FLOPs Backend']
    with open(out_csv, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, '') for k in fields})

    with open(out_md, 'w', encoding='utf-8') as f:
        f.write('| Method | Params (M) | FLOPs (G) | Time (ms) | Memory (MB) | PSNR (dB) |\n')
        f.write('|---|---:|---:|---:|---:|---:|\n')
        for r in rows:
            f.write(
                f"| {r['Method']} | {format_float(r.get('Params (M)'), 3)} | "
                f"{format_float(r.get('FLOPs (G)'), 2)} | {format_float(r.get('Time (ms)'), 2)} | "
                f"{format_float(r.get('Memory (MB)'), 2)} | {format_float(r.get('PSNR (dB)'), 3)} |\n"
            )


def run_batch(args):
    with open(args.methods_json, 'r', encoding='utf-8') as f:
        cfg = json.load(f)
    methods = cfg['methods']
    rows = []
    for method in methods:
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            '--single_method_json',
            json.dumps(method, ensure_ascii=False),
            '--input_size',
            args.input_size,
            '--warmup',
            str(args.warmup),
            '--repeat',
            str(args.repeat),
            '--device',
            args.device,
        ]
        print(f"[batch] profiling {method['name']}")
        proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        print(proc.stdout)
        if proc.returncode != 0:
            rows.append({'Method': method['name'], 'Error': proc.stdout})
            continue
        marker = '===PROFILE_JSON===\n'
        rows.append(json.loads(proc.stdout.split(marker)[-1]))
    write_outputs(rows, args.out_csv, args.out_md)
    print(f'Saved CSV: {args.out_csv}')
    print(f'Saved Markdown: {args.out_md}')


def main():
    parser = argparse.ArgumentParser(description='Profile SR model Params/FLOPs/Time/Memory.')
    parser.add_argument('--methods_json', type=str, help='Batch JSON config.')
    parser.add_argument('--single_method_json', type=str, help='Internal single-method JSON.')
    parser.add_argument('--input_size', type=str, default='3,64,64', help='C,H,W or N,C,H,W LR input size.')
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'])
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--repeat', type=int, default=50)
    parser.add_argument('--out_csv', type=str, default='sr_complexity_table.csv')
    parser.add_argument('--out_md', type=str, default='sr_complexity_table.md')
    args = parser.parse_args()

    input_size = parse_input_size(args.input_size)
    device = torch.device(args.device if args.device == 'cpu' or torch.cuda.is_available() else 'cpu')

    if args.single_method_json:
        method = json.loads(args.single_method_json)
        row = profile_one(method, input_size, device, args.warmup, args.repeat)
        print('===PROFILE_JSON===')
        print(json.dumps(row, ensure_ascii=False))
        return

    if not args.methods_json:
        raise ValueError('Please provide --methods_json or --single_method_json.')
    run_batch(args)


if __name__ == '__main__':
    main()
