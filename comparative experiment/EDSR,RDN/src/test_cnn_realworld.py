import argparse
import glob
import importlib
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


def add_project_paths():
    script_dir = Path(__file__).resolve().parent
    candidates = [
        Path.cwd(),
        Path.cwd() / 'src',
        script_dir,
        script_dir / 'src',
        script_dir.parent,
        script_dir.parent / 'src',
    ]
    for path in candidates:
        if path.exists():
            path_str = str(path)
            if path_str not in sys.path:
                sys.path.insert(0, path_str)


def parse_args():
    parser = argparse.ArgumentParser(description='LQ-only real-world SR test for EDSR/RDN style CNN models.')
    parser.add_argument('--model', type=str, default='EDSR', choices=['EDSR', 'RDN'],
                        help='CNN SR architecture name.')
    parser.add_argument('--model_path', type=str, required=True, help='Path to trained .pt/.pth checkpoint.')
    parser.add_argument('--folder_lq', type=str, required=True, help='Folder containing real-world LQ images.')
    parser.add_argument('--save_dir', type=str, required=True, help='Folder to save SR images.')
    parser.add_argument('--scale', type=int, default=4, help='SR scale factor.')
    parser.add_argument('--rgb_range', type=int, default=1, choices=[1, 255],
                        help='Must match training. Use 1 for your modified configs if rgb_range was 1.')
    parser.add_argument('--n_colors', type=int, default=3)
    parser.add_argument('--n_resblocks', type=int, default=16, help='EDSR residual blocks.')
    parser.add_argument('--n_feats', type=int, default=64, help='Feature channels.')
    parser.add_argument('--res_scale', type=float, default=1.0)
    parser.add_argument('--G0', type=int, default=64, help='RDN filters.')
    parser.add_argument('--RDNkSize', type=int, default=3, help='RDN kernel size.')
    parser.add_argument('--RDNconfig', type=str, default='B', choices=['A', 'B'], help='RDN config.')
    parser.add_argument('--param_key', type=str, default='auto',
                        help='Checkpoint key: auto, params, params_ema, model, state_dict, or none.')
    parser.add_argument('--suffix', type=str, default='', help='Optional suffix before .png, e.g. _EDSR.')
    parser.add_argument('--cpu', action='store_true')
    return parser.parse_args()


def import_model_module(model_name):
    add_project_paths()
    name = model_name.lower()
    candidates = [f'model.{name}', name]
    last_error = None
    for module_name in candidates:
        try:
            return importlib.import_module(module_name)
        except Exception as exc:
            last_error = exc
    raise ImportError(f'Cannot import {model_name}. Run this script from the EDSR/RDN project root. Last error: {last_error}')


def build_model(args):
    args.scale = [args.scale]
    module = import_model_module(args.model)
    if hasattr(module, 'make_model'):
        model = module.make_model(args)
    else:
        model = getattr(module, args.model)(args)
    return model


def normalize_state_dict(ckpt, param_key='auto'):
    if param_key != 'auto':
        if param_key == 'none':
            state = ckpt
        else:
            state = ckpt[param_key]
    else:
        state = ckpt
        for key in ['params_ema', 'params', 'model', 'state_dict']:
            if isinstance(ckpt, dict) and key in ckpt:
                state = ckpt[key]
                break

    if not isinstance(state, dict):
        raise TypeError('Checkpoint does not contain a valid state_dict.')

    cleaned = {}
    for key, value in state.items():
        if key.startswith('module.'):
            key = key[len('module.'):]
        cleaned[key] = value
    return cleaned


def load_checkpoint(model, model_path, param_key='auto'):
    ckpt = torch.load(model_path, map_location='cpu')
    state = normalize_state_dict(ckpt, param_key)
    try:
        model.load_state_dict(state, strict=True)
    except Exception as exc:
        print(f'[Warning] strict=True failed: {exc}')
        print('[Warning] retrying with strict=False.')
        model.load_state_dict(state, strict=False)
    return model


def read_image(path, rgb_range):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f'Failed to read image: {path}')
    img = img[:, :, [2, 1, 0]].astype(np.float32) / 255.0
    if rgb_range == 255:
        img *= 255.0
    tensor = torch.from_numpy(np.transpose(img, (2, 0, 1))).unsqueeze(0)
    return tensor


def tensor_to_bgr_image(tensor, rgb_range):
    arr = tensor.squeeze(0).detach().float().cpu().clamp(0, rgb_range).numpy()
    if rgb_range == 255:
        arr = arr / 255.0
    arr = np.transpose(arr, (1, 2, 0))[:, :, [2, 1, 0]]
    return (arr * 255.0).round().astype(np.uint8)


@torch.no_grad()
def main():
    args = parse_args()
    device = torch.device('cpu' if args.cpu or not torch.cuda.is_available() else 'cuda')
    os.makedirs(args.save_dir, exist_ok=True)

    print(f'Using device: {device}')
    print(f'Building {args.model} x{args.scale}')
    model = build_model(args)
    model = load_checkpoint(model, args.model_path, args.param_key)
    model.eval().to(device)

    patterns = ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tif', '*.tiff']
    paths = []
    for pattern in patterns:
        paths.extend(glob.glob(os.path.join(args.folder_lq, pattern)))
    paths = sorted(paths)
    if not paths:
        raise FileNotFoundError(f'No images found in {args.folder_lq}')

    print(f'Found {len(paths)} images.')
    for idx, path in enumerate(paths, 1):
        stem = Path(path).stem
        lq = read_image(path, args.rgb_range).to(device)
        sr = model(lq)
        out = tensor_to_bgr_image(sr, args.rgb_range)
        save_path = os.path.join(args.save_dir, f'{stem}{args.suffix}.png')
        cv2.imwrite(save_path, out)
        if idx % 20 == 0 or idx == len(paths):
            print(f'[{idx}/{len(paths)}] saved {save_path}')

    print(f'Done. SR images saved to: {args.save_dir}')


if __name__ == '__main__':
    main()
