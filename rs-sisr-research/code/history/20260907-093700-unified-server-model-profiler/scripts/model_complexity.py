#!/usr/bin/env python3
"""Reproducible complexity profiler for BasicSR super-resolution generators.

The profiler keeps three quantities separate:

1. native THOP MACs for registered modules such as Conv2d and Linear;
2. runtime-shape-derived MACs for PFA/SMM QK and attention-value products;
3. analytical FFT/IFFT FLOP estimates for EG-SFB FourierUnit modules.

FFT work is not literally a multiply-accumulate count.  The JSON therefore
reports MACs excluding FFT, estimated FLOPs including FFT, and a derived
MAC-equivalent value instead of silently calling all three the same metric.
Element-wise activations, indexing, concatenation, and residual additions are
not comprehensively counted and are disclosed in the output.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata
import io
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def _positive_ints(values: Iterable[int], name: str) -> Tuple[int, ...]:
    result = tuple(int(value) for value in values)
    if not result or any(value <= 0 for value in result):
        raise ValueError("{} dimensions must be positive.".format(name))
    return result


def attention_macs_from_shapes(
    *,
    batch_windows: int,
    heads: int,
    queries: int,
    head_dim: int,
    qk_keys: int,
    av_keys: int,
) -> Dict[str, int]:
    """Count QK and attention-value MACs from their actual tensor dimensions."""

    batch_windows, heads, queries, head_dim, qk_keys, av_keys = _positive_ints(
        (batch_windows, heads, queries, head_dim, qk_keys, av_keys),
        "attention",
    )
    qk_macs = batch_windows * heads * queries * qk_keys * head_dim
    av_macs = batch_windows * heads * queries * av_keys * head_dim
    return {
        "qk_macs": qk_macs,
        "av_macs": av_macs,
        "total_macs": qk_macs + av_macs,
    }


def real_fft_pair_flops(
    *, batch: int, channels: int, height: int, width: int
) -> float:
    """Estimate one rFFT2/irFFT2 pair using 2.5*N*log2(N) per transform."""

    batch, channels, height, width = _positive_ints(
        (batch, channels, height, width), "FFT"
    )
    spatial_points = height * width
    per_real_transform = 2.5 * spatial_points * math.log2(spatial_points)
    return float(2 * batch * channels * per_real_transform)


def combine_operation_counts(
    *, native_macs: float, attention_macs: float, fft_flops: float
) -> Dict[str, float]:
    """Combine literal MAC work and analytical FFT FLOPs without conflation."""

    values = (float(native_macs), float(attention_macs), float(fft_flops))
    if any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("operation counts must be finite and nonnegative.")
    macs_excluding_fft = values[0] + values[1]
    estimated_flops = 2.0 * macs_excluding_fft + values[2]
    return {
        "native_thop_macs": values[0],
        "custom_attention_macs": values[1],
        "fft_flops_estimate": values[2],
        "macs_excluding_fft": macs_excluding_fft,
        "estimated_flops": estimated_flops,
        "mac_equivalent_including_fft": estimated_flops / 2.0,
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _distribution_version(*names: str) -> Optional[str]:
    for name in names:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def _run_git(arguments: Sequence[str]) -> Optional[str]:
    try:
        completed = subprocess.run(
            ["git", *arguments],
            cwd=str(PROJECT_ROOT),
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    return completed.stdout.strip()


def git_provenance() -> Dict[str, Any]:
    status = _run_git(["status", "--short"])
    return {
        "repository_root": str(PROJECT_ROOT),
        "head": _run_git(["rev-parse", "HEAD"]),
        "branch": _run_git(["branch", "--show-current"]),
        "status_short": status,
        "clean": status == "" if status is not None else None,
    }


def load_yaml(path: Path) -> Dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("configuration root must be a mapping.")
    return dict(payload)


def extract_state_dict(checkpoint: Any, param_key: Optional[str]) -> Mapping[str, Any]:
    state = checkpoint
    if param_key:
        if not isinstance(state, Mapping) or param_key not in state:
            raise KeyError("checkpoint does not contain param key {!r}.".format(param_key))
        state = state[param_key]
    elif isinstance(state, Mapping):
        for candidate in ("params_ema", "params", "state_dict"):
            if candidate in state and isinstance(state[candidate], Mapping):
                state = state[candidate]
                break
    if not isinstance(state, Mapping) or not state:
        raise ValueError("selected checkpoint value is not a non-empty state dict.")
    if all(str(key).startswith("module.") for key in state):
        state = {str(key)[7:]: value for key, value in state.items()}
    return state


@contextlib.contextmanager
def _prepend_sys_paths(paths: Sequence[Path]):
    inserted: List[str] = []
    for path in reversed(paths):
        value = str(path.resolve())
        if value not in sys.path:
            sys.path.insert(0, value)
            inserted.append(value)
    try:
        yield
    finally:
        for value in inserted:
            if value in sys.path:
                sys.path.remove(value)


def build_model(
    config_path: Path,
    network_key: str,
    checkpoint_path: Optional[Path],
    param_key: Optional[str],
    strict: bool,
    additional_python_paths: Sequence[Path],
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    config = load_yaml(config_path)
    if network_key not in config or not isinstance(config[network_key], Mapping):
        raise KeyError("configuration does not contain mapping {!r}.".format(network_key))
    network = dict(config[network_key])
    if "type" not in network:
        raise KeyError("{} does not define a model type.".format(network_key))
    architecture = str(network.pop("type"))

    with _prepend_sys_paths([PROJECT_ROOT, *additional_python_paths]):
        import basicsr.archs  # noqa: F401
        from basicsr.utils.registry import ARCH_REGISTRY

        model = ARCH_REGISTRY.get(architecture)(**network)

    checkpoint_record: Optional[Dict[str, Any]] = None
    if checkpoint_path is not None:
        checkpoint_path = checkpoint_path.resolve()
        try:
            checkpoint = torch.load(
                str(checkpoint_path), map_location="cpu", weights_only=True
            )
        except TypeError:
            checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
        selected_key = param_key
        if selected_key is None:
            selected_key = config.get("path", {}).get("param_key_g")
        state = extract_state_dict(checkpoint, selected_key)
        incompatible = model.load_state_dict(state, strict=strict)
        missing = list(incompatible.missing_keys)
        unexpected = list(incompatible.unexpected_keys)
        if strict and (missing or unexpected):
            raise RuntimeError("strict checkpoint loading produced incompatible keys.")
        checkpoint_record = {
            "path": str(checkpoint_path),
            "sha256": sha256_file(checkpoint_path),
            "param_key": selected_key,
            "strict": strict,
            "missing_keys": missing,
            "unexpected_keys": unexpected,
        }

    return model, {
        "architecture": architecture,
        "network_key": network_key,
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
        "network_options": {"type": architecture, **network},
        "checkpoint": checkpoint_record,
    }


class RuntimeOperationCollector:
    """Collect custom attention and FFT dimensions during one real forward."""

    def __init__(self, model: torch.nn.Module):
        self.attention_events: List[Dict[str, Any]] = []
        self.fft_events: List[Dict[str, Any]] = []
        self.handles: List[Any] = []
        names = {id(module): name for name, module in model.named_modules()}
        for module in model.modules():
            class_name = module.__class__.__name__
            module_name = names.get(id(module), class_name)
            if class_name == "WindowAttention":
                self.handles.append(
                    module.register_forward_pre_hook(
                        self._attention_hook(module_name), with_kwargs=True
                    )
                )
            elif class_name == "FourierUnit":
                self.handles.append(
                    module.register_forward_pre_hook(self._fft_hook(module_name))
                )

    def _attention_hook(self, module_name: str):
        def hook(module: torch.nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]):
            if not args:
                raise RuntimeError("WindowAttention hook did not receive qkvp.")
            qkvp = args[0]
            if qkvp.ndim != 3 or qkvp.shape[-1] % 4:
                raise RuntimeError("unexpected WindowAttention qkvp shape.")
            pfa_indices = kwargs.get("pfa_indices")
            shift = int(kwargs.get("shift", 0))
            if pfa_indices is None and len(args) >= 3:
                pfa_indices = args[2]
            if pfa_indices is None:
                raise RuntimeError("WindowAttention hook did not receive pfa_indices.")

            batch_windows, queries, packed_channels = map(int, qkvp.shape)
            channels = packed_channels // 4
            heads = int(module.num_heads)
            if channels % heads:
                raise RuntimeError("attention channels are not divisible by heads.")
            incoming = pfa_indices[shift]
            qk_keys = queries if incoming is None else int(incoming.shape[-1])
            configured_topk = int(module.topk)
            av_keys = min(qk_keys, configured_topk) if configured_topk < queries else qk_keys
            counts = attention_macs_from_shapes(
                batch_windows=batch_windows,
                heads=heads,
                queries=queries,
                head_dim=channels // heads,
                qk_keys=qk_keys,
                av_keys=av_keys,
            )
            self.attention_events.append(
                {
                    "module": module_name,
                    "shift": shift,
                    "batch_windows": batch_windows,
                    "heads": heads,
                    "queries": queries,
                    "head_dim": channels // heads,
                    "qk_keys": qk_keys,
                    "av_keys": av_keys,
                    "qk_mode": "dense" if qk_keys == queries else "sparse_smm",
                    "av_mode": "dense" if av_keys == queries else "sparse_smm",
                    **counts,
                }
            )

        return hook

    def _fft_hook(self, module_name: str):
        def hook(module: torch.nn.Module, args: Tuple[Any, ...]):
            del module
            if not args or args[0].ndim != 4:
                raise RuntimeError("unexpected FourierUnit input shape.")
            batch, channels, height, width = map(int, args[0].shape)
            self.fft_events.append(
                {
                    "module": module_name,
                    "input_shape": [batch, channels, height, width],
                    "rfft2_count": 1,
                    "irfft2_count": 1,
                    "estimated_flops": real_fft_pair_flops(
                        batch=batch,
                        channels=channels,
                        height=height,
                        width=width,
                    ),
                }
            )

        return hook

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def _missing_module_types(raw_diagnostics: str) -> List[str]:
    clean = ANSI_ESCAPE.sub("", raw_diagnostics)
    return sorted(set(re.findall(r"Cannot find rule for <class '([^']+)'>", clean)))


def profile_operations(
    model: torch.nn.Module, input_tensor: torch.Tensor
) -> Tuple[Dict[str, Any], torch.Tensor]:
    try:
        from thop import profile as thop_profile
    except ImportError as error:
        raise RuntimeError(
            "ultralytics-thop is required; install it with "
            "`python -m pip install ultralytics-thop==2.1.6`."
        ) from error

    collector = RuntimeOperationCollector(model)
    diagnostics = io.StringIO()
    try:
        with torch.inference_mode(), contextlib.redirect_stdout(diagnostics), contextlib.redirect_stderr(diagnostics):
            native_macs, thop_parameters = thop_profile(
                model, inputs=(input_tensor,), verbose=True
            )
    finally:
        collector.close()

    with torch.inference_mode():
        output = model(input_tensor)
    if isinstance(output, (tuple, list)):
        output_tensor = output[0]
    else:
        output_tensor = output
    if not isinstance(output_tensor, torch.Tensor):
        raise TypeError("model output is not a tensor.")

    attention_macs = sum(event["total_macs"] for event in collector.attention_events)
    fft_flops = sum(event["estimated_flops"] for event in collector.fft_events)
    totals = combine_operation_counts(
        native_macs=float(native_macs),
        attention_macs=float(attention_macs),
        fft_flops=float(fft_flops),
    )
    raw = diagnostics.getvalue()
    qk_modes: Dict[str, int] = {}
    av_modes: Dict[str, int] = {}
    for event in collector.attention_events:
        qk_modes[event["qk_mode"]] = qk_modes.get(event["qk_mode"], 0) + 1
        av_modes[event["av_mode"]] = av_modes.get(event["av_mode"], 0) + 1

    return {
        "library": "ultralytics-thop",
        "native_macs": float(native_macs),
        "native_gmacs": float(native_macs) / 1e9,
        "thop_parameter_check": int(thop_parameters),
        "custom_attention": {
            "formula": "B_windows * heads * queries * keys * head_dim per matrix product",
            "events": collector.attention_events,
            "event_count": len(collector.attention_events),
            "qk_mode_counts": qk_modes,
            "av_mode_counts": av_modes,
            "total_macs": int(attention_macs),
            "total_gmacs": float(attention_macs) / 1e9,
        },
        "fft": {
            "status": "ANALYTICAL_ESTIMATE",
            "formula": "2.5*N*log2(N) FLOPs per real transform; one rFFT2 and one irFFT2 per event",
            "events": collector.fft_events,
            "event_count": len(collector.fft_events),
            "total_flops_estimate": float(fft_flops),
            "total_gflops_estimate": float(fft_flops) / 1e9,
        },
        "totals": {
            **totals,
            "native_thop_gmacs": totals["native_thop_macs"] / 1e9,
            "custom_attention_gmacs": totals["custom_attention_macs"] / 1e9,
            "fft_gflops_estimate": totals["fft_flops_estimate"] / 1e9,
            "gmacs_excluding_fft": totals["macs_excluding_fft"] / 1e9,
            "estimated_gflops": totals["estimated_flops"] / 1e9,
            "gmac_equivalent_including_fft": totals["mac_equivalent_including_fft"] / 1e9,
        },
        "unsupported_module_types": _missing_module_types(raw),
        "raw_thop_diagnostics": ANSI_ESCAPE.sub("", raw),
        "scope": {
            "one_mac_equals_two_flops": True,
            "fft_included_in_literal_macs": False,
            "elementwise_operations_comprehensively_counted": False,
            "excluded_examples": [
                "GELU and Sigmoid arithmetic",
                "tensor indexing and top-k selection",
                "concatenation and residual additions",
                "most element-wise routing and guidance arithmetic",
            ],
        },
    }, output_tensor


def profile_parameters(model: torch.nn.Module) -> Dict[str, Any]:
    try:
        from fvcore.nn import parameter_count, parameter_count_table
    except ImportError as error:
        raise RuntimeError(
            "fvcore is required; install it with "
            "`python -m pip install fvcore==0.1.5.post20221221`."
        ) from error
    counts = parameter_count(model)
    total = int(counts[""])
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {
        "library": "fvcore",
        "total": total,
        "trainable": int(trainable),
        "frozen": total - int(trainable),
        "million": total / 1e6,
        "table": parameter_count_table(model),
    }


def profile_latency(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    warmups: int,
    measurements: int,
) -> Optional[Dict[str, Any]]:
    if measurements == 0:
        return None
    if warmups < 0 or measurements < 0:
        raise ValueError("warmups and measurements must be nonnegative.")
    if input_tensor.device.type != "cuda":
        raise ValueError("formal synchronized latency measurement requires CUDA.")

    model.eval()
    with torch.inference_mode():
        for _ in range(warmups):
            model(input_tensor)
        torch.cuda.synchronize(input_tensor.device)
        torch.cuda.reset_peak_memory_stats(input_tensor.device)
        intervals_ms: List[float] = []
        for _ in range(measurements):
            torch.cuda.synchronize(input_tensor.device)
            start = time.perf_counter()
            output = model(input_tensor)
            torch.cuda.synchronize(input_tensor.device)
            intervals_ms.append(float((time.perf_counter() - start) * 1000.0))
        if isinstance(output, (tuple, list)):
            output = output[0]

    ordered = sorted(intervals_ms)
    p95 = ordered[math.ceil(0.95 * len(ordered)) - 1]
    total_seconds = sum(intervals_ms) / 1000.0
    return {
        "mode": "eval + inference_mode + FP32",
        "warmups": warmups,
        "measurements": measurements,
        "cuda_synchronization": "before and after every measured forward",
        "latency_ms_mean": statistics.mean(intervals_ms),
        "latency_ms_median": statistics.median(intervals_ms),
        "latency_ms_p95_nearest_rank": p95,
        "throughput_images_per_second": input_tensor.shape[0] * measurements / total_seconds,
        "peak_memory_allocated_bytes": int(torch.cuda.max_memory_allocated(input_tensor.device)),
        "peak_memory_reserved_bytes": int(torch.cuda.max_memory_reserved(input_tensor.device)),
        "raw_intervals_ms": intervals_ms,
        "finite_output": bool(torch.isfinite(output).all().item()),
    }


def environment_record(device: torch.device) -> Dict[str, Any]:
    gpu_name = None
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(device)
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "pyyaml": _distribution_version("PyYAML"),
        "fvcore": _distribution_version("fvcore"),
        "ultralytics_thop": _distribution_version("ultralytics-thop", "thop"),
        "device": str(device),
        "gpu_name": gpu_name,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
    }


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Profile BasicSR SR model parameters, MACs, estimated FLOPs, and optional CUDA latency."
    )
    parser.add_argument("--name", default="EBSFFormer")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--network-key", default="network_g")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--param-key")
    parser.add_argument("--non-strict", action="store_true")
    parser.add_argument("--input-height", type=int, default=64)
    parser.add_argument("--input-width", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--input-channels", type=int, default=3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--warmups", type=int, default=20)
    parser.add_argument(
        "--measurements",
        type=int,
        default=0,
        help="CUDA latency measurements; zero disables latency profiling.",
    )
    parser.add_argument("--smm-extension-dir", type=Path)
    parser.add_argument("--python-path", action="append", type=Path, default=[])
    parser.add_argument("--output-json", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    _positive_ints(
        (args.batch_size, args.input_channels, args.input_height, args.input_width),
        "input",
    )
    config_path = args.config.resolve()
    output_path = args.output_json.resolve()
    additional_paths = list(args.python_path)
    if args.smm_extension_dir is not None:
        additional_paths.insert(0, args.smm_extension_dir)

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")

    model, source = build_model(
        config_path=config_path,
        network_key=args.network_key,
        checkpoint_path=args.checkpoint,
        param_key=args.param_key,
        strict=not args.non_strict,
        additional_python_paths=additional_paths,
    )
    model = model.to(device).eval()
    input_tensor = torch.randn(
        args.batch_size,
        args.input_channels,
        args.input_height,
        args.input_width,
        device=device,
        dtype=torch.float32,
    )

    parameters = profile_parameters(model)
    operations, output = profile_operations(model, input_tensor)
    if operations["thop_parameter_check"] != parameters["total"]:
        raise RuntimeError(
            "THOP and fvcore parameter totals differ: {} != {}.".format(
                operations["thop_parameter_check"], parameters["total"]
            )
        )
    latency = profile_latency(
        model, input_tensor, args.warmups, args.measurements
    )

    script_path = Path(__file__).resolve()
    payload = {
        "schema_version": 2,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "name": args.name,
        "command": [sys.executable, str(script_path), *sys.argv[1:]],
        "provenance": {
            "git": git_provenance(),
            "script": str(script_path),
            "script_sha256": sha256_file(script_path),
        },
        "environment": environment_record(device),
        "source": source,
        "protocol": {
            "seed": args.seed,
            "input_shape": list(input_tensor.shape),
            "input_dtype": str(input_tensor.dtype),
            "output_shape": list(output.shape),
            "device": str(device),
            "batch_size": args.batch_size,
        },
        "parameters": parameters,
        "operations": operations,
        "latency": latency,
        "reporting_recommendation": {
            "macs_column": "operations.totals.gmac_equivalent_including_fft",
            "flops_column": "operations.totals.estimated_gflops",
            "required_marker": "analytical estimate; see counting scope",
            "do_not_describe_as": "exact hardware operation count",
        },
    }
    atomic_write_json(output_path, payload)

    totals = operations["totals"]
    summary = {
        "status": "COMPLETE",
        "output_json": str(output_path),
        "parameters_million": parameters["million"],
        "native_thop_gmacs": totals["native_thop_gmacs"],
        "custom_attention_gmacs": totals["custom_attention_gmacs"],
        "fft_gflops_estimate": totals["fft_gflops_estimate"],
        "gmacs_excluding_fft": totals["gmacs_excluding_fft"],
        "gmac_equivalent_including_fft": totals["gmac_equivalent_including_fft"],
        "estimated_gflops": totals["estimated_gflops"],
        "attention_events": operations["custom_attention"]["event_count"],
        "fft_pairs": operations["fft"]["event_count"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
