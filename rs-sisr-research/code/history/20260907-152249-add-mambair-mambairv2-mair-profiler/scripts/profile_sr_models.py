#!/usr/bin/env python3
"""Unified, auditable efficiency profiler for x4 super-resolution models.

The public ``run`` command launches one fresh child process per model.  This is
intentional: comparison repositories often expose modules with the same names
(notably ``basicsr``), and CUDA peak-memory measurements must not inherit state
from a previously profiled model.

Formal paper defaults are defined in the YAML manifest, not in model-specific
scripts.  Raw JSON retains the timing samples, hashes, environment, checkpoint
compatibility, and operation-counting scope used to produce the summary CSV.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import importlib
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
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import torch
import yaml
from torch import nn
from torch.nn import functional as F


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = Path(__file__).resolve()
ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
SUMMARY_FIELDS = (
    "method",
    "params_m",
    "macs_g",
    "flops_g",
    "median_latency_ms",
    "p95_latency_ms",
    "peak_memory_allocated_mib",
    "peak_memory_reserved_mib",
    "throughput_images_per_s",
    "gpu",
    "torch_version",
    "cuda_build",
    "cudnn_version",
    "checkpoint_sha256",
    "counting_profile",
    "status",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary)
        raise


def _package_version(*names: str) -> Optional[str]:
    for name in names:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def git_provenance(path: Optional[Path]) -> Dict[str, Any]:
    if path is None:
        return {"repository_root": None, "head": None, "status_short": None, "clean": None}
    try:
        root = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--show-toplevel"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        head = subprocess.run(
            ["git", "-C", root, "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", root, "status", "--short"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        return {"repository_root": root, "head": head, "status_short": status, "clean": status == ""}
    except (FileNotFoundError, subprocess.CalledProcessError):
        return {"repository_root": None, "head": None, "status_short": None, "clean": None}


def _expand(value: Any, roots: Mapping[str, str]) -> Any:
    if isinstance(value, str):
        expanded = os.path.expandvars(value)
        for key, replacement in roots.items():
            expanded = expanded.replace("{" + key + "}", replacement)
        return expanded
    if isinstance(value, list):
        return [_expand(item, roots) for item in value]
    if isinstance(value, Mapping):
        return {key: _expand(item, roots) for key, item in value.items()}
    return value


def _resolve_path(value: Optional[str], base: Path) -> Optional[Path]:
    if value in (None, ""):
        return None
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def load_manifest(path: Path) -> Dict[str, Any]:
    path = path.resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError("manifest root must be a mapping")
    roots_raw = raw.get("roots", {})
    if not isinstance(roots_raw, Mapping):
        raise ValueError("roots must be a mapping")
    roots = {str(key): os.path.expandvars(str(value)) for key, value in roots_raw.items()}
    roots["project_root"] = str(PROJECT_ROOT)
    expanded = _expand(dict(raw), roots)
    expanded["_manifest_path"] = str(path)
    return expanded


def validate_manifest(
    payload: Mapping[str, Any],
    check_files: bool = True,
    only_labels: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    protocol = payload.get("protocol")
    models = payload.get("models")
    if not isinstance(protocol, Mapping):
        raise ValueError("manifest.protocol must be a mapping")
    if not isinstance(models, list) or not models:
        raise ValueError("manifest.models must be a non-empty list")

    normalized_protocol = dict(protocol)
    for key in ("batch_size", "input_channels", "input_height", "input_width", "measurements"):
        value = int(normalized_protocol.get(key, 0))
        if value <= 0:
            raise ValueError(f"protocol.{key} must be positive")
        normalized_protocol[key] = value
    warmups = int(normalized_protocol.get("warmups", -1))
    if warmups < 0:
        raise ValueError("protocol.warmups must be nonnegative")
    normalized_protocol["warmups"] = warmups
    normalized_protocol["seed"] = int(normalized_protocol.get("seed", 10))
    if str(normalized_protocol.get("dtype", "fp32")).lower() != "fp32":
        raise ValueError("formal suite currently requires protocol.dtype: fp32")
    normalized_protocol["dtype"] = "fp32"

    base = Path(str(payload["_manifest_path"])).parent
    labels = set()
    normalized_models: List[Dict[str, Any]] = []
    valid_adapters = {"edsr", "rdn", "swinir", "fat", "basicsr_yaml"}
    selected = set(only_labels) if only_labels is not None else None
    valid_profiles = {"plain", "swinir", "rgt", "fat", "ebsfformer", "mamba_fvcore"}
    for index, item in enumerate(models):
        if not isinstance(item, Mapping):
            raise ValueError(f"models[{index}] must be a mapping")
        model = dict(item)
        if not bool(model.get("enabled", True)):
            continue
        label = str(model.get("label", "")).strip()
        if not label:
            raise ValueError(f"models[{index}].label is required")
        if label in labels:
            raise ValueError(f"duplicate model label: {label}")
        labels.add(label)
        adapter = str(model.get("adapter", ""))
        profile = str(model.get("counting_profile", "plain"))
        if adapter not in valid_adapters:
            raise ValueError(f"{label}: unsupported adapter {adapter!r}")
        if profile not in valid_profiles:
            raise ValueError(f"{label}: unsupported counting_profile {profile!r}")
        model["label"] = label
        model["adapter"] = adapter
        model["counting_profile"] = profile
        for key in ("project_root", "config", "checkpoint"):
            model[key] = _resolve_path(model.get(key), base)
        model["checkpoint_required"] = bool(model.get("checkpoint_required", True))
        model["strict"] = bool(model.get("strict", True))
        model["scale"] = int(model.get("scale", 4))
        if model["scale"] <= 0:
            raise ValueError(f"{label}: scale must be positive")
        if adapter in {"edsr", "rdn", "swinir", "fat"} and model["project_root"] is None:
            raise ValueError(f"{label}: project_root is required")
        if adapter == "basicsr_yaml" and model["config"] is None:
            raise ValueError(f"{label}: config is required")
        if model["checkpoint_required"] and model["checkpoint"] is None:
            raise ValueError(f"{label}: formal profiling requires a checkpoint")
        if check_files and (selected is None or label in selected):
            for key in ("project_root", "config"):
                candidate = model[key]
                if candidate is not None and not candidate.exists():
                    raise FileNotFoundError(f"{label}: {key} does not exist: {candidate}")
            checkpoint = model["checkpoint"]
            if checkpoint is not None and not checkpoint.is_file():
                raise FileNotFoundError(f"{label}: checkpoint does not exist: {checkpoint}")
        normalized_models.append(model)
    if not normalized_models:
        raise ValueError("manifest has no enabled models")
    if selected is not None:
        unknown = selected - {model["label"] for model in normalized_models}
        if unknown:
            raise KeyError(f"unknown enabled model labels: {sorted(unknown)}")
    return {
        "protocol": normalized_protocol,
        "models": normalized_models,
        "manifest_path": Path(str(payload["_manifest_path"])),
    }


@contextlib.contextmanager
def prepend_sys_path(path: Optional[Path]):
    inserted = None
    if path is not None:
        inserted = str(path)
        if inserted not in sys.path:
            sys.path.insert(0, inserted)
        else:
            inserted = None
    try:
        yield
    finally:
        if inserted is not None and inserted in sys.path:
            sys.path.remove(inserted)


def _edsr_args() -> SimpleNamespace:
    return SimpleNamespace(
        n_resblocks=16,
        n_feats=64,
        scale=[4],
        rgb_range=1,
        n_colors=3,
        res_scale=1,
    )


def _rdn_args() -> SimpleNamespace:
    return SimpleNamespace(scale=[4], G0=64, RDNkSize=3, RDNconfig="B", n_colors=3)


class FATPadCrop(nn.Module):
    def __init__(self, model: nn.Module, scale: int = 4):
        super().__init__()
        self.model = model
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        height, width = x.shape[-2:]
        pad_h = (12 - height % 12) % 12
        pad_w = (12 - width % 12) % 12
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        output = self.model(x)
        return output[..., : height * self.scale, : width * self.scale]


def _load_yaml_network(config_path: Path, network_key: str) -> Tuple[nn.Module, Dict[str, Any]]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, Mapping) or not isinstance(config.get(network_key), Mapping):
        raise ValueError(f"{config_path} does not contain mapping {network_key!r}")
    network = dict(config[network_key])
    architecture = str(network.pop("type"))
    import basicsr.archs  # noqa: F401
    from basicsr.utils.registry import ARCH_REGISTRY

    return ARCH_REGISTRY.get(architecture)(**network), {
        "architecture": architecture,
        "network_key": network_key,
        "network_options": {"type": architecture, **network},
    }


def build_model(spec: Mapping[str, Any]) -> Tuple[nn.Module, nn.Module, Dict[str, Any]]:
    """Return (runtime model, checkpoint target, source provenance)."""

    adapter = str(spec["adapter"])
    root = spec.get("project_root")
    source: Dict[str, Any] = {
        "adapter": adapter,
        "project_root": str(root) if root else None,
        "git": git_provenance(root),
    }
    with prepend_sys_path(root):
        if adapter == "edsr":
            module = importlib.import_module("model.edsr")
            model = module.make_model(_edsr_args())
            target = model
        elif adapter == "rdn":
            module = importlib.import_module("model.rdn")
            model = module.make_model(_rdn_args())
            target = model
        elif adapter == "swinir":
            from models.network_swinir import SwinIR

            model = SwinIR(
                upscale=4,
                in_chans=3,
                img_size=64,
                window_size=8,
                img_range=1.0,
                depths=[6, 6, 6, 6, 6, 6],
                embed_dim=180,
                num_heads=[6, 6, 6, 6, 6, 6],
                mlp_ratio=2,
                upsampler="pixelshuffle",
                resi_connection="1conv",
            )
            target = model
        elif adapter == "fat":
            from models.FAT import FAT

            target = FAT(input_size=72, scale=4)
            model = FATPadCrop(target, scale=4)
        elif adapter == "basicsr_yaml":
            config = Path(spec["config"])
            model, yaml_source = _load_yaml_network(config, str(spec.get("network_key", "network_g")))
            source.update(yaml_source)
            source["config"] = str(config)
            source["config_sha256"] = sha256_file(config)
            target = model
        else:  # guarded by validation
            raise ValueError(f"unsupported adapter: {adapter}")
    return model, target, source


def extract_state_dict(payload: Any, param_key: Optional[str]) -> Mapping[str, torch.Tensor]:
    selected = payload
    if param_key:
        if not isinstance(selected, Mapping) or param_key not in selected:
            raise KeyError(f"checkpoint does not contain param_key {param_key!r}")
        selected = selected[param_key]
    elif isinstance(selected, Mapping):
        for key in ("params_ema", "params", "state_dict", "model"):
            if isinstance(selected.get(key), Mapping):
                selected = selected[key]
                break
    if not isinstance(selected, Mapping) or not selected:
        raise ValueError("selected checkpoint object is not a non-empty state dict")
    state = {str(key): value for key, value in selected.items()}
    if all(key.startswith("module.") for key in state):
        state = {key[7:]: value for key, value in state.items()}
    return state


def load_checkpoint(target: nn.Module, spec: Mapping[str, Any]) -> Dict[str, Any]:
    checkpoint = spec.get("checkpoint")
    if checkpoint is None:
        return {"loaded": False, "path": None, "sha256": None}
    checkpoint = Path(checkpoint)
    try:
        payload = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    except (TypeError, RuntimeError):
        payload = torch.load(str(checkpoint), map_location="cpu")
    state = extract_state_dict(payload, spec.get("param_key"))
    expected = target.state_dict()
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    shape_mismatch = {
        key: {"checkpoint": list(state[key].shape), "model": list(expected[key].shape)}
        for key in set(state) & set(expected)
        if hasattr(state[key], "shape") and tuple(state[key].shape) != tuple(expected[key].shape)
    }
    strict = bool(spec.get("strict", True))
    if strict and (missing or unexpected or shape_mismatch):
        raise RuntimeError(
            f"strict checkpoint mismatch: missing={len(missing)}, "
            f"unexpected={len(unexpected)}, shape_mismatch={len(shape_mismatch)}"
        )
    incompatible = target.load_state_dict(state, strict=strict)
    return {
        "loaded": True,
        "path": str(checkpoint),
        "sha256": sha256_file(checkpoint),
        "param_key": spec.get("param_key"),
        "strict": strict,
        "missing_keys": missing or list(getattr(incompatible, "missing_keys", [])),
        "unexpected_keys": unexpected or list(getattr(incompatible, "unexpected_keys", [])),
        "shape_mismatch": shape_mismatch,
    }


def _add_ops(module: nn.Module, value: float) -> None:
    module.total_ops += torch.DoubleTensor([float(value)])


def _count_swinir_attention(module: nn.Module, inputs: Tuple[Any, ...], output: Any) -> None:
    del output
    x = inputs[0]
    batch_windows, tokens, channels = map(int, x.shape)
    _add_ops(module, 2 * batch_windows * tokens * tokens * channels)


def _count_rgt_window_attention(module: nn.Module, inputs: Tuple[Any, ...], output: Any) -> None:
    del output
    qkv, height, width = inputs[:3]
    _, batch, _, channels = map(int, qkv.shape)
    tokens = int(module.H_sp) * int(module.W_sp)
    batch_windows = batch * int(height) * int(width) // tokens
    _add_ops(module, 2 * batch_windows * tokens * tokens * channels)


def _count_rgt_recursive_attention(module: nn.Module, inputs: Tuple[Any, ...], output: Any) -> None:
    del output
    x, height, width = inputs[:3]
    batch, tokens, channels = map(int, x.shape)
    time_count = max(int(math.log(int(height) // 16, 4)), int(math.log(int(width) // 16, 4)), 2)
    scale = 4**time_count
    reduced_tokens = (int(height) // scale) * (int(width) // scale)
    _add_ops(module, batch * tokens * reduced_tokens * (int(module.cr) + channels))


def _count_fat_fourier(module: nn.Module, inputs: Tuple[Any, ...], output: Any) -> None:
    del output
    batch, channels, height, width = map(int, inputs[0].shape)
    points = height * width
    # rFFT + irFFT analytical FLOPs divided by 2 to form a MAC-equivalent.
    _add_ops(module, 2.5 * batch * channels * points * math.log2(points))


def _count_fat_sparse_attention(module: nn.Module, inputs: Tuple[Any, ...], output: Any) -> None:
    del output
    batch, channels, height, width = map(int, inputs[0].shape)
    length = height * width
    reduced = channels // int(module.reduction)
    quotient = length // int(module.chunk_size)
    buckets = min(quotient + quotient % 2, 64)
    padded = math.ceil(length / int(module.chunk_size)) * int(module.chunk_size)
    chunks = padded // int(module.chunk_size)
    lsh = batch * length * reduced * int(module.n_hashes) * (buckets // 2)
    scores = batch * int(module.n_hashes) * chunks * int(module.chunk_size) * (3 * int(module.chunk_size)) * reduced
    assembly = batch * int(module.n_hashes) * chunks * int(module.chunk_size) * (3 * int(module.chunk_size)) * channels
    _add_ops(module, lsh + scores + assembly)


def custom_ops_for(profile: str) -> Dict[type, Any]:
    if profile == "plain":
        return {}
    if profile == "swinir":
        from models.network_swinir import WindowAttention

        return {WindowAttention: _count_swinir_attention}
    if profile == "rgt":
        from basicsr.archs.rgt_arch import RG_SA, WindowAttention

        return {WindowAttention: _count_rgt_window_attention, RG_SA: _count_rgt_recursive_attention}
    if profile == "fat":
        from models.FAT import WindowAttention
        from models.FSSA import FourierSparseSelfAttention, SparseAttention

        return {
            WindowAttention: _count_swinir_attention,
            FourierSparseSelfAttention: _count_fat_fourier,
            SparseAttention: _count_fat_sparse_attention,
        }
    if profile in {"ebsfformer", "mamba_fvcore"}:
        return {}
    raise ValueError(f"unsupported counting profile: {profile}")


def _tensor_output(output: Any) -> torch.Tensor:
    if isinstance(output, (tuple, list)):
        output = output[0]
    if isinstance(output, Mapping):
        for key in ("output", "result", "sr"):
            if isinstance(output.get(key), torch.Tensor):
                output = output[key]
                break
    if not isinstance(output, torch.Tensor):
        raise TypeError(f"model output is not a tensor: {type(output)!r}")
    return output


def selective_scan_macs(
    *, batch: int, length: int, channels: int, state_size: int, with_d: bool = True
) -> int:
    """MAC-equivalent count used by the MambaIR/MaIR fvcore utilities."""
    dimensions = (batch, length, channels, state_size)
    if any(int(value) <= 0 for value in dimensions):
        raise ValueError("selective-scan dimensions must be positive")
    macs = 9 * int(batch) * int(length) * int(channels) * int(state_size)
    if with_d:
        macs += int(batch) * int(channels) * int(length)
    return macs


def _selective_scan_jit_handle(inputs: Sequence[Any], outputs: Sequence[Any]) -> int:
    del outputs
    input_shape = inputs[0].type().sizes()
    state_shape = inputs[2].type().sizes()
    if input_shape is None or state_shape is None or len(input_shape) != 3 or len(state_shape) < 2:
        raise RuntimeError("fvcore could not infer selective-scan tensor shapes")
    batch, channels, length = input_shape
    state_size = state_shape[1]
    if None in (batch, channels, length, state_size):
        raise RuntimeError("selective-scan trace contains dynamic dimensions")
    return selective_scan_macs(
        batch=int(batch),
        length=int(length),
        channels=int(channels),
        state_size=int(state_size),
        with_d=True,
    )


MAMBA_SCAN_OPS = (
    "prim::PythonOp.SelectiveScanFn",
    "prim::PythonOp.SelectiveScanMamba",
    "prim::PythonOp.SelectiveScanOflex",
    "prim::PythonOp.SelectiveScanCore",
    "prim::PythonOp.SelectiveScan",
    "prim::PythonOp.SelectiveScanCuda",
)


def critical_mamba_unsupported(unsupported: Mapping[str, int]) -> List[str]:
    return sorted(name for name in unsupported if "selectivescan" in name.replace("_", "").lower())


def profile_mamba_operations(
    model: nn.Module, tensor: torch.Tensor
) -> Tuple[Dict[str, Any], torch.Tensor]:
    try:
        from fvcore.nn import FlopCountAnalysis
    except ImportError as error:
        raise RuntimeError("mamba_fvcore requires fvcore==0.1.5.post20221221") from error

    handles = {name: _selective_scan_jit_handle for name in MAMBA_SCAN_OPS}
    analysis = FlopCountAnalysis(model, (tensor,)).set_op_handle(**handles)
    mac_equivalent = float(analysis.total())
    unsupported = {str(key): int(value) for key, value in analysis.unsupported_ops().items()}
    missing_scan = critical_mamba_unsupported(unsupported)
    if missing_scan:
        raise RuntimeError(
            "selective scan was not counted by fvcore: {}".format(", ".join(missing_scan))
        )
    by_operator = {str(key): float(value) for key, value in analysis.by_operator().items()}
    with torch.inference_mode():
        output = _tensor_output(model(tensor))
    parameter_total = sum(parameter.numel() for parameter in model.parameters())
    return {
        "library": "fvcore",
        "counting_profile": "mamba_fvcore",
        "native_macs": mac_equivalent,
        "native_gmacs": mac_equivalent / 1e9,
        "thop_parameter_check": int(parameter_total),
        "totals": {
            "gmac_equivalent_including_fft": mac_equivalent / 1e9,
            "estimated_gflops": 2.0 * mac_equivalent / 1e9,
        },
        "by_operator_mac_equivalent": by_operator,
        "unsupported_ops": unsupported,
        "unsupported_module_types": [],
        "uncalled_modules": sorted(str(name) for name in analysis.uncalled_modules()),
        "scope": {
            "one_mac_equals_two_flops": True,
            "fvcore_fused_multiply_add_interpreted_as_one_mac": True,
            "elementwise_operations_comprehensively_counted": False,
            "selective_scan_status": "ANALYTICAL_CUSTOM_OP",
            "selective_scan_formula": "9*B*L*D*N + B*D*L MAC-equivalent (with D skip)",
            "registered_python_ops": list(MAMBA_SCAN_OPS),
            "warning": "Inspect unsupported_ops and uncalled_modules in every server result before paper use.",
        },
        "custom_counting": "fvcore graph trace plus explicit selective-scan MAC-equivalent handle",
    }, output


def profile_operations(model: nn.Module, tensor: torch.Tensor, profile: str) -> Tuple[Dict[str, Any], torch.Tensor]:
    if profile == "mamba_fvcore":
        return profile_mamba_operations(model, tensor)
    if profile == "ebsfformer":
        # Direct script execution places ``scripts/`` rather than PROJECT_ROOT
        # on sys.path; package-style imports are used by pytest/import callers.
        try:
            from scripts.model_complexity import profile_operations as profile_ebsfformer
        except ModuleNotFoundError:
            from model_complexity import profile_operations as profile_ebsfformer

        operations, output = profile_ebsfformer(model, tensor)
        operations["counting_profile"] = profile
        return operations, output
    try:
        from thop import profile as thop_profile
    except ImportError as error:
        raise RuntimeError("install ultralytics-thop==2.1.6") from error
    diagnostics = io.StringIO()
    with torch.inference_mode(), contextlib.redirect_stdout(diagnostics), contextlib.redirect_stderr(diagnostics):
        macs, thop_params = thop_profile(
            model,
            inputs=(tensor,),
            custom_ops=custom_ops_for(profile),
            verbose=True,
        )
    with torch.inference_mode():
        output = _tensor_output(model(tensor))
    raw = ANSI_ESCAPE.sub("", diagnostics.getvalue())
    unsupported = sorted(set(re.findall(r"Cannot find rule for <class '([^']+)'>", raw)))
    return {
        "library": "ultralytics-thop",
        "counting_profile": profile,
        "native_macs": float(macs),
        "native_gmacs": float(macs) / 1e9,
        "thop_parameter_check": int(thop_params),
        "totals": {
            "gmac_equivalent_including_fft": float(macs) / 1e9,
            "estimated_gflops": 2.0 * float(macs) / 1e9,
        },
        "unsupported_module_types": unsupported,
        "raw_thop_diagnostics": raw,
        "scope": {
            "one_mac_equals_two_flops": True,
            "elementwise_operations_comprehensively_counted": False,
            "custom_attention_or_fft_profile": profile,
            "warning": "Unsupported container/custom types may be harmless when their child operations are counted; inspect raw diagnostics.",
        },
        "custom_counting": {
            "plain": "No manual operator additions.",
            "swinir": "Adds q-k and attention-v matrix products: 2*B_windows*tokens^2*channels MACs.",
            "rgt": "Adds window q-k/attention-v products and recursive global-attention products from runtime shapes.",
            "fat": "Adds window attention, sparse-hash attention, and an analytical rFFT/irFFT MAC-equivalent; FFT is not a literal MAC count.",
        }[profile],
    }, output


def profile_parameters(model: nn.Module) -> Dict[str, Any]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable, "million": total / 1e6}


def nearest_rank_p95(samples: Sequence[float]) -> float:
    if not samples:
        raise ValueError("latency samples cannot be empty")
    ordered = sorted(float(value) for value in samples)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def summarize_timing(samples_ms: Sequence[float], batch_size: int) -> Dict[str, float]:
    if not samples_ms or any(not math.isfinite(float(value)) or float(value) <= 0 for value in samples_ms):
        raise ValueError("latency samples must be finite and positive")
    total_seconds = sum(samples_ms) / 1000.0
    return {
        "latency_ms_mean": statistics.mean(samples_ms),
        "latency_ms_median": statistics.median(samples_ms),
        "latency_ms_p95_nearest_rank": nearest_rank_p95(samples_ms),
        "throughput_images_per_second": batch_size * len(samples_ms) / total_seconds,
    }


def profile_runtime(model: nn.Module, tensor: torch.Tensor, warmups: int, measurements: int) -> Dict[str, Any]:
    if tensor.device.type != "cuda":
        raise ValueError("formal runtime profiling requires a CUDA device")
    model.eval()
    with torch.inference_mode():
        for _ in range(warmups):
            model(tensor)
        torch.cuda.synchronize(tensor.device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(tensor.device)
        samples: List[float] = []
        output: Any = None
        for _ in range(measurements):
            torch.cuda.synchronize(tensor.device)
            start = time.perf_counter()
            output = model(tensor)
            torch.cuda.synchronize(tensor.device)
            samples.append((time.perf_counter() - start) * 1000.0)
    output = _tensor_output(output)
    allocated = int(torch.cuda.max_memory_allocated(tensor.device))
    reserved = int(torch.cuda.max_memory_reserved(tensor.device))
    return {
        "mode": "eval + inference_mode + FP32",
        "warmups": warmups,
        "measurements": measurements,
        "timer": "time.perf_counter synchronized before and after every forward",
        **summarize_timing(samples, int(tensor.shape[0])),
        "peak_memory_allocated_bytes": allocated,
        "peak_memory_allocated_mib": allocated / (1024**2),
        "peak_memory_reserved_bytes": reserved,
        "peak_memory_reserved_mib": reserved / (1024**2),
        "raw_intervals_ms": samples,
        "finite_output": bool(torch.isfinite(output).all().item()),
    }


def environment_record(device: torch.device) -> Dict[str, Any]:
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "pyyaml": _package_version("PyYAML"),
        "ultralytics_thop": _package_version("ultralytics-thop", "thop"),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "gpu_capability": list(torch.cuda.get_device_capability(device)) if device.type == "cuda" else None,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
    }


def configure_protocol(protocol: Mapping[str, Any]) -> torch.device:
    seed = int(protocol["seed"])
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(str(protocol.get("device", "cuda:0")))
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("formal suite requires an available CUDA GPU")
    return device


def profile_one(manifest_path: Path, label: str, output_path: Path) -> Dict[str, Any]:
    suite = validate_manifest(
        load_manifest(manifest_path), check_files=True, only_labels={label}
    )
    matches = [model for model in suite["models"] if model["label"] == label]
    if len(matches) != 1:
        raise KeyError(f"enabled model label not found exactly once: {label}")
    spec = matches[0]
    protocol = suite["protocol"]
    device = configure_protocol(protocol)
    model, target, source = build_model(spec)
    checkpoint = load_checkpoint(target, spec)
    source["checkpoint"] = checkpoint
    model = model.to(device).eval()
    tensor = torch.randn(
        protocol["batch_size"],
        protocol["input_channels"],
        protocol["input_height"],
        protocol["input_width"],
        dtype=torch.float32,
        device=device,
    )
    parameters = profile_parameters(model)
    operations, output = profile_operations(model, tensor, str(spec["counting_profile"]))
    if int(operations["thop_parameter_check"]) != int(parameters["total"]):
        raise RuntimeError(
            f"THOP parameter total {operations['thop_parameter_check']} != model total {parameters['total']}"
        )
    expected_shape = [protocol["batch_size"], 3, protocol["input_height"] * spec["scale"], protocol["input_width"] * spec["scale"]]
    if list(output.shape) != expected_shape:
        raise RuntimeError(f"unexpected output shape {list(output.shape)}; expected {expected_shape}")
    runtime = profile_runtime(model, tensor, protocol["warmups"], protocol["measurements"])
    payload = {
        "schema_version": 1,
        "status": "PASS",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": label,
        "command": [sys.executable, str(SCRIPT_PATH), *sys.argv[1:]],
        "provenance": {
            "manifest": str(manifest_path.resolve()),
            "manifest_sha256": sha256_file(manifest_path.resolve()),
            "script": str(SCRIPT_PATH),
            "script_sha256": sha256_file(SCRIPT_PATH),
        },
        "environment": environment_record(device),
        "source": source,
        "protocol": {
            **protocol,
            "input_shape": list(tensor.shape),
            "output_shape": list(output.shape),
            "scale": spec["scale"],
        },
        "parameters": parameters,
        "operations": operations,
        "runtime": runtime,
    }
    atomic_write_json(output_path.resolve(), payload)
    return payload


def result_row(payload: Mapping[str, Any]) -> Dict[str, Any]:
    operations = payload["operations"]["totals"]
    runtime = payload["runtime"]
    checkpoint = payload["source"]["checkpoint"]
    return {
        "method": payload["method"],
        "params_m": payload["parameters"]["million"],
        "macs_g": operations["gmac_equivalent_including_fft"],
        "flops_g": operations["estimated_gflops"],
        "median_latency_ms": runtime["latency_ms_median"],
        "p95_latency_ms": runtime["latency_ms_p95_nearest_rank"],
        "peak_memory_allocated_mib": runtime["peak_memory_allocated_mib"],
        "peak_memory_reserved_mib": runtime["peak_memory_reserved_mib"],
        "throughput_images_per_s": runtime["throughput_images_per_second"],
        "gpu": payload["environment"]["gpu_name"],
        "torch_version": payload["environment"]["torch"],
        "cuda_build": payload["environment"]["cuda_build"],
        "cudnn_version": payload["environment"]["cudnn"],
        "checkpoint_sha256": checkpoint["sha256"],
        "counting_profile": payload["operations"]["counting_profile"],
        "status": payload["status"],
    }


def write_summary(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary)
        raise


def reusable_result(path: Path, manifest_path: Path, label: str) -> bool:
    """Reuse only results produced by the exact current script and manifest."""
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return (
            payload.get("status") == "PASS"
            and payload.get("method") == label
            and payload.get("provenance", {}).get("manifest_sha256") == sha256_file(manifest_path.resolve())
            and payload.get("provenance", {}).get("script_sha256") == sha256_file(SCRIPT_PATH)
        )
    except (OSError, ValueError, TypeError):
        return False


def validate_result_cohort(payloads: Sequence[Mapping[str, Any]]) -> None:
    """Reject a final table that mixes GPUs or measurement protocols."""
    if not payloads:
        raise ValueError("result cohort cannot be empty")
    gpu_names = {item["environment"].get("gpu_name") for item in payloads}
    if len(gpu_names) != 1:
        raise RuntimeError(f"result cohort mixes GPU models: {sorted(str(x) for x in gpu_names)}")
    fields = ("dtype", "batch_size", "input_channels", "input_height", "input_width", "seed", "warmups", "measurements")
    signatures = {tuple(item["protocol"].get(field) for field in fields) for item in payloads}
    if len(signatures) != 1:
        raise RuntimeError("result cohort mixes measurement protocols")


def run_suite(manifest_path: Path, output_dir: Path, labels: Sequence[str], resume: bool) -> int:
    selected = set(labels)
    suite = validate_manifest(
        load_manifest(manifest_path),
        check_files=True,
        only_labels=selected if selected else None,
    )
    models = [model for model in suite["models"] if not selected or model["label"] in selected]
    output_dir = output_dir.resolve()
    raw_dir = output_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    results: List[Dict[str, Any]] = []
    payloads: List[Dict[str, Any]] = []
    for model in models:
        label = str(model["label"])
        output = raw_dir / (re.sub(r"[^A-Za-z0-9_.-]+", "_", label) + ".json")
        if not (resume and reusable_result(output, manifest_path, label)):
            command = [
                sys.executable,
                str(SCRIPT_PATH),
                "_one",
                "--manifest",
                str(manifest_path.resolve()),
                "--label",
                label,
                "--output-json",
                str(output),
            ]
            print(f"[RUN] {label}", flush=True)
            completed = subprocess.run(command, cwd=str(PROJECT_ROOT))
            if completed.returncode != 0:
                raise RuntimeError(f"profiling failed for {label} with exit code {completed.returncode}")
        payload = json.loads(output.read_text(encoding="utf-8"))
        payloads.append(payload)
        rows.append(result_row(payload))
        results.append({"method": label, "result_json": str(output), "sha256": sha256_file(output)})
    validate_result_cohort(payloads)
    write_summary(output_dir / "model_efficiency_summary.csv", rows)
    suite_record = {
        "schema_version": 1,
        "status": "PASS",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": sha256_file(manifest_path.resolve()),
        "script_sha256": sha256_file(SCRIPT_PATH),
        "results": results,
        "summary_csv": str(output_dir / "model_efficiency_summary.csv"),
    }
    atomic_write_json(output_dir / "suite_manifest.json", suite_record)
    print(f"[PASS] {len(rows)} models -> {output_dir / 'model_efficiency_summary.csv'}")
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified paper-ready SR model efficiency profiler")
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate = subparsers.add_parser("validate", help="validate manifest schema and referenced files")
    validate.add_argument("--manifest", required=True, type=Path)
    validate.add_argument("--model", action="append", default=[], help="validate only this label's files; repeatable")
    validate.add_argument("--skip-file-checks", action="store_true")
    run = subparsers.add_parser("run", help="profile enabled models in isolated child processes")
    run.add_argument("--manifest", required=True, type=Path)
    run.add_argument("--output-dir", required=True, type=Path)
    run.add_argument("--model", action="append", default=[], help="run only this label; repeatable")
    run.add_argument("--resume", action="store_true", help="reuse existing raw JSON files")
    one = subparsers.add_parser("_one", help=argparse.SUPPRESS)
    one.add_argument("--manifest", required=True, type=Path)
    one.add_argument("--label", required=True)
    one.add_argument("--output-json", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.command == "validate":
        selected = set(args.model)
        suite = validate_manifest(
            load_manifest(args.manifest),
            check_files=not args.skip_file_checks,
            only_labels=selected if selected else None,
        )
        labels = [item["label"] for item in suite["models"] if not selected or item["label"] in selected]
        print(json.dumps({"status": "VALID", "models": labels}, ensure_ascii=False))
        return 0
    if args.command == "run":
        return run_suite(args.manifest, args.output_dir, args.model, args.resume)
    if args.command == "_one":
        profile_one(args.manifest, args.label, args.output_json)
        return 0
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
