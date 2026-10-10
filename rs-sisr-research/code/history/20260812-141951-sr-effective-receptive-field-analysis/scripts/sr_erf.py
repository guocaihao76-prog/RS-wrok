#!/usr/bin/env python3
"""Measure and plot effective receptive fields for super-resolution models.

The protocol is inspired by the gradient aggregation used by the official
RepLKNet ERF utility, but is independently implemented for image SR. Raw
matrices and full provenance are always saved before a paper figure is drawn.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import importlib.util
import json
import math
import os
import platform
import random
import subprocess
import sys
import types
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml
from PIL import Image


IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"})
DEFAULT_LEVELS = (0.50, 0.80, 0.90, 0.95)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def select_sr_target(output: torch.Tensor, scale: int, mode: str = "center_block") -> torch.Tensor:
    """Return a scalar SR target without favoring one PixelShuffle phase."""
    if output.ndim != 4 or min(output.shape) <= 0:
        raise ValueError("output must have non-empty shape [B,C,H,W].")
    if scale <= 0:
        raise ValueError("scale must be positive.")
    height, width = output.shape[-2:]
    if mode == "center_pixel":
        return output[:, :, height // 2, width // 2].mean()
    if mode != "center_block":
        raise ValueError("target mode must be 'center_block' or 'center_pixel'.")
    if height < scale or width < scale:
        raise ValueError("output is smaller than the requested center block.")
    top = (height - scale) // 2
    left = (width - scale) // 2
    return output[:, :, top:top + scale, left:left + scale].mean()


def gradient_energy(input_grad: torch.Tensor, mode: str = "absolute") -> torch.Tensor:
    if input_grad.ndim != 4:
        raise ValueError("input_grad must have shape [B,C,H,W].")
    if mode == "absolute":
        values = input_grad.abs()
    elif mode == "positive":
        values = torch.relu(input_grad)
    elif mode == "squared":
        values = input_grad.square()
    else:
        raise ValueError("gradient mode must be absolute, positive, or squared.")
    return values.sum(dim=1)


def normalize_energy(energy: np.ndarray) -> np.ndarray:
    array = np.asarray(energy, dtype=np.float64)
    if array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError("energy must be a finite 2-D array.")
    if np.any(array < 0):
        raise ValueError("energy must be non-negative.")
    total = float(array.sum())
    if not total > 0:
        raise ValueError("zero-energy gradient map is invalid.")
    return array / total


def _radius_grid(shape: Tuple[int, int]) -> np.ndarray:
    height, width = shape
    cy, cx = (height - 1) / 2.0, (width - 1) / 2.0
    yy, xx = np.indices(shape, dtype=np.float64)
    return np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)


def _energy_radius(energy: np.ndarray, level: float) -> float:
    radius = _radius_grid(energy.shape).ravel()
    order = np.argsort(radius, kind="stable")
    cumulative = np.cumsum(energy.ravel()[order])
    index = min(int(np.searchsorted(cumulative, level, side="left")), len(order) - 1)
    return float(radius[order[index]])


def _center_square_side(energy: np.ndarray, level: float) -> int:
    height, width = energy.shape
    cy, cx = (height - 1) / 2.0, (width - 1) / 2.0
    yy, xx = np.indices(energy.shape, dtype=np.float64)
    chebyshev = np.maximum(np.abs(yy - cy), np.abs(xx - cx))
    radii = np.unique(chebyshev)
    for radius in radii:
        if float(energy[chebyshev <= radius].sum()) >= level:
            return int(min(2 * math.ceil(float(radius)) + 1, max(height, width)))
    return max(height, width)


def compute_erf_metrics(energy: np.ndarray, levels: Sequence[float] = DEFAULT_LEVELS) -> Dict[str, float]:
    normalized = normalize_energy(energy)
    if any(not 0 < level < 1 for level in levels):
        raise ValueError("all cumulative energy levels must lie in (0,1).")
    radius_grid = _radius_grid(normalized.shape)
    positive = normalized[normalized > 0]
    entropy = float(-(positive * np.log(positive)).sum())
    metrics: Dict[str, float] = {
        "entropy": entropy,
        "normalized_entropy": entropy / math.log(normalized.size),
        "rms_radius": float(np.sqrt((normalized * np.square(radius_grid)).sum())),
        "peak_y": int(np.unravel_index(np.argmax(normalized), normalized.shape)[0]),
        "peak_x": int(np.unravel_index(np.argmax(normalized), normalized.shape)[1]),
    }
    for level in levels:
        suffix = str(int(round(level * 100)))
        metrics["erf{}_radius_px".format(suffix)] = _energy_radius(normalized, level)
        metrics["erf{}_center_square_side_px".format(suffix)] = _center_square_side(normalized, level)
    return metrics


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def discover_images(data_root: Path, image_list: Optional[Path], limit: Optional[int]) -> List[Path]:
    root = data_root.resolve()
    if image_list:
        lines = [line.strip() for line in image_list.read_text(encoding="utf-8").splitlines()]
        paths = [(root / line).resolve() for line in lines if line and not line.startswith("#")]
    else:
        paths = sorted(path.resolve() for path in root.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES)
    if limit is not None:
        if limit <= 0:
            raise ValueError("num_images must be positive.")
        paths = paths[:limit]
    if not paths:
        raise FileNotFoundError("no input images were found.")
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing image(s): {}".format(missing[:3]))
    return paths


def load_image_tensor(path: Path, input_size: int) -> torch.Tensor:
    if input_size <= 0:
        raise ValueError("input_size must be positive.")
    with Image.open(path) as source:
        image = source.convert("RGB")
        width, height = image.size
        if min(width, height) < input_size:
            ratio = input_size / float(min(width, height))
            image = image.resize((math.ceil(width * ratio), math.ceil(height * ratio)), Image.Resampling.BICUBIC)
            width, height = image.size
        left = (width - input_size) // 2
        top = (height - input_size) // 2
        image = image.crop((left, top, left + input_size, top + input_size))
        array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array.transpose(2, 0, 1)).unsqueeze(0)


def _strip_module_prefix(state: Mapping[str, Any]) -> Dict[str, Any]:
    if state and all(str(key).startswith("module.") for key in state):
        return {str(key)[7:]: value for key, value in state.items()}
    return dict(state)


def extract_state_dict(checkpoint: Any, param_key: Optional[str]) -> Mapping[str, Any]:
    state = checkpoint
    if param_key:
        for key in param_key.split("."):
            if not isinstance(state, Mapping) or key not in state:
                raise KeyError("checkpoint does not contain param_key {!r}.".format(param_key))
            state = state[key]
    elif isinstance(state, Mapping):
        for candidate in ("params_ema", "params", "state_dict", "model"):
            if candidate in state and isinstance(state[candidate], Mapping):
                state = state[candidate]
                break
    if not isinstance(state, Mapping) or not state:
        raise ValueError("selected checkpoint object is not a non-empty state dict.")
    return _strip_module_prefix(state)


def _import_factory(specification: str):
    if ":" not in specification:
        raise ValueError("factory must use 'module:callable' syntax.")
    module_name, callable_name = specification.split(":", 1)
    module = importlib.import_module(module_name)
    factory = getattr(module, callable_name)
    if not callable(factory):
        raise TypeError("factory target is not callable.")
    return factory


def _install_import_stubs() -> None:
    """Allow architecture-only loading when optional profiling packages are absent."""
    if "fvcore" not in sys.modules and importlib.util.find_spec("fvcore") is None:
        fvcore = types.ModuleType("fvcore")
        fvcore_nn = types.ModuleType("fvcore.nn")
        fvcore_nn.FlopCountAnalysis = object
        fvcore_nn.parameter_count_table = lambda *args, **kwargs: ""
        fvcore.nn = fvcore_nn
        sys.modules["fvcore"] = fvcore
        sys.modules["fvcore.nn"] = fvcore_nn


@contextmanager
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


def build_model(entry: Mapping[str, Any], manifest_dir: Path, project_root: Path) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    python_paths = [project_root]
    python_paths.extend((manifest_dir / value).resolve() for value in entry.get("python_paths", []))
    smm_dir = entry.get("smm_extension_dir")
    if smm_dir:
        python_paths.insert(0, (manifest_dir / smm_dir).resolve() if not Path(smm_dir).is_absolute() else Path(smm_dir))
    with _prepend_sys_paths(python_paths):
        _install_import_stubs()
        if "config" in entry:
            config_path = Path(entry["config"])
            if not config_path.is_absolute():
                config_path = (project_root / config_path).resolve()
            config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            network = dict(config[entry.get("network_key", "network_g")])
            architecture = network.pop("type")
            import basicsr.archs  # noqa: F401
            from basicsr.utils.registry import ARCH_REGISTRY
            model = ARCH_REGISTRY.get(architecture)(**network)
            construction = {
                "kind": "basicsr_config",
                "config": str(config_path),
                "config_sha256": sha256_file(config_path),
                "architecture": architecture,
            }
        elif "factory" in entry:
            factory = _import_factory(str(entry["factory"]))
            model = factory(**dict(entry.get("factory_kwargs", {})))
            construction = {"kind": "factory", "factory": entry["factory"], "factory_kwargs": entry.get("factory_kwargs", {})}
        else:
            raise ValueError("each model needs either config or factory.")
        if not isinstance(model, torch.nn.Module):
            raise TypeError("model factory did not return torch.nn.Module.")
        checkpoint_path = Path(str(entry["checkpoint"]))
        if not checkpoint_path.is_absolute():
            checkpoint_path = (manifest_dir / checkpoint_path).resolve()
        try:
            checkpoint = torch.load(
                str(checkpoint_path), map_location="cpu", weights_only=True
            )
        except TypeError:  # PyTorch versions before weights_only was exposed.
            checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
        state = extract_state_dict(checkpoint, entry.get("param_key"))
        strict = bool(entry.get("strict", True))
        incompatible = model.load_state_dict(state, strict=strict)
        missing = list(incompatible.missing_keys)
        unexpected = list(incompatible.unexpected_keys)
        if strict and (missing or unexpected):
            raise RuntimeError("strict checkpoint load produced incompatible keys.")
    return model, {
        **construction,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "param_key": entry.get("param_key"),
        "strict": strict,
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
    }


def measure_model(
    model: torch.nn.Module,
    images: Sequence[Path],
    device: torch.device,
    input_size: int,
    scale: int,
    target_mode: str,
    gradient_mode: str,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    model = model.to(device).eval()
    aggregate = np.zeros((input_size, input_size), dtype=np.float64)
    per_sample: List[np.ndarray] = []
    valid = 0
    for path in images:
        model.zero_grad(set_to_none=True)
        tensor = load_image_tensor(path, input_size).to(device)
        tensor.requires_grad_(True)
        output = model(tensor)
        if not isinstance(output, torch.Tensor):
            raise TypeError("model output must be a Tensor.")
        expected = (input_size * scale, input_size * scale)
        if tuple(output.shape[-2:]) != expected:
            raise ValueError("output size {} does not match input_size*scale {}.".format(tuple(output.shape[-2:]), expected))
        target = select_sr_target(output, scale, target_mode)
        gradient = torch.autograd.grad(target, tensor, retain_graph=False, create_graph=False)[0]
        energy = gradient_energy(gradient, gradient_mode)[0].detach().cpu().numpy()
        normalized_sample = normalize_energy(energy)
        aggregate += normalized_sample
        per_sample.append(normalized_sample)
        valid += 1
    if valid != len(images):
        raise RuntimeError("not all images produced valid ERF maps.")
    aggregate = normalize_energy(aggregate / valid)
    sample_array = np.stack(per_sample, axis=0)
    return aggregate, sample_array, {
        "valid_samples": valid,
        "output_shape": list(output.shape),
        "metrics": compute_erf_metrics(aggregate),
    }


def _environment() -> Dict[str, Any]:
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "numpy": np.__version__,
        "pillow": Image.__version__,
    }


def _git_provenance(project_root: Path) -> Dict[str, Any]:
    def command(*arguments: str) -> str:
        completed = subprocess.run(
            ["git", "-C", str(project_root), *arguments], check=True,
            capture_output=True, text=True,
        )
        return completed.stdout.strip()
    try:
        return {
            "head": command("rev-parse", "HEAD"),
            "branch": command("branch", "--show-current"),
            "status_porcelain": command("status", "--porcelain"),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"head": None, "branch": None, "status_porcelain": None}


def load_manifest(path: Path) -> Dict[str, Any]:
    manifest = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, Mapping) or not isinstance(manifest.get("models"), list) or not manifest["models"]:
        raise ValueError("manifest must contain a non-empty models list.")
    labels = [str(entry.get("label", "")) for entry in manifest["models"]]
    if any(not label for label in labels) or len(labels) != len(set(labels)):
        raise ValueError("model labels must be non-empty and unique.")
    return dict(manifest)


def select_model_entries(entries: Sequence[Mapping[str, Any]], labels: Optional[Sequence[str]]) -> List[Mapping[str, Any]]:
    """Select exact manifest labels while preserving the manifest's panel order."""
    if not labels:
        return list(entries)
    requested = set(labels)
    available = {str(entry["label"]) for entry in entries}
    missing = requested - available
    if missing:
        raise ValueError("unknown model label(s): {}".format(", ".join(sorted(missing))))
    return [entry for entry in entries if str(entry["label"]) in requested]


def resolve_measure_runtime(args: argparse.Namespace, manifest: Mapping[str, Any], project_root: Path) -> Dict[str, Any]:
    """Resolve CLI-over-YAML measurement settings without hiding the final protocol."""
    runtime = manifest.get("runtime", {}) or {}
    if not isinstance(runtime, Mapping):
        raise ValueError("manifest runtime must be a mapping.")

    def choose(argument: str, key: str, default: Any = None) -> Any:
        cli_value = getattr(args, argument, None)
        return cli_value if cli_value is not None else runtime.get(key, default)

    data_root_value = choose("data_root", "data_root")
    output_dir_value = choose("output_dir", "output_dir")
    if not data_root_value:
        raise ValueError("data_root is required in manifest runtime or --data-root.")
    if not output_dir_value:
        raise ValueError("output_dir is required in manifest runtime or --output-dir.")

    def resolve_path(value: Any) -> Path:
        path = Path(str(value)).expanduser()
        return path.resolve() if path.is_absolute() else (project_root / path).resolve()

    image_list_value = choose("image_list", "image_list")
    labels = getattr(args, "model_label", None)
    if labels is None:
        labels = runtime.get("model_labels")
    if isinstance(labels, str):
        labels = [labels]
    if labels is not None and not isinstance(labels, list):
        raise ValueError("runtime model_labels must be a list of exact labels.")
    num_images = choose("num_images", "num_images")
    if num_images is not None:
        num_images = int(num_images)
    device = str(choose(
        "device", "device", "cuda" if torch.cuda.is_available() else "cpu"
    ))
    return {
        "data_root": resolve_path(data_root_value),
        "image_list": resolve_path(image_list_value) if image_list_value else None,
        "output_dir": resolve_path(output_dir_value),
        "num_images": num_images,
        "device": device,
        "model_labels": labels,
    }


def run_measure(args: argparse.Namespace) -> List[Path]:
    manifest_path = Path(args.manifest).resolve()
    manifest = load_manifest(manifest_path)
    project_root = Path(__file__).resolve().parents[1]
    runtime = resolve_measure_runtime(args, manifest, project_root)
    settings = dict(manifest.get("protocol", {}))
    input_size = int(args.input_size or settings.get("input_size", 64))
    scale = int(args.scale or settings.get("scale", 4))
    target_mode = args.target_mode or settings.get("target_mode", "center_block")
    gradient_mode = args.gradient_mode or settings.get("gradient_mode", "absolute")
    seed = int(args.seed if args.seed is not None else settings.get("seed", 10))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(runtime["device"])
    data_root = runtime["data_root"]
    image_list = runtime["image_list"]
    images = discover_images(data_root, image_list, runtime["num_images"])
    output_dir = runtime["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    relative_images = [os.path.relpath(path, data_root) for path in images]
    image_records = [{"path": value, "sha256": sha256_file(path)} for value, path in zip(relative_images, images)]
    outputs: List[Path] = []
    source_provenance = {
        "script": str(Path(__file__).resolve()),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "git": _git_provenance(project_root),
    }
    entries = select_model_entries(manifest["models"], runtime["model_labels"])
    for entry in entries:
        label = str(entry["label"])
        slug = str(entry.get("slug") or "".join(character.lower() if character.isalnum() else "_" for character in label).strip("_"))
        if not slug:
            raise ValueError("model slug is empty.")
        model, model_record = build_model(entry, manifest_path.parent, project_root)
        matrix, per_sample, result = measure_model(
            model, images, device, input_size, scale, target_mode, gradient_mode
        )
        npz_path = output_dir / (slug + ".npz")
        np.savez_compressed(
            npz_path,
            energy=matrix.astype(np.float64),
            per_sample_energy=per_sample.astype(np.float32),
        )
        json_path = output_dir / (slug + ".json")
        record = {
            "schema_version": 1,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "label": label,
            "slug": slug,
            "model": model_record,
            "protocol": {
                "scale": scale,
                "input_size": input_size,
                "target_mode": target_mode,
                "target_reduction": "mean_over_batch_channels_and_center_region",
                "gradient_mode": gradient_mode,
                "channel_reduction": "sum",
                "per_sample_normalization": "unit_l1_before_average",
                "aggregate_normalization": "unit_l1",
                "seed": seed,
                "device": str(device),
                "dtype": "float32",
                "cudnn_benchmark": False,
                "cudnn_deterministic": True,
            },
            "data_root": str(data_root),
            "images": image_records,
            "matrix": {
                "path": npz_path.name,
                "aggregate_key": "energy",
                "per_sample_key": "per_sample_energy",
                "sha256": sha256_file(npz_path),
            },
            "result": result,
            "environment": _environment(),
            "source_provenance": source_provenance,
            "command": " ".join(sys.argv),
        }
        _atomic_json(json_path, record)
        outputs.extend((npz_path, json_path))
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return outputs


def _load_measurement(json_path: Path) -> Tuple[Dict[str, Any], np.ndarray]:
    record = json.loads(json_path.read_text(encoding="utf-8"))
    npz_path = json_path.parent / record["matrix"]["path"]
    if sha256_file(npz_path) != record["matrix"]["sha256"]:
        raise RuntimeError("matrix hash mismatch for {}.".format(json_path))
    with np.load(npz_path) as archive:
        key = record["matrix"].get("aggregate_key", record["matrix"].get("key", "energy"))
        matrix = normalize_energy(archive[key])
    return record, matrix


def plot_measurements(json_paths: Sequence[Path], output_dir: Path, cmap: str = "YlGn", contour_level: float = 0.90) -> List[Path]:
    if not 0 < contour_level < 1:
        raise ValueError("contour_level must lie in (0,1).")
    if len(json_paths) < 1:
        raise ValueError("at least one measurement JSON is required.")
    loaded = [_load_measurement(path.resolve()) for path in json_paths]
    reference = loaded[0][0]["protocol"]
    comparison_fields = ("scale", "input_size", "target_mode", "gradient_mode", "per_sample_normalization")
    reference_images = loaded[0][0]["images"]
    for record, matrix in loaded[1:]:
        if any(record["protocol"][field] != reference[field] for field in comparison_fields):
            raise ValueError("measurement protocols are not comparable.")
        if record["images"] != reference_images:
            raise ValueError("measurements do not use the identical image list and hashes.")
        if matrix.shape != loaded[0][1].shape:
            raise ValueError("measurement matrices have different shapes.")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    output_dir.mkdir(parents=True, exist_ok=True)
    shared_energy_vmax = max(
        float(np.quantile(np.concatenate([matrix.ravel() for _, matrix in loaded]), 0.999)),
        np.finfo(float).eps,
    )
    display_maps = [
        np.clip(np.log1p(100.0 * matrix / shared_energy_vmax) / math.log(101.0), 0.0, 1.0)
        for _, matrix in loaded
    ]
    normalization = Normalize(vmin=0.0, vmax=1.0, clip=True)
    figure, axes = plt.subplots(
        1, len(loaded), figsize=(2.30 * len(loaded) + 0.34, 2.42),
        squeeze=False, constrained_layout=True,
    )
    image_artist = None
    summary: List[Dict[str, Any]] = []
    for axis, (record, matrix), display in zip(axes[0], loaded, display_maps):
        image_artist = axis.imshow(display, cmap=cmap, norm=normalization, interpolation="nearest")
        axis.set_xlabel(str(record["label"]), fontsize=11, fontweight="bold", labelpad=5)
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)
        summary.append({"label": record["label"], **compute_erf_metrics(matrix), "samples": record["result"]["valid_samples"]})
    colorbar = figure.colorbar(image_artist, ax=list(axes[0]), fraction=0.025, pad=0.012, aspect=28)
    colorbar.set_ticks(np.linspace(0.0, 1.0, 6))
    colorbar.ax.tick_params(labelsize=7)
    outputs = []
    for suffix, dpi in (("pdf", None), ("svg", None), ("png", 400)):
        path = output_dir / ("erf_comparison." + suffix)
        figure.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
        outputs.append(path)
    plt.close(figure)
    csv_path = output_dir / "summary.csv"
    fieldnames = list(summary[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary)
    summary_path = output_dir / "summary.json"
    _atomic_json(summary_path, {
        "schema_version": 1,
        "protocol": reference,
        "images": reference_images,
        "display": {
            "transform": "clip(log1p(100*x/shared_vmax)/log(101),0,1)",
            "shared_robust_quantile": 0.999,
            "shared_energy_vmax": shared_energy_vmax,
            "cmap": cmap,
            "model_label_position": "below_heatmap",
            "contour_drawn": False,
            "frame_drawn": False,
        },
        "contour": {
            "meaning": "center radius containing cumulative energy; retained in metrics but not drawn",
            "level": contour_level,
        },
        "metric_definitions": {
            "erfXX_radius_px": "Smallest center radius containing XX percent of unit-L1 gradient energy.",
            "erfXX_center_square_side_px": "Smallest center square side containing XX percent of unit-L1 gradient energy.",
            "normalized_entropy": "Shannon entropy divided by log(number of input pixels).",
            "rms_radius": "Root-mean-square radius under the unit-L1 gradient-energy distribution.",
        },
        "interpretation": "A broader ERF indicates sensitivity to a wider input area; it does not by itself prove higher SR quality.",
        "models": summary,
        "source_json": [str(path.resolve()) for path in json_paths],
    })
    outputs.extend((csv_path, summary_path))
    return outputs


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure and plot effective receptive fields for SR models.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    measure = subparsers.add_parser("measure", help="measure all models in a YAML manifest")
    measure.add_argument("--manifest", required=True)
    measure.add_argument("--model-label", action="append", help="measure only this exact label; repeat for multiple labels")
    measure.add_argument("--data-root", help="override manifest runtime.data_root")
    measure.add_argument("--image-list")
    measure.add_argument("--output-dir", help="override manifest runtime.output_dir")
    measure.add_argument("--num-images", type=int)
    measure.add_argument("--device", help="override manifest runtime.device")
    measure.add_argument("--input-size", type=int)
    measure.add_argument("--scale", type=int)
    measure.add_argument("--target-mode", choices=("center_block", "center_pixel"))
    measure.add_argument("--gradient-mode", choices=("absolute", "positive", "squared"))
    measure.add_argument("--seed", type=int)
    plot = subparsers.add_parser("plot", help="plot previously measured JSON evidence")
    plot.add_argument("--measurements", nargs="+", required=True)
    plot.add_argument("--output-dir", required=True)
    plot.add_argument("--cmap", default="YlGn")
    plot.add_argument("--contour-level", type=float, default=0.90)
    run = subparsers.add_parser("run", parents=[], help="measure then plot all models")
    for action in measure._actions[1:]:
        if action.dest != "help":
            run._add_action(action)
    run.add_argument("--cmap", default="YlGn")
    run.add_argument("--contour-level", type=float, default=0.90)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    if args.command == "measure":
        outputs = run_measure(args)
    elif args.command == "plot":
        outputs = plot_measurements([Path(value) for value in args.measurements], Path(args.output_dir), args.cmap, args.contour_level)
    else:
        measured = run_measure(args)
        json_paths = [path for path in measured if path.suffix == ".json"]
        outputs = measured + plot_measurements(json_paths, json_paths[0].parent, args.cmap, args.contour_level)
    print(json.dumps({"status": "COMPLETE", "outputs": [str(path) for path in outputs]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
