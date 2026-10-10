#!/usr/bin/env python3
"""Measure, audit, and plot Local Attribution Maps for SR models."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from matplotlib.patches import Rectangle
from PIL import Image


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import sr_erf
import sr_lam_core as core


def load_manifest(path: Path) -> Dict[str, Any]:
    manifest = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(manifest, Mapping):
        raise ValueError("LAM manifest must be a mapping.")
    for key in ("runtime", "protocol", "cases", "models"):
        if key not in manifest:
            raise ValueError("LAM manifest is missing {!r}.".format(key))
    if not isinstance(manifest["cases"], list) or not manifest["cases"]:
        raise ValueError("LAM manifest cases must be a non-empty list.")
    sr_erf.load_manifest(Path(path))
    return dict(manifest)


def prepare_hr_lr(path: Path, scale: int) -> Tuple[np.ndarray, np.ndarray]:
    if scale <= 0:
        raise ValueError("scale must be positive.")
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        width = rgb.width - rgb.width % scale
        height = rgb.height - rgb.height % scale
        if width <= 0 or height <= 0:
            raise ValueError("HR image is smaller than the scale factor.")
        hr_image = rgb.crop((0, 0, width, height))
        lr_image = hr_image.resize(
            (width // scale, height // scale), Image.Resampling.BICUBIC
        )
        return np.asarray(lr_image).copy(), np.asarray(hr_image).copy()


def validate_roi(
    roi_xywh: Sequence[int], hr_shape: Sequence[int], scale: int
) -> Tuple[int, int, int, int]:
    if len(roi_xywh) != 4 or len(hr_shape) < 2:
        raise ValueError("ROI or HR shape is invalid.")
    roi = tuple(int(value) for value in roi_xywh)
    x, y, width, height = roi
    if min(x, y) < 0 or min(width, height) <= 0:
        raise ValueError("ROI coordinates and size must be positive.")
    if any(value % scale for value in roi):
        raise ValueError("ROI coordinates and size must align to the SR scale.")
    image_height, image_width = int(hr_shape[0]), int(hr_shape[1])
    if x + width > image_width - 1 or y + height > image_height - 1:
        raise ValueError("ROI exceeds the valid local-gradient domain.")
    return roi


def sha256_array(array: np.ndarray) -> str:
    value = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
    digest.update(value.tobytes())
    return digest.hexdigest().upper()


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=path.stem + ".", suffix=".npz", dir=str(path.parent)
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        np.savez_compressed(str(temporary), **arrays)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _save_rgb(path: Path, image_hwc: np.ndarray) -> None:
    value = np.asarray(image_hwc)
    if value.dtype != np.uint8:
        value = np.rint(np.clip(value, 0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(value, mode="RGB").save(path)


def _save_map(path: Path, matrix: np.ndarray, cmap: str) -> None:
    figure, axis = plt.subplots(figsize=(4, 4))
    axis.imshow(matrix, cmap=cmap, vmin=0.0, vmax=float(np.max(matrix)))
    axis.axis("off")
    figure.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0)
    plt.close(figure)


def _select_entries(
    entries: Sequence[Mapping[str, Any]], labels: Optional[Sequence[str]]
) -> List[Mapping[str, Any]]:
    return sr_erf.select_model_entries(entries, labels)


def _select_cases(
    cases: Sequence[Mapping[str, Any]], labels: Optional[Sequence[str]]
) -> List[Mapping[str, Any]]:
    if not labels:
        return list(cases)
    requested = set(labels)
    available = {str(case["label"]) for case in cases}
    missing = requested - available
    if missing:
        raise ValueError("unknown case label(s): {}".format(", ".join(sorted(missing))))
    return [case for case in cases if str(case["label"]) in requested]


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def measure_entry(
    entry: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    protocol: Mapping[str, Any],
    manifest_path: Path,
    output_dir: Path,
    device: torch.device,
    overwrite: bool,
) -> List[Path]:
    label = str(entry["label"])
    slug = str(entry["slug"])
    model, model_record = sr_erf.build_model(
        entry, manifest_path.parent, PROJECT_ROOT
    )
    model = model.to(device=device, dtype=torch.float32).eval()
    scale = int(protocol["scale"])
    fold = int(protocol["fold"])
    sigma = float(protocol["sigma"])
    kernel_size = int(protocol["kernel_size"])
    model_dir = output_dir / slug
    model_dir.mkdir(parents=True, exist_ok=True)
    outputs: List[Path] = []
    provenance = {
        "script": str(Path(__file__).resolve()),
        "script_sha256": sr_erf.sha256_file(Path(__file__).resolve()),
        "core": str((SCRIPT_DIR / "sr_lam_core.py").resolve()),
        "core_sha256": sr_erf.sha256_file(SCRIPT_DIR / "sr_lam_core.py"),
        "manifest": str(manifest_path),
        "manifest_sha256": sr_erf.sha256_file(manifest_path),
        "git": sr_erf._git_provenance(PROJECT_ROOT),
    }
    for case in cases:
        case_label = str(case["label"])
        json_path = model_dir / (case_label + ".json")
        npz_path = model_dir / (case_label + ".npz")
        if (json_path.exists() or npz_path.exists()) and not overwrite:
            raise FileExistsError(
                "completed or partial result exists for {}/{}; use --overwrite.".format(
                    label, case_label
                )
            )
        hr_path = Path(str(case["hr_path"])).resolve()
        lr_uint8, hr_uint8 = prepare_hr_lr(hr_path, scale)
        roi = validate_roi(case["roi_xywh"], hr_uint8.shape, scale)
        lr_float = lr_uint8.astype(np.float32) / 255.0
        path, derivative = core.gaussian_blur_path(
            lr_float, fold=fold, sigma=sigma, kernel_size=kernel_size
        )
        attribution_chw, sr_chw = core.path_gradient(
            model, path, derivative, roi, device
        )
        expected_shape = (3, hr_uint8.shape[0], hr_uint8.shape[1])
        if sr_chw.shape != expected_shape:
            raise ValueError(
                "{} produced {}, expected {}.".format(label, sr_chw.shape, expected_shape)
            )
        attribution = core.attribution_abs(attribution_chw)
        gini = core.gini_coefficient(attribution)
        di = core.diffusion_index(attribution)
        density = core.kde_density(attribution)
        sr_hwc = np.moveaxis(sr_chw, 0, 2)
        _atomic_npz(
            npz_path,
            attribution_chw=attribution_chw.astype(np.float32),
            attribution_abs=attribution.astype(np.float64),
            kde_density=density.astype(np.float32),
            lr_rgb=lr_float.astype(np.float32),
            sr_rgb=sr_hwc.astype(np.float32),
            path_first=path[0].astype(np.float32),
            path_last=path[-1].astype(np.float32),
        )
        record = {
            "schema_version": 1,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "label": label,
            "slug": slug,
            "case": case_label,
            "model": model_record,
            "protocol": {
                **dict(protocol),
                "device": str(device),
                "dtype": "float32",
                "target": "sum_of_local_sr_gradient_magnitude",
                "attribution_reduction": "abs(sum_channels(raw_attribution))",
                "di_source": "raw_attribution_abs_before_display_or_kde",
                "hr_to_lr": "Pillow Bicubic",
            },
            "roi_xywh": list(roi),
            "hr": {
                "path": str(hr_path),
                "sha256": sr_erf.sha256_file(hr_path),
                "shape": list(hr_uint8.shape),
            },
            "lr": {
                "sha256": sha256_array(lr_float),
                "shape": list(lr_float.shape),
                "resampling": "Pillow Bicubic",
            },
            "result": {"gini": gini, "di": di},
            "matrix": {"path": npz_path.name, "sha256": sr_erf.sha256_file(npz_path)},
            "environment": sr_erf._environment(),
            "source_provenance": provenance,
            "command": " ".join(sys.argv),
        }
        sr_erf._atomic_json(json_path, record)
        _save_rgb(model_dir / (case_label + "_sr.png"), sr_hwc)
        _save_map(model_dir / (case_label + "_lam.png"), attribution, "magma")
        _save_map(model_dir / (case_label + "_kde.png"), density, "magma")
        outputs.extend((npz_path, json_path))
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return outputs


def run_measure(args: argparse.Namespace) -> List[Path]:
    manifest_path = Path(args.manifest).resolve()
    manifest = load_manifest(manifest_path)
    protocol = dict(manifest["protocol"])
    if args.fold is not None:
        protocol["fold"] = int(args.fold)
    runtime = dict(manifest["runtime"])
    output_dir = Path(args.output_dir or runtime["output_dir"]).resolve()
    device = torch.device(args.device or runtime.get("device", "cuda"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    seed = int(protocol["seed"])
    _seed_everything(seed)
    labels = args.model_label or runtime.get("model_labels")
    entries = _select_entries(manifest["models"], labels)
    cases = _select_cases(manifest["cases"], args.case_label)
    outputs: List[Path] = []
    for entry in entries:
        outputs.extend(
            measure_entry(
                entry, cases, protocol, manifest_path, output_dir, device, args.overwrite
            )
        )
    return outputs


def _load_result(json_path: Path) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    record = json.loads(json_path.read_text(encoding="utf-8"))
    npz_path = json_path.parent / record["matrix"]["path"]
    if sr_erf.sha256_file(npz_path) != record["matrix"]["sha256"]:
        raise RuntimeError("NPZ hash mismatch: {}".format(npz_path))
    with np.load(npz_path) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    return record, arrays


def _expected_result_paths(
    manifest: Mapping[str, Any], output_dir: Path
) -> List[Tuple[Mapping[str, Any], Mapping[str, Any], Path]]:
    return [
        (entry, case, output_dir / str(entry["slug"]) / (str(case["label"]) + ".json"))
        for case in manifest["cases"]
        for entry in manifest["models"]
    ]


def audit_results(manifest_path: Path, output_dir: Path, require_plots: bool = True) -> Dict[str, Any]:
    manifest = load_manifest(manifest_path)
    expected_protocol = dict(manifest["protocol"])
    case_signatures: Dict[str, Tuple[str, str, Tuple[int, ...]]] = {}
    checked = 0
    for entry, case, json_path in _expected_result_paths(manifest, output_dir):
        if not json_path.exists():
            raise FileNotFoundError(str(json_path))
        record, arrays = _load_result(json_path)
        if record["label"] != entry["label"] or record["case"] != case["label"]:
            raise ValueError("result identity mismatch: {}".format(json_path))
        for key, value in expected_protocol.items():
            if record["protocol"].get(key) != value:
                raise ValueError("formal protocol mismatch: {} {}".format(json_path, key))
        model_record = record["model"]
        if not model_record["strict"] or model_record["missing_keys"] or model_record["unexpected_keys"]:
            raise ValueError("checkpoint was not loaded strictly: {}".format(json_path))
        for key in ("attribution_chw", "attribution_abs", "kde_density", "lr_rgb", "sr_rgb"):
            if key not in arrays or not np.isfinite(arrays[key]).all():
                raise ValueError("invalid array {} in {}".format(key, json_path))
        recomputed_abs = core.attribution_abs(arrays["attribution_chw"])
        if not np.allclose(recomputed_abs, arrays["attribution_abs"], rtol=1e-6, atol=1e-12):
            raise ValueError("absolute attribution mismatch: {}".format(json_path))
        recomputed_di = core.diffusion_index(arrays["attribution_abs"])
        if not np.isclose(recomputed_di, record["result"]["di"], rtol=1e-10, atol=1e-10):
            raise ValueError("DI mismatch: {}".format(json_path))
        signature = (
            record["hr"]["sha256"], record["lr"]["sha256"], tuple(record["roi_xywh"])
        )
        previous = case_signatures.setdefault(str(case["label"]), signature)
        if previous != signature:
            raise ValueError("cross-model input or ROI mismatch: {}".format(case["label"]))
        checked += 1
    if require_plots:
        plot_names = [
            "lam_comparison.pdf", "lam_comparison.svg", "lam_comparison.png",
            "di_summary.csv", "di_summary.json", "lam_run_manifest.json",
        ]
        for case in manifest["cases"]:
            for suffix in ("pdf", "svg", "png"):
                plot_names.append("lam_{}.{}".format(case["label"], suffix))
        for name in plot_names:
            if not (output_dir / name).exists():
                raise FileNotFoundError(str(output_dir / name))
    return {"status": "VALID", "checked_results": checked, "output_dir": str(output_dir)}


def _normalize_display_map(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("display map must be a finite non-negative 2D array")
    maximum = float(values.max())
    if maximum <= 0:
        raise ValueError("display map must have positive mass")
    return (values / maximum).astype(np.float32)


def _official_lam_colors(values: np.ndarray) -> np.ndarray:
    """Render the white-to-red half of the official LAM seismic palette."""
    normalized = _normalize_display_map(values)
    return plt.get_cmap("seismic")(0.5 + 0.5 * normalized)[..., :3]


def _area_of_contribution(lr_rgb: np.ndarray, kde: np.ndarray) -> np.ndarray:
    """Match the official demo's 60% KDE map / 40% input blend."""
    image = np.asarray(lr_rgb, dtype=np.float32)
    if image.ndim != 3 or image.shape[2] != 3 or not np.isfinite(image).all():
        raise ValueError("LR display image must be finite HxWx3 RGB")
    if float(image.max()) > 1.0:
        image = image / 255.0
    heatmap = _official_lam_colors(kde).astype(np.float32)
    if heatmap.shape[:2] != image.shape[:2]:
        raise ValueError("LAM map and LR image must share spatial dimensions")
    return np.clip(0.6 * heatmap + 0.4 * image, 0.0, 1.0)


def _draw_lam_case(
    figure: Any,
    grid: Any,
    row_start: int,
    case: str,
    models: Sequence[str],
    display_models: Sequence[str],
    loaded: Mapping[Tuple[str, str], Tuple[Dict[str, Any], Dict[str, np.ndarray]]],
) -> List[Dict[str, Any]]:
    first_record, _ = loaded[(case, models[0])]
    hr = np.asarray(Image.open(first_record["hr"]["path"]).convert("RGB"))
    x, y, width, height = first_record["roi_xywh"]
    locator = figure.add_subplot(grid[row_start : row_start + 2, 0])
    locator.imshow(hr)
    locator.add_patch(
        Rectangle((x, y), width, height, fill=False, edgecolor="red", linewidth=2)
    )
    locator.set_title(case + " / HR", fontsize=10)
    locator.axis("off")

    summary: List[Dict[str, Any]] = []
    for column, (model, display) in enumerate(zip(models, display_models), start=1):
        record, arrays = loaded[(case, model)]
        contribution = figure.add_subplot(grid[row_start, column])
        contribution.imshow(_area_of_contribution(arrays["lr_rgb"], arrays["kde_density"]))
        contribution.set_title("{}\nDI = {:.2f}".format(display, record["result"]["di"]), fontsize=9)
        contribution.set_xticks([])
        contribution.set_yticks([])
        attribution = figure.add_subplot(grid[row_start + 1, column])
        attribution.imshow(
            _official_lam_colors(arrays["attribution_abs"]), interpolation="nearest"
        )
        attribution.set_xticks([])
        attribution.set_yticks([])
        if column == 1:
            contribution.set_ylabel("Area of Contribution", fontsize=9, labelpad=8)
            attribution.set_ylabel("LAM Attribution", fontsize=9, labelpad=8)
        summary.append({"case": case, "model": display, **record["result"]})
    return summary


def plot_results(manifest_path: Path, output_dir: Path) -> List[Path]:
    manifest = load_manifest(manifest_path)
    loaded: Dict[Tuple[str, str], Tuple[Dict[str, Any], Dict[str, np.ndarray]]] = {}
    for entry, case, json_path in _expected_result_paths(manifest, output_dir):
        loaded[(str(case["label"]), str(entry["label"]))] = _load_result(json_path)
    audit_results(manifest_path, output_dir, require_plots=False)
    models = [str(entry["label"]) for entry in manifest["models"]]
    display_models = list(models)
    cases = [str(case["label"]) for case in manifest["cases"]]
    summary: List[Dict[str, Any]] = []
    figure = plt.figure(figsize=(14, 4.8 * len(cases)))
    outer_grid = figure.add_gridspec(len(cases), 1, hspace=0.18)
    for index, case in enumerate(cases):
        case_grid = outer_grid[index].subgridspec(
            2,
            1 + len(models),
            width_ratios=[2.05] + [1.0] * len(models),
            wspace=0.06,
            hspace=0.04,
        )
        summary.extend(
            _draw_lam_case(
                figure, case_grid, 0, case, models, display_models, loaded
            )
        )
    figure.subplots_adjust(left=0.055, right=0.995, top=0.975, bottom=0.02)
    outputs: List[Path] = []
    for suffix in ("pdf", "svg", "png"):
        path = output_dir / ("lam_comparison." + suffix)
        figure.savefig(path, dpi=300 if suffix == "png" else None, bbox_inches="tight")
        outputs.append(path)
    plt.close(figure)
    for case in cases:
        case_figure = plt.figure(figsize=(14, 4.8))
        case_grid = case_figure.add_gridspec(
            2,
            1 + len(models),
            width_ratios=[2.05] + [1.0] * len(models),
            wspace=0.06,
            hspace=0.04,
        )
        _draw_lam_case(
            case_figure, case_grid, 0, case, models, display_models, loaded
        )
        case_figure.subplots_adjust(left=0.055, right=0.995, top=0.94, bottom=0.04)
        for suffix in ("pdf", "svg", "png"):
            path = output_dir / ("lam_{}.{}".format(case, suffix))
            case_figure.savefig(path, dpi=300 if suffix == "png" else None, bbox_inches="tight")
            outputs.append(path)
        plt.close(case_figure)
    csv_path = output_dir / "di_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=["case", "model", "gini", "di"])
        writer.writeheader()
        writer.writerows(summary)
    json_path = output_dir / "di_summary.json"
    sr_erf._atomic_json(json_path, {"schema_version": 1, "rows": summary})
    run_manifest_path = output_dir / "lam_run_manifest.json"
    files = []
    for path in sorted(output_dir.rglob("*")):
        if path.is_file() and path != run_manifest_path:
            files.append({"path": str(path.relative_to(output_dir)), "sha256": sr_erf.sha256_file(path)})
    sr_erf._atomic_json(
        run_manifest_path,
        {
            "schema_version": 1,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "manifest": str(manifest_path),
            "manifest_sha256": sr_erf.sha256_file(manifest_path),
            "files": files,
        },
    )
    outputs.extend((csv_path, json_path, run_manifest_path))
    return outputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    measure = subparsers.add_parser("measure")
    measure.add_argument("--manifest", required=True)
    measure.add_argument("--model-label", action="append")
    measure.add_argument("--case-label", action="append")
    measure.add_argument("--output-dir")
    measure.add_argument("--device")
    measure.add_argument("--fold", type=int)
    measure.add_argument("--overwrite", action="store_true")
    for name in ("plot", "audit"):
        command = subparsers.add_parser(name)
        command.add_argument("--manifest", required=True)
        command.add_argument("--output-dir", required=True)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "measure":
        outputs = run_measure(args)
        print(json.dumps({"status": "COMPLETE", "outputs": [str(path) for path in outputs]}))
    elif args.command == "plot":
        outputs = plot_results(Path(args.manifest).resolve(), Path(args.output_dir).resolve())
        print(json.dumps({"status": "COMPLETE", "outputs": [str(path) for path in outputs]}))
    else:
        result = audit_results(Path(args.manifest).resolve(), Path(args.output_dir).resolve())
        print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
