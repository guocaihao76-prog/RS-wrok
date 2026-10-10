"""Evaluate no-reference IQA metrics on matched real-world SR outputs.

The comparison is paired on the strict intersection of all model outputs.
No full-reference metric is computed because the dataset has no paired HR.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


MODEL_DIRS = {
    "Bicubic": "SR_Bicubic",
    "EDSR": "edsr",
    "RDN": "rdn",
    "SwinIR": "swinir",
    "RGT": "rgt",
    "MambaIR": "mambair",
    "MaIR": "mair",
    "Ours": "ours",
}
METRICS = {
    "niqe": False,
    "brisque": False,
    "clipiqa": True,
    "maniqa": True,
    "musiq": True,
    "ag": True,
}
EXPECTED_COMMON = 27
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20_260_829)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    temporary.replace(path)


def image_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    return sorted(path for path in directory.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)


def numeric_id(path: Path) -> str:
    match = re.match(r"^(\d{4})", path.stem)
    if not match:
        raise ValueError(f"Filename does not start with a four-digit ID: {path.name}")
    return match.group(1)


def index_lq(directory: Path) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for path in image_files(directory):
        key = numeric_id(path)
        if key in result:
            raise RuntimeError(f"Duplicate LQ ID {key}: {result[key]} and {path}")
        result[key] = path
    return result


def index_model(directory: Path, lq: dict[str, Path]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for path in image_files(directory):
        key = numeric_id(path)
        if key not in lq:
            raise RuntimeError(f"Model output has no LQ source: {path}")
        if not path.stem.startswith(lq[key].stem):
            raise RuntimeError(f"Filename mismatch for ID {key}: {path.name} vs {lq[key].name}")
        if key in result:
            raise RuntimeError(f"Duplicate model ID {key}: {result[key]} and {path}")
        result[key] = path
    return result


def validate_image(path: Path, expected_size: tuple[int, int]) -> None:
    with Image.open(path) as image:
        if image.mode != "RGB":
            raise ValueError(f"Expected RGB image, got {image.mode}: {path}")
        if image.size != expected_size:
            raise ValueError(f"Expected {expected_size}, got {image.size}: {path}")
        extrema = image.getextrema()
    if any(low < 0 or high > 255 for low, high in extrema):
        raise ValueError(f"Pixel range is outside uint8 bounds: {path}")


def build_manifest(input_root: Path) -> tuple[pd.DataFrame, dict[str, dict[str, Path]]]:
    lq = index_lq(input_root / "LQ")
    if len(lq) != 360:
        raise RuntimeError(f"Expected 360 LQ images, found {len(lq)}")
    indexed = {
        model: index_model(input_root / directory, lq)
        for model, directory in MODEL_DIRS.items()
    }
    common = set.intersection(*(set(mapping) for mapping in indexed.values()))
    if len(common) != EXPECTED_COMMON:
        counts = {model: len(mapping) for model, mapping in indexed.items()}
        raise RuntimeError(f"Expected {EXPECTED_COMMON} common images, found {len(common)}; counts={counts}")
    rows = []
    for key in sorted(common):
        validate_image(lq[key], (128, 128))
        row: dict[str, object] = {
            "numeric_id": key,
            "sample_id": lq[key].stem,
            "lq_path": str(lq[key].resolve()),
        }
        for model in MODEL_DIRS:
            path = indexed[model][key]
            validate_image(path, (512, 512))
            row[f"{model}_path"] = str(path.resolve())
        rows.append(row)
    return pd.DataFrame(rows), indexed


def load_tensor(path: Path, device: str):
    import torch

    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).contiguous().to(device)


def average_gradient(path: Path) -> float:
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.float64)
    y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    dx = y[:-1, 1:] - y[:-1, :-1]
    dy = y[1:, :-1] - y[:-1, :-1]
    return float(np.sqrt((dx * dx + dy * dy) / 2.0).mean())


def create_metric(name: str, device: str):
    import pyiqa

    if name == "maniqa":
        return pyiqa.create_metric(name, device=device, test_sample=1).eval()
    return pyiqa.create_metric(name, device=device).eval()


def metric_value(metric, tensor, name: str) -> float:
    import torch

    if name == "maniqa":
        tensor = torch.nn.functional.interpolate(
            tensor,
            size=(224, 224),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        ).clamp_(0.0, 1.0)
    with torch.inference_mode():
        value = metric(tensor)
    return float(value.detach().float().cpu().reshape(-1)[0])


def calculate_metrics(manifest: pd.DataFrame, device: str) -> pd.DataFrame:
    import torch

    rows = []
    for _, sample in manifest.iterrows():
        for model in MODEL_DIRS:
            path = Path(sample[f"{model}_path"])
            rows.append(
                {
                    "numeric_id": sample["numeric_id"],
                    "sample_id": sample["sample_id"],
                    "model": model,
                    "path": str(path),
                    "ag": average_gradient(path),
                }
            )
    frame = pd.DataFrame(rows)
    for name in ("niqe", "brisque", "clipiqa", "maniqa", "musiq"):
        metric_device = "cpu" if name in {"niqe", "brisque"} else device
        metric = create_metric(name, metric_device)
        values = []
        for index, row in frame.iterrows():
            tensor = load_tensor(Path(row["path"]), metric_device)
            values.append(metric_value(metric, tensor, name))
            if (index + 1) % 27 == 0:
                print(f"[{name}] {index + 1}/{len(frame)}", flush=True)
        frame[name] = values
        del metric
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return frame


def bootstrap_ci(values: np.ndarray, iterations: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    blocks = []
    for start in range(0, iterations, 500):
        count = min(500, iterations - start)
        indices = rng.integers(0, len(values), size=(count, len(values)))
        blocks.append(values[indices].mean(axis=1))
    distribution = np.concatenate(blocks)
    low, high = np.percentile(distribution, [2.5, 97.5])
    return float(low), float(high)


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric, higher in METRICS.items():
        for model in MODEL_DIRS:
            values = frame.loc[frame["model"] == model, metric].to_numpy(float)
            rows.append(
                {
                    "metric": metric.upper(),
                    "direction": "higher" if higher else "lower",
                    "model": model,
                    "count": len(values),
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)),
                    "median": float(np.median(values)),
                }
            )
    summary = pd.DataFrame(rows)
    summary["rank"] = np.nan
    for metric, higher in METRICS.items():
        mask = summary["metric"] == metric.upper()
        summary.loc[mask, "rank"] = summary.loc[mask, "mean"].rank(
            method="min", ascending=not higher
        )
    summary["rank"] = summary["rank"].astype(int)
    return summary


def paired_statistics(frame: pd.DataFrame, iterations: int, seed: int) -> pd.DataFrame:
    rows = []
    for metric_offset, (metric, higher) in enumerate(METRICS.items()):
        pivot = frame.pivot(index="sample_id", columns="model", values=metric).sort_index()
        ours = pivot["Ours"].to_numpy(float)
        for baseline_offset, baseline in enumerate(model for model in MODEL_DIRS if model != "Ours"):
            base = pivot[baseline].to_numpy(float)
            raw_delta = ours - base
            improvement = raw_delta if higher else -raw_delta
            ci_low, ci_high = bootstrap_ci(
                improvement,
                iterations,
                seed + metric_offset * 1009 + baseline_offset * 53,
            )
            mean_improvement = float(improvement.mean())
            if mean_improvement > 0 and ci_low > 0:
                verdict = "supports_improvement"
            elif mean_improvement > 0:
                verdict = "numerical_advantage_uncertain"
            else:
                verdict = "no_improvement"
            rows.append(
                {
                    "metric": metric.upper(),
                    "direction": "higher" if higher else "lower",
                    "baseline": baseline,
                    "count": len(improvement),
                    "ours_mean": float(ours.mean()),
                    "baseline_mean": float(base.mean()),
                    "raw_delta_ours_minus_baseline": float(raw_delta.mean()),
                    "normalized_improvement": mean_improvement,
                    "median_improvement": float(np.median(improvement)),
                    "win_rate": float(np.mean(improvement > 0)),
                    "bootstrap_ci_low": ci_low,
                    "bootstrap_ci_high": ci_high,
                    "verdict": verdict,
                }
            )
    return pd.DataFrame(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_report(summary: pd.DataFrame, paired: pd.DataFrame, path: Path) -> None:
    means = summary.pivot(index="model", columns="metric", values="mean").loc[list(MODEL_DIRS)]
    lines = [
        "# MG-SFB 真实低清遥感图像无参考指标内部筛选报告",
        "",
        "本报告基于八种超分结果严格共有的27张图像。没有配对HR，因此不计算PSNR、SSIM或任何保真度指标。",
        "",
        "## 六项指标均值",
        "",
        "| Model | NIQE↓ | BRISQUE↓ | CLIP-IQA↑ | MANIQA↑ | MUSIQ↑ | AG↑ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model, row in means.iterrows():
        lines.append(
            f"| {model} | {row['NIQE']:.4f} | {row['BRISQUE']:.4f} | "
            f"{row['CLIPIQA']:.4f} | {row['MANIQA']:.4f} | {row['MUSIQ']:.4f} | {row['AG']:.4f} |"
        )
    lines.extend(["", "## Ours相对各项最强非Ours均值", ""])
    for metric, higher in METRICS.items():
        metric_name = metric.upper()
        subset = summary[(summary["metric"] == metric_name) & (summary["model"] != "Ours")]
        best = subset.loc[subset["mean"].idxmax() if higher else subset["mean"].idxmin()]
        row = paired[(paired["metric"] == metric_name) & (paired["baseline"] == best["model"])].iloc[0]
        labels = {
            "supports_improvement": "支持提升",
            "numerical_advantage_uncertain": "数值占优但不确定",
            "no_improvement": "不支持提升",
        }
        lines.append(
            f"- {metric_name}：Ours={row['ours_mean']:.6f}，最强基线{best['model']}="
            f"{row['baseline_mean']:.6f}，归一化改善={row['normalized_improvement']:.6f}，"
            f"95% CI=[{row['bootstrap_ci_low']:.6f}, {row['bootstrap_ci_high']:.6f}]，"
            f"{labels[row['verdict']]}。"
        )
    lines.extend(
        [
            "",
            "## 解释边界",
            "",
            "- NIQE、BRISQUE、CLIP-IQA、MANIQA和MUSIQ主要建立在自然图像统计或自然图像训练数据上，可能存在遥感领域偏差。",
            "- AG只描述平均梯度。更高的AG可能来自清晰边缘，也可能来自噪声、振铃或过度锐化。",
            "- 六项结果仅用于内部筛选，不能证明恢复出的目标结构真实存在。",
            "- MANIQA采用固定的224×224 bicubic缩放和test_sample=1协议，只用于本次严格配对比较。",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.bootstrap < 1:
        raise ValueError("--bootstrap must be positive")
    import pyiqa
    import torch

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    metrics_root = args.output_root.resolve() / "metrics"
    existing = [path for path in metrics_root.glob("*")] if metrics_root.exists() else []
    if existing and not args.overwrite:
        raise FileExistsError(f"Metric output exists; use --overwrite: {metrics_root}")
    metrics_root.mkdir(parents=True, exist_ok=True)

    manifest, indexed = build_manifest(args.input_root.resolve())
    atomic_csv(manifest, metrics_root / "common_samples.csv")
    per_image = calculate_metrics(manifest, args.device)
    summary = summarize(per_image)
    paired = paired_statistics(per_image, args.bootstrap, args.seed)
    atomic_csv(per_image, metrics_root / "nr_iqa_per_image.csv")
    atomic_csv(summary, metrics_root / "nr_iqa_summary.csv")
    atomic_csv(paired, metrics_root / "nr_iqa_paired_statistics.csv")
    write_report(summary, paired, metrics_root / "internal_analysis_report.md")

    file_rows = []
    for _, row in manifest.iterrows():
        for column in ["lq_path", *(f"{model}_path" for model in MODEL_DIRS)]:
            path = Path(row[column])
            file_rows.append((str(path), path.stat().st_size, path.stat().st_mtime_ns))
    digest = hashlib.sha256(json.dumps(file_rows, ensure_ascii=False).encode("utf-8")).hexdigest()
    cache_root = Path.home() / ".cache" / "torch" / "hub" / "pyiqa"
    weights = []
    if cache_root.is_dir():
        for path in sorted(cache_root.rglob("*")):
            if path.is_file():
                weights.append({"path": str(path), "size": path.stat().st_size, "sha256": sha256(path)})
    protocol = {
        "protocol": "MG-SFB unpaired NWPU-RESISC45 no-reference internal screening",
        "input_root": str(args.input_root.resolve()),
        "common_count": len(manifest),
        "available_counts": {model: len(mapping) for model, mapping in indexed.items()},
        "metrics": {
            "NIQE": "PyIQA original, YIQ Y channel, full 512x512 RGB input",
            "BRISQUE": "PyIQA original, Y channel, full 512x512 RGB input",
            "CLIP-IQA": "PyIQA CLIPIQA, full 512x512 RGB input",
            "MANIQA": "PyIQA MANIQA, bicubic resize to 224x224, test_sample=1",
            "MUSIQ": "PyIQA MUSIQ, full 512x512 RGB input",
            "AG": "BT.601 full-range luminance; mean sqrt((dx^2+dy^2)/2)",
        },
        "statistics": {"bootstrap_iterations": args.bootstrap, "seed": args.seed},
        "environment": {
            "python": sys.version,
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "pyiqa": getattr(pyiqa, "__version__", "unknown"),
            "device": args.device,
        },
        "input_manifest_sha256": digest,
        "metric_weight_files": weights,
        "limitations": [
            "No paired HR is available.",
            "No-reference IQA models may have remote-sensing domain bias.",
            "AG rewards sharpness and can also reward noise or ringing.",
        ],
    }
    (metrics_root / "metric_protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"output={metrics_root}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
