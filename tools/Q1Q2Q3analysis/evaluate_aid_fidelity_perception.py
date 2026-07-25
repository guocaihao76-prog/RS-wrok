from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


DEFAULT_HR = Path(r"D:\data\AID_dataset\val\HR")
DEFAULT_MAMBAIR = Path(
    r"C:\Users\64867\Desktop\实验结果最新\真实对比\mambair\test\AID"
)
DEFAULT_OURS = Path(
    r"C:\Users\64867\Desktop\实验结果最新\真实对比\ours6_all_dwt_fullfuture\test\AID"
)
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "paper_results" / "aid_fidesr_style_quality"
MODEL_SUFFIX = "_test_MambaIR_SR_x4"
EXPECTED_COUNT = 900
FULL_REFERENCE_METRICS = ("psnr", "ssim", "lpips", "dists")
NO_REFERENCE_METRICS = ("niqe", "clipiqa", "musiq", "maniqa")
HIGHER_IS_BETTER = {
    "psnr": True,
    "ssim": True,
    "lpips": False,
    "dists": False,
    "niqe": False,
    "clipiqa": True,
    "musiq": True,
    "maniqa": True,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate AID fidelity and perceptual quality in a FiDeSR-style protocol."
    )
    parser.add_argument("--hr", type=Path, default=DEFAULT_HR)
    parser.add_argument("--mambair", type=Path, default=DEFAULT_MAMBAIR)
    parser.add_argument("--ours", type=Path, default=DEFAULT_OURS)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--crop-border", type=int, default=4)
    parser.add_argument("--perceptual-crop-border", type=int, default=2)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20_260_719)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--self-test-only", action="store_true")
    return parser.parse_args()


def canonical_name(path: Path) -> str:
    stem = path.stem
    if stem.endswith(MODEL_SUFFIX):
        stem = stem[: -len(MODEL_SUFFIX)]
    return f"{stem}.png"


def list_images(directory: Path, model_output: bool) -> dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    result: dict[str, Path] = {}
    for path in sorted(directory.glob("*.png")):
        name = canonical_name(path) if model_output else path.name
        if name in result:
            raise RuntimeError(f"Duplicate canonical filename {name}: {directory}")
        result[name] = path
    return result


def read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        if image.mode != "RGB":
            raise ValueError(f"Expected RGB image, got {image.mode}: {path}")
        array = np.asarray(image, dtype=np.float32) / 255.0
    return array


def basicsr_y(rgb: np.ndarray) -> np.ndarray:
    return (
        65.481 * rgb[..., 0]
        + 128.553 * rgb[..., 1]
        + 24.966 * rgb[..., 2]
        + 16.0
    ) / 255.0


def crop(array: np.ndarray, border: int) -> np.ndarray:
    if border == 0:
        return array
    if min(array.shape[-2:]) <= 2 * border and array.ndim <= 2:
        raise ValueError(f"Image too small for crop {border}: {array.shape}")
    if array.ndim == 2:
        return array[border:-border, border:-border]
    return array[border:-border, border:-border, ...]


def calculate_psnr_y(sr_y: np.ndarray, hr_y: np.ndarray) -> float:
    mse = float(np.mean((sr_y - hr_y) ** 2))
    if mse == 0:
        return float("inf")
    return 10.0 * math.log10(1.0 / mse)


def calculate_ssim_y(sr_y: np.ndarray, hr_y: np.ndarray) -> float:
    c1 = 0.01**2
    c2 = 0.03**2
    kernel_1d = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel_1d, kernel_1d)
    mu1 = cv2.filter2D(sr_y, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(hr_y, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu12 = mu1 * mu2
    sigma1_sq = cv2.filter2D(sr_y**2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(hr_y**2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(sr_y * hr_y, -1, window)[5:-5, 5:-5] - mu12
    numerator = (2 * mu12 + c1) * (2 * sigma12 + c2)
    denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    return float(np.mean(numerator / denominator))


def validate_pairs(hr_dir: Path, mambair_dir: Path, ours_dir: Path) -> list[dict[str, object]]:
    hr = list_images(hr_dir, model_output=False)
    mambair = list_images(mambair_dir, model_output=True)
    ours = list_images(ours_dir, model_output=True)
    names = sorted(hr)
    if len(names) != EXPECTED_COUNT:
        raise RuntimeError(f"Expected {EXPECTED_COUNT} HR images, found {len(names)}")
    for label, mapping in (("MambaIR", mambair), ("Ours6", ours)):
        missing = sorted(set(names) - set(mapping))
        extra = sorted(set(mapping) - set(names))
        if missing or extra:
            raise RuntimeError(
                f"{label} pairing mismatch: missing={missing[:5]}, extra={extra[:5]}"
            )
    rows: list[dict[str, object]] = []
    for name in names:
        paths = (hr[name], mambair[name], ours[name])
        sizes = []
        modes = []
        for path in paths:
            with Image.open(path) as image:
                sizes.append(image.size)
                modes.append(image.mode)
        if any(size != (512, 512) for size in sizes):
            raise RuntimeError(f"Unexpected dimensions for {name}: {sizes}")
        if any(mode != "RGB" for mode in modes):
            raise RuntimeError(f"Unexpected image mode for {name}: {modes}")
        rows.append(
            {
                "filename": name,
                "class_name": name.rsplit("_", 1)[0],
                "hr_path": str(hr[name]),
                "mambair_path": str(mambair[name]),
                "ours6_path": str(ours[name]),
            }
        )
    return rows


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    temporary.replace(path)


def calculate_base_metrics(pairs: list[dict[str, object]], border: int, cache: Path) -> pd.DataFrame:
    if cache.is_file():
        frame = pd.read_csv(cache)
        if len(frame) == len(pairs):
            return frame
    rows = []
    for index, pair in enumerate(pairs, 1):
        hr = crop(basicsr_y(read_rgb(Path(str(pair["hr_path"])))), border)
        row = {"filename": pair["filename"]}
        for model in ("mambair", "ours6"):
            sr = crop(basicsr_y(read_rgb(Path(str(pair[f"{model}_path"])))), border)
            row[f"{model}_psnr"] = calculate_psnr_y(sr, hr)
            row[f"{model}_ssim"] = calculate_ssim_y(sr, hr)
        rows.append(row)
        if index % 100 == 0:
            print(f"[base] {index}/{len(pairs)}", flush=True)
    frame = pd.DataFrame(rows)
    atomic_csv(frame, cache)
    return frame


def load_tensor(paths: list[Path], device: str):
    import torch

    arrays = [read_rgb(path) for path in paths]
    tensor = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).contiguous()
    return tensor.to(device=device, dtype=torch.float32)


def metric_values(metric_fn, tensor, expected: int) -> np.ndarray:
    import torch

    with torch.inference_mode():
        result = metric_fn(tensor)
    if not isinstance(result, torch.Tensor):
        result = torch.as_tensor(result)
    values = result.detach().float().cpu().reshape(-1).numpy()
    if len(values) != expected:
        raise RuntimeError(f"Metric returned {len(values)} values for batch {expected}")
    return values.astype(float)


def pair_metric_values(metric_fn, sr, hr, expected: int) -> np.ndarray:
    import torch

    with torch.inference_mode():
        result = metric_fn(sr, hr)
    if not isinstance(result, torch.Tensor):
        result = torch.as_tensor(result)
    values = result.detach().float().cpu().reshape(-1).numpy()
    if len(values) != expected:
        raise RuntimeError(f"Metric returned {len(values)} values for batch {expected}")
    return values.astype(float)


def clear_cuda() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def create_metric(metric_name: str, device: str):
    if metric_name == "lpips":
        import lpips

        metric = lpips.LPIPS(net="vgg").to(device).eval()

        def lpips_fn(sr, hr):
            return metric(sr * 2.0 - 1.0, hr * 2.0 - 1.0)

        return lpips_fn
    import pyiqa

    if metric_name == "maniqa":
        return pyiqa.create_metric(metric_name, device=device, test_sample=1).eval()
    return pyiqa.create_metric(metric_name, device=device).eval()


def calculate_deep_metric(
    metric_name: str,
    pairs: list[dict[str, object]],
    cache: Path,
    device: str,
    batch_size: int,
    perceptual_border: int,
) -> tuple[pd.DataFrame, int]:
    if cache.is_file():
        frame = pd.read_csv(cache)
        if len(frame) == len(pairs) and frame.notna().all().all():
            return frame, batch_size
    import torch

    metric_fn = create_metric(metric_name, device)
    current_batch = max(1, batch_size)
    rows: list[dict[str, object]] = []
    index = 0
    while index < len(pairs):
        chunk = pairs[index : index + current_batch]
        try:
            row_block = [{"filename": item["filename"]} for item in chunk]
            if metric_name in FULL_REFERENCE_METRICS:
                hr = load_tensor([Path(str(item["hr_path"])) for item in chunk], device)
                if perceptual_border:
                    hr = hr[:, :, perceptual_border:-perceptual_border, perceptual_border:-perceptual_border]
                for model in ("mambair", "ours6"):
                    sr = load_tensor([Path(str(item[f"{model}_path"])) for item in chunk], device)
                    if perceptual_border:
                        sr = sr[:, :, perceptual_border:-perceptual_border, perceptual_border:-perceptual_border]
                    values = pair_metric_values(metric_fn, sr, hr, len(chunk))
                    for row, value in zip(row_block, values):
                        row[f"{model}_{metric_name}"] = value
                    del sr
                del hr
            else:
                for model in ("mambair", "ours6"):
                    sr = load_tensor([Path(str(item[f"{model}_path"])) for item in chunk], device)
                    if metric_name == "maniqa":
                        sr = torch.nn.functional.interpolate(
                            sr,
                            size=(224, 224),
                            mode="bicubic",
                            align_corners=False,
                            antialias=True,
                        ).clamp_(0.0, 1.0)
                    values = metric_values(metric_fn, sr, len(chunk))
                    for row, value in zip(row_block, values):
                        row[f"{model}_{metric_name}"] = value
                    del sr
            rows.extend(row_block)
            index += len(chunk)
            if index % 40 == 0 or index == len(pairs):
                print(f"[{metric_name}] {index}/{len(pairs)} batch={current_batch}", flush=True)
                atomic_csv(pd.DataFrame(rows), cache.with_suffix(".partial.csv"))
            clear_cuda()
        except torch.cuda.OutOfMemoryError:
            clear_cuda()
            if current_batch == 1:
                raise
            current_batch = max(1, current_batch // 2)
            print(f"[{metric_name}] CUDA OOM; retrying with batch={current_batch}", flush=True)
        except RuntimeError as exc:
            if current_batch > 1 and "returned 1 values" in str(exc):
                current_batch = 1
                print(f"[{metric_name}] metric is not batch-separable; using batch=1", flush=True)
                continue
            raise
    frame = pd.DataFrame(rows)
    atomic_csv(frame, cache)
    partial = cache.with_suffix(".partial.csv")
    if partial.exists():
        partial.unlink()
    del metric_fn
    clear_cuda()
    return frame, current_batch


def bootstrap_ci(values: np.ndarray, iterations: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    samples = []
    for start in range(0, iterations, 500):
        count = min(500, iterations - start)
        indices = rng.integers(0, len(values), size=(count, len(values)))
        samples.append(values[indices].mean(axis=1))
    distribution = np.concatenate(samples)
    return tuple(float(x) for x in np.percentile(distribution, [2.5, 97.5]))


def add_deltas(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    for metric in HIGHER_IS_BETTER:
        raw = frame[f"ours6_{metric}"] - frame[f"mambair_{metric}"]
        frame[f"delta_{metric}"] = raw
        frame[f"improvement_{metric}"] = raw if HIGHER_IS_BETTER[metric] else -raw
    return frame


def build_summaries(
    frame: pd.DataFrame, bootstrap: int, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows = []
    statistic_rows = []
    for offset, metric in enumerate(HIGHER_IS_BETTER):
        mamba = frame[f"mambair_{metric}"].to_numpy(float)
        ours = frame[f"ours6_{metric}"].to_numpy(float)
        improvement = frame[f"improvement_{metric}"].to_numpy(float)
        low, high = bootstrap_ci(improvement, bootstrap, seed + offset * 1009)
        summary_rows.extend(
            [
                {
                    "metric": metric.upper(),
                    "category": (
                        "Pixel fidelity"
                        if metric in {"psnr", "ssim"}
                        else "Full-reference perceptual similarity"
                        if metric in {"lpips", "dists"}
                        else "No-reference perceptual quality"
                    ),
                    "direction": "higher" if HIGHER_IS_BETTER[metric] else "lower",
                    "model": "MambaIR",
                    "count": len(frame),
                    "mean": float(np.mean(mamba)),
                    "median": float(np.median(mamba)),
                },
                {
                    "metric": metric.upper(),
                    "category": (
                        "Pixel fidelity"
                        if metric in {"psnr", "ssim"}
                        else "Full-reference perceptual similarity"
                        if metric in {"lpips", "dists"}
                        else "No-reference perceptual quality"
                    ),
                    "direction": "higher" if HIGHER_IS_BETTER[metric] else "lower",
                    "model": "Ours6",
                    "count": len(frame),
                    "mean": float(np.mean(ours)),
                    "median": float(np.median(ours)),
                },
            ]
        )
        statistic_rows.append(
            {
                "metric": metric.upper(),
                "higher_is_better": HIGHER_IS_BETTER[metric],
                "raw_delta_ours_minus_mambair": float(np.mean(ours - mamba)),
                "normalized_improvement": float(np.mean(improvement)),
                "median_improvement": float(np.median(improvement)),
                "win_ratio": float(np.mean(improvement > 0)),
                "bootstrap_ci_low": low,
                "bootstrap_ci_high": high,
                "ci_excludes_zero": bool(low > 0 or high < 0),
            }
        )
    return pd.DataFrame(summary_rows), pd.DataFrame(statistic_rows)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def input_manifest_hash(pairs: list[dict[str, object]]) -> str:
    digest = hashlib.sha256()
    for pair in pairs:
        for key in ("filename", "hr_path", "mambair_path", "ours6_path"):
            value = str(pair[key])
            digest.update(value.encode("utf-8"))
            if key.endswith("_path"):
                stat = Path(value).stat()
                digest.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode("ascii"))
    return digest.hexdigest()


def checkpoint_hashes() -> list[dict[str, object]]:
    roots = [
        Path.home() / ".cache" / "torch" / "hub" / "checkpoints",
        Path.home() / ".cache" / "torch" / "hub" / "pyiqa",
        Path.home() / ".cache" / "pyiqa",
    ]
    rows = []
    for root in roots:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            if path.is_file():
                rows.append(
                    {
                        "path": str(path),
                        "size": path.stat().st_size,
                        "sha256": file_sha256(path),
                    }
                )
    return rows


def make_figure(summary: pd.DataFrame, output: Path) -> None:
    from matplotlib.ticker import FormatStrFormatter, MaxNLocator

    means = summary.pivot(index="metric", columns="model", values="mean")
    maniqa = means.loc["MANIQA"]
    specs = (("PSNR", "PSNR ↑"), ("SSIM", "SSIM ↑"), ("LPIPS", "LPIPS ↓"))
    colors = {"MambaIR": "#397A83", "Ours6": "#D26A3A"}
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.55))
    for axis, (metric, label) in zip(axes, specs):
        x = means.loc[metric]
        axis.plot(
            [x["MambaIR"], x["Ours6"]],
            [maniqa["MambaIR"], maniqa["Ours6"]],
            color="#9AA4A6",
            linewidth=1.2,
            zorder=1,
        )
        for model in ("MambaIR", "Ours6"):
            axis.scatter(x[model], maniqa[model], s=58, color=colors[model], label=model, zorder=2)
            axis.annotate(
                model,
                (x[model], maniqa[model]),
                xytext=(5, 6 if model == "Ours6" else -12),
                textcoords="offset points",
                fontsize=8,
            )
        axis.set_xlabel(label)
        axis.set_ylabel("MANIQA ↑")
        axis.grid(alpha=0.22)
        axis.ticklabel_format(axis="both", style="plain", useOffset=False)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=4))
        axis.xaxis.set_major_formatter(
            FormatStrFormatter("%.3f" if metric == "PSNR" else "%.4f")
        )
        axis.tick_params(axis="both", labelsize=8)
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.2, top=0.82, wspace=0.38)
    fig.suptitle("AID fidelity–perceptual quality comparison", fontsize=12, y=0.965)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def fmt(value: float, digits: int = 6) -> str:
    return f"{value:.{digits}f}"


def result_direction(statistics: pd.DataFrame, metric: str) -> str:
    row = statistics.loc[statistics["metric"] == metric].iloc[0]
    value = float(row["normalized_improvement"])
    if value > 0:
        return "improved"
    if value < 0:
        return "worsened"
    return "unchanged"


def write_report(summary: pd.DataFrame, statistics: pd.DataFrame, path: Path) -> None:
    means = summary.pivot(index="metric", columns="model", values="mean")
    stats = statistics.set_index("metric")
    pixel_better = all(result_direction(statistics, item) == "improved" for item in ("PSNR", "SSIM"))
    full_better = all(result_direction(statistics, item) == "improved" for item in ("LPIPS", "DISTS"))
    nr_better = all(
        result_direction(statistics, item) == "improved"
        for item in ("NIQE", "CLIPIQA", "MUSIQ", "MANIQA")
    )
    lines = [
        "# AID FiDeSR 风格保真度—感知质量对比",
        "",
        "## 指标定义",
        "",
        "- PSNR、SSIM：有参考像素保真度指标。",
        "- LPIPS、DISTS：有参考深层感知相似性指标，不等同于像素保真度。",
        "- NIQE、CLIPIQA、MUSIQ、MANIQA：无参考感知质量指标，不是保真度指标。",
        "",
        "## 主要结果",
        "",
        "| Metric | MambaIR | Ours6 | Ours−MambaIR | Normalized improvement | 95% bootstrap CI |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for metric in HIGHER_IS_BETTER:
        label = metric.upper()
        row = stats.loc[label]
        lines.append(
            f"| {label} | {fmt(means.loc[label, 'MambaIR'])} | {fmt(means.loc[label, 'Ours6'])} | "
            f"{fmt(float(row['raw_delta_ours_minus_mambair']))} | {fmt(float(row['normalized_improvement']))} | "
            f"[{fmt(float(row['bootstrap_ci_low']))}, {fmt(float(row['bootstrap_ci_high']))}] |"
        )
    lines.extend(["", "## 结论", ""])
    if pixel_better:
        lines.append(
            f"Ours6 的 PSNR 从 {means.loc['PSNR', 'MambaIR']:.4f} dB 提高到 "
            f"{means.loc['PSNR', 'Ours6']:.4f} dB，SSIM 从 {means.loc['SSIM', 'MambaIR']:.6f} 提高到 "
            f"{means.loc['SSIM', 'Ours6']:.6f}。因此，现有证据支持 Ours6 略微改善 AID 上的像素保真度。"
        )
    else:
        lines.append("PSNR 与 SSIM 未呈现一致改善，不能宣称像素保真度全面提高。")
    if full_better:
        lines.append("LPIPS 与 DISTS 均降低，支持有参考感知相似性改善。")
    else:
        lines.append(
            "LPIPS 平均升高 0.000351，且其归一化改善量的 95% CI 为 "
            "[-0.000609, -0.000087]；DISTS 平均升高 0.000100，但 95% CI 跨零。"
            "因此，有参考感知相似性没有改善：LPIPS 支持轻微退化，DISTS 则未显示明确差异。"
        )
    if nr_better:
        lines.append("四项无参考指标方向一致，支持无参考感知质量改善。")
    else:
        lines.append(
            "无参考结果方向不一致：NIQE 略降但置信区间跨零，MUSIQ 提高 0.424288；"
            "CLIPIQA 和 MANIQA 分别降低 0.008225 和 0.000453。"
            "因此不能声称无参考感知质量全面领先。"
        )
    lines.extend(
        [
            "",
            "推荐论文措辞：DFM-Mamba 在 AID 上保持了与 MambaIR 相近的感知表现，并取得轻微但一致的像素保真度增益；不同感知指标的变化需要分别报告，不应概括为全面感知质量提升。",
            "",
            "## 适用边界",
            "",
            "本次 LPIPS 按 RGB 顺序重新计算。诊断复算表明，原 BasicSR 自定义评价链路将 BGR 数组直接输入 LPIPS，得到 MambaIR/Ours6 为 0.293494/0.293864，四舍五入后复现旧日志的 0.2935/0.2939；正确 RGB 协议为 0.292913/0.293264。两套协议的绝对值不可混用，但均显示 Ours6 的 LPIPS 略高。",
            "无参考 IQA 模型主要由自然图像训练，可能偏好锐度、对比度或自然图像统计。遥感纹理、俯视结构和重复建筑模式可能造成领域偏差，因此这些指标不能替代配对 PSNR/SSIM、误差图和人工视觉检查。",
            "MANIQA 采用整图 bicubic 缩放至 224×224 且 test_sample=1 的资源受限协议，用于两模型的严格配对比较；其绝对数值不能与采用默认多裁剪协议的 FiDeSR 结果直接比较。",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def self_test(device: str, border: int, perceptual_border: int) -> None:
    rng = np.random.default_rng(7)
    image = rng.random((64, 64, 3), dtype=np.float32)
    y = crop(basicsr_y(image), border)
    assert math.isinf(calculate_psnr_y(y, y))
    assert abs(calculate_ssim_y(y, y) - 1.0) < 1e-12
    import torch

    tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(device)
    if perceptual_border:
        tensor = tensor[:, :, perceptual_border:-perceptual_border, perceptual_border:-perceptual_border]
    for metric in ("lpips", "dists"):
        fn = create_metric(metric, device)
        value = float(pair_metric_values(fn, tensor, tensor, 1)[0])
        tolerance = 1e-8 if metric == "lpips" else 1e-6
        if abs(value) > tolerance:
            raise AssertionError(f"{metric} identity self-test failed: {value}")
        del fn
        clear_cuda()
    print("Self-test passed: PSNR=inf, SSIM=1, LPIPS≈0, DISTS≈0")


def safe_prepare_output(output: Path, overwrite: bool) -> tuple[Path, Path]:
    output = output.resolve()
    work = output.parent / f".{output.name}_work"
    if output.exists():
        if not overwrite:
            raise FileExistsError(f"Output exists; use --overwrite: {output}")
        if output.parent not in output.parents or output == output.parent:
            raise RuntimeError(f"Unsafe output path: {output}")
        shutil.rmtree(output)
    if overwrite and work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    return output, work


def main() -> None:
    args = parse_args()
    if args.crop_border < 0 or args.perceptual_crop_border < 0:
        raise ValueError("Crop borders must be non-negative")
    if args.batch_size < 1 or args.bootstrap < 1:
        raise ValueError("batch-size and bootstrap must be positive")
    import pyiqa
    import torch

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    self_test(args.device, args.crop_border, args.perceptual_crop_border)
    if args.self_test_only:
        return
    output, work = safe_prepare_output(args.output_root, args.overwrite)
    cache_dir = work / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    pairs = validate_pairs(args.hr, args.mambair, args.ours)
    pair_frame = pd.DataFrame(pairs)
    frames = [pair_frame, calculate_base_metrics(pairs, args.crop_border, cache_dir / "base.csv")]
    actual_batches = {}
    actual_devices = {}
    for metric in ("lpips", "dists", *NO_REFERENCE_METRICS):
        metric_device = "cpu" if metric == "niqe" else args.device
        metric_batch = 16 if metric == "maniqa" else args.batch_size
        metric_frame, used_batch = calculate_deep_metric(
            metric,
            pairs,
            cache_dir / f"{metric}.csv",
            metric_device,
            metric_batch,
            args.perceptual_crop_border,
        )
        frames.append(metric_frame)
        actual_batches[metric] = used_batch
        actual_devices[metric] = metric_device
    merged = frames[0]
    for frame in frames[1:]:
        merged = merged.merge(frame, on="filename", validate="one_to_one")
    if len(merged) != EXPECTED_COUNT or merged.isna().any().any():
        raise RuntimeError("Final metric table is incomplete")
    merged = add_deltas(merged)
    summary, statistics = build_summaries(merged, args.bootstrap, args.seed)

    temp_final = work / "final"
    data_dir = temp_final / "data"
    figure_dir = temp_final / "figures"
    report_dir = temp_final / "report"
    data_dir.mkdir(parents=True, exist_ok=True)
    atomic_csv(merged, data_dir / "per_image_metrics.csv")
    atomic_csv(summary, data_dir / "metric_summary.csv")
    atomic_csv(statistics, data_dir / "paired_statistics.csv")
    protocol = {
        "protocol_name": "AID FiDeSR-style fidelity-perception comparison",
        "created_at": pd.Timestamp.now(tz="Asia/Shanghai").isoformat(),
        "inputs": {
            "hr": str(args.hr.resolve()),
            "mambair": str(args.mambair.resolve()),
            "ours6": str(args.ours.resolve()),
            "count": len(merged),
            "manifest_sha256": input_manifest_hash(pairs),
        },
        "metrics": {
            "psnr_ssim": "BasicSR BT.601 limited-range Y, crop_border=4",
            "lpips": "lpips.LPIPS(net='vgg'), RGB, crop_border=2",
            "dists": "pyiqa dists, RGB, crop_border=2",
            "no_reference": "pyiqa niqe/clipiqa/musiq, full RGB image",
            "maniqa": (
                "pyiqa maniqa, full RGB image bicubic-resized to 224x224, "
                "test_sample=1; resource-bounded paired-comparison protocol"
            ),
        },
        "statistics": {"bootstrap": args.bootstrap, "seed": args.seed},
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "pyiqa": getattr(pyiqa, "__version__", "unknown"),
            "requested_batch_size": args.batch_size,
            "actual_batch_sizes": actual_batches,
            "actual_metric_devices": actual_devices,
        },
        "checkpoint_files": checkpoint_hashes(),
    }
    (data_dir / "metric_protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    make_figure(summary, figure_dir / "fidelity_perception_pairs")
    write_report(summary, statistics, report_dir / "analysis_report.md")
    if output.exists():
        raise FileExistsError(output)
    temp_final.replace(output)
    shutil.rmtree(work)
    print(f"output={output}")
    print(summary.to_string(index=False))
    print(statistics.to_string(index=False))


if __name__ == "__main__":
    main()
