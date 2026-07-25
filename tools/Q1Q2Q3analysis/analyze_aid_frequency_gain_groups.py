from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import stats


DEFAULT_ROOT = Path(r"D:\data\AID_dataset\val_quartiles_sobel")
DEFAULT_HR = Path(r"D:\data\AID_dataset\val\HR")
DEFAULT_LQ = Path(r"D:\data\AID_dataset\val\LQ")
DEFAULT_MAPPING = DEFAULT_ROOT / "mapping.csv"
DEFAULT_MAMBAIR = Path(
    r"C:\Users\64867\Desktop\实验结果最新\真实对比\mambair\test\AID"
)
DEFAULT_OURS = Path(
    r"C:\Users\64867\Desktop\实验结果最新\真实对比\ours6_all_dwt_fullfuture\test\AID"
)
DEFAULT_MATLAB_FUNCTIONS = Path(
    r"C:\Users\64867\Desktop\实验结果最新\真实对比\ours6_modify\MambaIR-main"
    r"\basicsr\utils\matlab_functions.py"
)
MODEL_SUFFIX = "_test_MambaIR_SR_x4"
GROUPS_Q = ("Q1", "Q2", "Q3")
GROUPS_G = ("G1", "G2", "G3")
EXPECTED_Q_COUNTS = {"Q1": 225, "Q2": 450, "Q3": 225}
EXPECTED_G_COUNTS = {"G1": 225, "G2": 450, "G3": 225}
IMAGE_COLUMNS = ("filename", "class_name", "frequency_group", "gain_group")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze AID frequency complexity and paired Ours6/MambaIR gains."
    )
    parser.add_argument("--hr", type=Path, default=DEFAULT_HR)
    parser.add_argument("--lq", type=Path, default=DEFAULT_LQ)
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument("--mambair", type=Path, default=DEFAULT_MAMBAIR)
    parser.add_argument("--ours", type=Path, default=DEFAULT_OURS)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--matlab-functions", type=Path, default=DEFAULT_MATLAB_FUNCTIONS)
    parser.add_argument("--crop-border", type=int, default=4)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20_260_714)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--self-test-only", action="store_true")
    return parser.parse_args()


def canonical_name(path: Path) -> str:
    stem = path.stem
    if stem.endswith(MODEL_SUFFIX):
        stem = stem[: -len(MODEL_SUFFIX)]
    return f"{stem}.png"


def list_pngs(directory: Path, model_output: bool = False) -> dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing directory: {directory}")
    result: dict[str, Path] = {}
    for path in sorted(directory.glob("*.png")):
        name = canonical_name(path) if model_output else path.name
        if name in result:
            raise ValueError(f"Duplicate canonical filename {name} in {directory}")
        result[name] = path
    return result


def read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        if image.mode != "RGB":
            raise ValueError(f"Expected RGB PNG, got {image.mode}: {path}")
        return np.asarray(image, dtype=np.float64) / 255.0


def basicsr_y(rgb: np.ndarray) -> np.ndarray:
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected HWC RGB, got {rgb.shape}")
    return (
        65.481 * rgb[..., 0]
        + 128.553 * rgb[..., 1]
        + 24.966 * rgb[..., 2]
        + 16.0
    ) / 255.0


def crop_image(image: np.ndarray, border: int) -> np.ndarray:
    if border == 0:
        return image
    if min(image.shape[:2]) <= 2 * border:
        raise ValueError(f"Image {image.shape} too small for crop border {border}")
    return image[border:-border, border:-border, ...]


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


def sobel_magnitude(y: np.ndarray) -> np.ndarray:
    padded = np.pad(y, 1, mode="reflect")
    gx = (
        -padded[:-2, :-2]
        + padded[:-2, 2:]
        - 2.0 * padded[1:-1, :-2]
        + 2.0 * padded[1:-1, 2:]
        - padded[2:, :-2]
        + padded[2:, 2:]
    ) / 8.0
    gy = (
        -padded[:-2, :-2]
        - 2.0 * padded[:-2, 1:-1]
        - padded[:-2, 2:]
        + padded[2:, :-2]
        + 2.0 * padded[2:, 1:-1]
        + padded[2:, 2:]
    ) / 8.0
    return np.sqrt(gx * gx + gy * gy)


def haar_subbands(y: np.ndarray) -> dict[str, np.ndarray]:
    if y.shape[0] % 2 or y.shape[1] % 2:
        raise ValueError(f"Haar input must have even dimensions, got {y.shape}")
    a = y[0::2, 0::2] / 2.0
    b = y[0::2, 1::2] / 2.0
    c = y[1::2, 0::2] / 2.0
    d = y[1::2, 1::2] / 2.0
    return {
        "ll": a + b + c + d,
        "lh": -a - b + c + d,
        "hl": -a + b - c + d,
        "hh": a - b - c + d,
    }


def model_metrics(sr_y: np.ndarray, hr_y: np.ndarray) -> dict[str, float]:
    grad_mae = float(np.mean(np.abs(sobel_magnitude(sr_y) - sobel_magnitude(hr_y))))
    sr_bands = haar_subbands(sr_y)
    hr_bands = haar_subbands(hr_y)
    hf = {
        band: float(np.mean(np.abs(sr_bands[band] - hr_bands[band])))
        for band in ("lh", "hl", "hh")
    }
    return {
        "psnr": calculate_psnr_y(sr_y, hr_y),
        "ssim": calculate_ssim_y(sr_y, hr_y),
        "grad_mae": grad_mae,
        "lh_mae": hf["lh"],
        "hl_mae": hf["hl"],
        "hh_mae": hf["hh"],
        "hf_mae": float(np.mean(list(hf.values()))),
    }


def run_self_tests() -> None:
    rng = np.random.default_rng(123)
    image = rng.random((64, 64))
    assert math.isinf(calculate_psnr_y(image, image))
    assert abs(calculate_ssim_y(image, image) - 1.0) < 1e-12
    same = model_metrics(image, image)
    assert same["grad_mae"] == 0.0
    assert same["hf_mae"] == 0.0

    horizontal = np.tile(np.arange(8)[:, None] % 2, (1, 8)).astype(float)
    vertical = np.tile(np.arange(8)[None, :] % 2, (8, 1)).astype(float)
    checker = (horizontal + vertical) % 2
    hb = haar_subbands(horizontal)
    vb = haar_subbands(vertical)
    cb = haar_subbands(checker)
    assert np.mean(np.abs(hb["lh"])) > 0.9 and np.max(np.abs(hb["hl"])) == 0
    assert np.mean(np.abs(vb["hl"])) > 0.9 and np.max(np.abs(vb["lh"])) == 0
    assert np.mean(np.abs(cb["hh"])) > 0.9
    constant = np.full((8, 8, 3), 0.375, dtype=np.float64)
    resized = matlab_bicubic_imresize(constant, 4)
    assert resized.shape == (32, 32, 3)
    assert np.max(np.abs(resized - constant[0, 0])) < 1e-12


def validate_image_sets(
    hr: dict[str, Path],
    lq: dict[str, Path],
    mambair: dict[str, Path],
    ours: dict[str, Path],
) -> None:
    expected = set(hr)
    if len(expected) != 900:
        raise ValueError(f"Expected 900 HR images, found {len(expected)}")
    for label, images in (("LQ", lq), ("MambaIR", mambair), ("Ours6", ours)):
        missing = sorted(expected - set(images))
        extra = sorted(set(images) - expected)
        if missing or extra:
            raise ValueError(f"{label} mismatch; missing={missing[:5]}, extra={extra[:5]}")


def read_frequency_mapping(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig")
    required = {
        "filename",
        "class_name",
        "sobel_score",
        "high_gradient_ratio",
        "global_rank",
        "frequency_group",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Mapping missing columns: {sorted(missing)}")
    if len(frame) != 900 or frame["filename"].nunique() != 900:
        raise ValueError("Mapping must contain 900 unique filenames")
    counts = frame["frequency_group"].value_counts().to_dict()
    if counts != EXPECTED_Q_COUNTS:
        raise ValueError(f"Unexpected Q counts: {counts}")
    return frame


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bootstrap_ci(values: np.ndarray, iterations: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means: list[np.ndarray] = []
    for start in range(0, iterations, 1000):
        batch = min(1000, iterations - start)
        indices = rng.integers(0, len(values), size=(batch, len(values)))
        means.append(values[indices].mean(axis=1))
    samples = np.concatenate(means)
    return float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


def summarize_subset(
    frame: pd.DataFrame, label_type: str, label: str, iterations: int, seed: int
) -> dict[str, object]:
    delta = frame["delta_psnr"].to_numpy(float)
    minimum = frame.loc[frame["delta_psnr"].idxmin()]
    maximum = frame.loc[frame["delta_psnr"].idxmax()]
    result: dict[str, object] = {
        "group_type": label_type,
        "group": label,
        "count": len(frame),
        "mambair_psnr_mean": frame["mambair_psnr"].mean(),
        "ours6_psnr_mean": frame["ours6_psnr"].mean(),
        "delta_psnr_mean": frame["delta_psnr"].mean(),
        "delta_psnr_median": frame["delta_psnr"].median(),
        "mambair_ssim_mean": frame["mambair_ssim"].mean(),
        "ours6_ssim_mean": frame["ours6_ssim"].mean(),
        "delta_ssim_mean": frame["delta_ssim"].mean(),
        "mambair_grad_mae_mean": frame["mambair_grad_mae"].mean(),
        "ours6_grad_mae_mean": frame["ours6_grad_mae"].mean(),
        "grad_reduction_mean": frame["grad_reduction"].mean(),
        "mambair_hf_mae_mean": frame["mambair_hf_mae"].mean(),
        "ours6_hf_mae_mean": frame["ours6_hf_mae"].mean(),
        "hf_reduction_mean": frame["hf_reduction"].mean(),
        "positive_psnr_ratio": float(np.mean(delta > 0)),
        "gain_status_regression": int(np.sum(frame["gain_status"] == "regression")),
        "gain_status_comparable": int(np.sum(frame["gain_status"] == "comparable")),
        "gain_status_improvement": int(np.sum(frame["gain_status"] == "improvement")),
        "min_delta_psnr": minimum["delta_psnr"],
        "min_delta_filename": minimum["filename"],
        "max_delta_psnr": maximum["delta_psnr"],
        "max_delta_filename": maximum["filename"],
        "sobel_mean": frame["sobel_score"].mean(),
    }
    ci_specs = (
        ("delta_psnr", "delta_psnr_ci"),
        ("delta_ssim", "delta_ssim_ci"),
        ("grad_reduction", "grad_reduction_ci"),
        ("hf_reduction", "hf_reduction_ci"),
    )
    for offset, (column, prefix) in enumerate(ci_specs):
        low, high = bootstrap_ci(
            frame[column].to_numpy(float), iterations, seed + offset * 1009
        )
        result[f"{prefix}_low"] = low
        result[f"{prefix}_high"] = high
    return result


def within_class_permutation(
    frame: pd.DataFrame, iterations: int, seed: int
) -> tuple[float, float]:
    x = frame["sobel_score"] - frame.groupby("class_name")["sobel_score"].transform("mean")
    y = frame["delta_psnr"] - frame.groupby("class_name")["delta_psnr"].transform("mean")
    observed = float(stats.spearmanr(x, y).statistic)
    x_rank = stats.rankdata(x.to_numpy(float))
    y_rank = stats.rankdata(y.to_numpy(float))
    x_center = x_rank - x_rank.mean()
    x_norm = math.sqrt(float(np.sum(x_center**2)))
    class_indices = [indices.to_numpy() for _, indices in frame.groupby("class_name").groups.items()]
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(iterations):
        permuted = y_rank.copy()
        for indices in class_indices:
            permuted[indices] = permuted[rng.permutation(indices)]
        centered = permuted - permuted.mean()
        rho = float(np.dot(x_center, centered)) / (
            x_norm * math.sqrt(float(np.sum(centered**2)))
        )
        if abs(rho) >= abs(observed):
            exceed += 1
    p_value = (exceed + 1) / (iterations + 1)
    return observed, float(p_value)


def write_csv(path: Path, rows: list[dict[str, object]] | pd.DataFrame) -> None:
    if isinstance(rows, pd.DataFrame):
        rows.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.12g")
    else:
        pd.DataFrame(rows).to_csv(
            path, index=False, encoding="utf-8-sig", float_format="%.12g"
        )


def configure_plotting() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linewidth": 0.6,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def save_figure(fig: plt.Figure, directory: Path, stem: str) -> None:
    fig.savefig(directory / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(directory / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def create_statistical_figures(
    frame: pd.DataFrame,
    q_summary: pd.DataFrame,
    counts: pd.DataFrame,
    proportions: pd.DataFrame,
    statistics_rows: list[dict[str, object]],
    output: Path,
    seed: int,
) -> None:
    configure_plotting()
    colors_q = ["#3C8D7A", "#7A7F87", "#D27A35"]
    colors_g = ["#B64B4B", "#7A7F87", "#3C8D7A"]

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    data = [frame.loc[frame.frequency_group == g, "delta_psnr"] for g in GROUPS_Q]
    box = ax.boxplot(
        data, tick_labels=GROUPS_Q, patch_artist=True, showmeans=True, showfliers=False
    )
    for patch, color in zip(box["boxes"], colors_q):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
    rng = np.random.default_rng(seed)
    for index, values in enumerate(data, 1):
        jitter = rng.normal(index, 0.045, len(values))
        ax.scatter(jitter, values, s=7, alpha=0.22, color=colors_q[index - 1], linewidths=0)
    ax.axhline(0, color="#333333", linewidth=1, linestyle="--")
    ax.set_xlabel("HR Sobel frequency group")
    ax.set_ylabel("Ours6 - MambaIR PSNR (dB)")
    ax.set_title("Paired PSNR gain by frequency complexity")
    save_figure(fig, output, "q_delta_psnr_boxplot")

    spearman = next(row for row in statistics_rows if row["test"] == "spearman_all")
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for group, color in zip(GROUPS_Q, colors_q):
        subset = frame[frame.frequency_group == group]
        ax.scatter(
            subset.sobel_score,
            subset.delta_psnr,
            s=12,
            alpha=0.48,
            color=color,
            label=group,
            linewidths=0,
        )
    coefficients = np.polyfit(frame.sobel_score, frame.delta_psnr, 1)
    x_line = np.linspace(frame.sobel_score.min(), frame.sobel_score.max(), 200)
    ax.plot(x_line, np.polyval(coefficients, x_line), color="#222222", linewidth=1.5)
    ax.axhline(0, color="#555555", linewidth=0.9, linestyle="--")
    ax.text(
        0.02,
        0.97,
        f"Spearman rho={spearman['statistic']:.3f}, p={spearman['p_value']:.3g}",
        transform=ax.transAxes,
        va="top",
    )
    ax.set_xlabel("HR Sobel complexity")
    ax.set_ylabel("Ours6 - MambaIR PSNR (dB)")
    ax.set_title("Frequency complexity versus paired PSNR gain")
    ax.legend(frameon=False)
    save_figure(fig, output, "sobel_delta_psnr_scatter")

    for matrix, stem, title, value_format in (
        (counts, "q_g_count_heatmap", "Q x G image counts", "d"),
        (proportions, "q_g_row_proportion_heatmap", "Q x G row proportions", ".1%"),
    ):
        fig, ax = plt.subplots(figsize=(5.4, 4.0))
        values = matrix.to_numpy()
        image = ax.imshow(values, cmap="RdYlGn", aspect="auto")
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                text = format(values[i, j], value_format)
                ax.text(j, i, text, ha="center", va="center", color="#202020")
        ax.set_xticks(range(3), GROUPS_G)
        ax.set_yticks(range(3), GROUPS_Q)
        ax.set_xlabel("PSNR gain group")
        ax.set_ylabel("HR frequency group")
        ax.set_title(title)
        fig.colorbar(image, ax=ax, shrink=0.82)
        save_figure(fig, output, stem)

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    data = [frame.loc[frame.gain_group == g, "sobel_score"] for g in GROUPS_G]
    box = ax.boxplot(
        data, tick_labels=GROUPS_G, patch_artist=True, showmeans=True, showfliers=False
    )
    for patch, color in zip(box["boxes"], colors_g):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
    ax.set_xlabel("PSNR gain group")
    ax.set_ylabel("HR Sobel complexity")
    ax.set_title("Frequency complexity by PSNR gain group")
    save_figure(fig, output, "g_sobel_boxplot")

    q_order = q_summary.set_index("group").loc[list(GROUPS_Q)]
    metrics = [
        ("delta_psnr_mean", "Mean Delta PSNR (dB)", 1.0),
        ("grad_reduction_mean", "Grad-MAE reduction (x1e3)", 1000.0),
        ("hf_reduction_mean", "HF-MAE reduction (x1e3)", 1000.0),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.5))
    for ax, (column, title, scale) in zip(axes, metrics):
        values = q_order[column].to_numpy(float) * scale
        ax.bar(GROUPS_Q, values, color=colors_q, alpha=0.82)
        ax.axhline(0, color="#333333", linewidth=0.8)
        ax.set_title(title)
        for i, value in enumerate(values):
            ax.text(i, value, f"{value:.3f}", ha="center", va="bottom" if value >= 0 else "top")
    fig.suptitle("Ours6 improvement by HR frequency group", y=1.02)
    save_figure(fig, output, "q_metric_improvements")


def cubic_kernel(x: np.ndarray) -> np.ndarray:
    absolute = np.abs(x)
    absolute2 = absolute**2
    absolute3 = absolute**3
    return (
        (1.5 * absolute3 - 2.5 * absolute2 + 1.0) * (absolute <= 1)
        + (-0.5 * absolute3 + 2.5 * absolute2 - 4.0 * absolute + 2.0)
        * ((absolute > 1) & (absolute <= 2))
    )


def resize_weights_indices(
    input_length: int, output_length: int, scale: float, antialiasing: bool
) -> tuple[np.ndarray, np.ndarray, int, int]:
    kernel_width = 4.0
    if scale < 1 and antialiasing:
        kernel_width /= scale
    x = np.linspace(1, output_length, output_length)
    u = x / scale + 0.5 * (1 - 1 / scale)
    left = np.floor(u - kernel_width / 2)
    support = math.ceil(kernel_width) + 2
    indices = left[:, None] + np.arange(support)[None, :]
    distance = u[:, None] - indices
    if scale < 1 and antialiasing:
        weights = scale * cubic_kernel(distance * scale)
    else:
        weights = cubic_kernel(distance)
    weights /= weights.sum(axis=1, keepdims=True)
    if np.allclose(weights[:, 0], 0):
        weights = weights[:, 1:-1]
        indices = indices[:, 1:-1]
    if np.allclose(weights[:, -1], 0):
        weights = weights[:, :-1]
        indices = indices[:, :-1]
    start = int(-indices.min() + 1)
    end = int(indices.max() - input_length)
    indices = (indices + start - 1).astype(np.int64)
    return weights, indices, start, end


def matlab_bicubic_imresize(
    image: np.ndarray, scale: float, antialiasing: bool = True
) -> np.ndarray:
    """Pure NumPy port of BasicSR's MATLAB-compatible bicubic imresize."""
    squeeze = image.ndim == 2
    if squeeze:
        image = image[..., None]
    if image.ndim != 3:
        raise ValueError(f"Expected HW or HWC image, got {image.shape}")
    input_h, input_w, _ = image.shape
    output_h = math.ceil(input_h * scale)
    output_w = math.ceil(input_w * scale)
    weights_h, indices_h, pad_h_start, pad_h_end = resize_weights_indices(
        input_h, output_h, scale, antialiasing
    )
    weights_w, indices_w, pad_w_start, pad_w_end = resize_weights_indices(
        input_w, output_w, scale, antialiasing
    )
    augmented_h = np.pad(
        image,
        ((pad_h_start, pad_h_end), (0, 0), (0, 0)),
        mode="symmetric",
    )
    gathered_h = augmented_h[indices_h, :, :]
    output_h_pass = np.sum(gathered_h * weights_h[:, :, None, None], axis=1)
    augmented_w = np.pad(
        output_h_pass,
        ((0, 0), (pad_w_start, pad_w_end), (0, 0)),
        mode="symmetric",
    )
    gathered_w = augmented_w[:, indices_w, :]
    output = np.sum(gathered_w * weights_w[None, :, :, None], axis=2)
    return output[..., 0] if squeeze else output


def load_matlab_imresize(path: Path):
    # The source path is retained in the protocol for traceability. The bundled
    # runtime does not ship PyTorch, so use a direct NumPy port of that function.
    if not path.is_file():
        raise FileNotFoundError(f"Missing BasicSR matlab_functions.py reference: {path}")
    return matlab_bicubic_imresize


def highest_energy_crop(hr_y: np.ndarray, window: int = 96) -> tuple[int, int, int, int]:
    energy = sobel_magnitude(hr_y)
    integral = np.pad(energy.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    sums = (
        integral[window:, window:]
        - integral[:-window, window:]
        - integral[window:, :-window]
        + integral[:-window, :-window]
    )
    y, x = np.unravel_index(int(np.argmax(sums)), sums.shape)
    return int(x), int(y), window, window


def choose_samples(frame: pd.DataFrame) -> pd.DataFrame:
    requests = [
        ("Q1", "G2", 2, "low_frequency_typical"),
        ("Q3", "G3", 2, "high_frequency_high_gain"),
        ("Q3", "G2", 1, "high_frequency_typical_gain"),
        ("Q3", "G1", 1, "high_frequency_low_gain"),
    ]
    chosen: list[pd.DataFrame] = []
    used: set[str] = set()
    gain_centers = {"G1": 112.5, "G2": 450.5, "G3": 788.0}
    for q_group, g_group, count, role in requests:
        candidate = frame[
            (frame.frequency_group == q_group) & (frame.gain_group == g_group)
        ].copy()
        fallback = False
        if candidate.empty:
            candidate = frame[frame.frequency_group == q_group].copy()
            candidate["selection_distance"] = np.abs(
                candidate["gain_rank"] - gain_centers[g_group]
            )
            fallback = True
        else:
            median = candidate.delta_psnr.median()
            candidate["selection_distance"] = np.abs(candidate.delta_psnr - median)
        candidate = candidate[~candidate.filename.isin(used)].sort_values(
            ["selection_distance", "filename"]
        )
        selected = candidate.head(count).copy()
        if len(selected) != count:
            raise ValueError(f"Could not choose {count} unique samples for {q_group} x {g_group}")
        selected["selection_role"] = role
        selected["requested_intersection"] = f"{q_group}x{g_group}"
        selected["selection_fallback"] = fallback
        chosen.append(selected)
        used.update(selected.filename)
    return pd.concat(chosen, ignore_index=True)


def save_qualitative_sample(
    row: pd.Series,
    hr_path: Path,
    lq_path: Path,
    mambair_path: Path,
    ours_path: Path,
    imresize,
    output: Path,
) -> dict[str, object]:
    name = Path(row.filename).stem
    hr_rgb = read_rgb(hr_path)
    lq_rgb = read_rgb(lq_path)
    m_rgb = read_rgb(mambair_path)
    o_rgb = read_rgb(ours_path)
    bicubic = imresize(lq_rgb.astype(np.float32), 4, antialiasing=True)
    bicubic = np.clip(np.asarray(bicubic, dtype=np.float64), 0, 1)
    if bicubic.shape != hr_rgb.shape:
        raise ValueError(f"Bicubic size mismatch for {row.filename}: {bicubic.shape}")

    hr_y = basicsr_y(hr_rgb)
    x, y, width, height = highest_energy_crop(hr_y, 96)
    box = (x, y, x + width, y + height)

    overview = Image.fromarray(np.round(hr_rgb * 255).astype(np.uint8))
    draw = ImageDraw.Draw(overview)
    draw.rectangle((x, y, x + width - 1, y + height - 1), outline=(220, 45, 45), width=3)
    overview.save(output / f"{name}_hr_crop_location.png")

    images = [bicubic, m_rgb, o_rgb, hr_rgb]
    labels = ["Bicubic", "MambaIR", "Ours6", "HR"]
    crops = [image[y : y + height, x : x + width] for image in images]
    fig, axes = plt.subplots(1, 4, figsize=(8.0, 2.2))
    for ax, crop, label in zip(axes, crops, labels):
        ax.imshow(crop)
        ax.set_title(label)
        ax.axis("off")
    fig.suptitle(f"{row.filename} | {row.frequency_group} x {row.gain_group}", y=1.02)
    save_figure(fig, output, f"{name}_crop_comparison")

    m_y = basicsr_y(m_rgb)[y : y + height, x : x + width]
    o_y = basicsr_y(o_rgb)[y : y + height, x : x + width]
    h_y = hr_y[y : y + height, x : x + width]
    absolute_errors = [np.abs(m_y - h_y), np.abs(o_y - h_y)]
    gradient_errors = [
        np.abs(sobel_magnitude(m_y) - sobel_magnitude(h_y)),
        np.abs(sobel_magnitude(o_y) - sobel_magnitude(h_y)),
    ]
    scales: dict[str, float] = {}
    for errors, stem, title in (
        (absolute_errors, "y_absolute_error", "Absolute Y error"),
        (gradient_errors, "gradient_error", "Gradient magnitude error"),
    ):
        vmax = float(np.percentile(np.concatenate([item.ravel() for item in errors]), 99.5))
        vmax = max(vmax, np.finfo(float).eps)
        scales[stem] = vmax
        fig, axes = plt.subplots(1, 2, figsize=(4.7, 2.25))
        plotted = None
        for ax, error, label in zip(axes, errors, ["MambaIR", "Ours6"]):
            plotted = ax.imshow(error, cmap="magma", vmin=0, vmax=vmax)
            ax.set_title(label)
            ax.axis("off")
        fig.suptitle(title, y=1.02)
        fig.colorbar(plotted, ax=axes, fraction=0.045, pad=0.03)
        save_figure(fig, output, f"{name}_{stem}")
    return {
        "filename": row.filename,
        "frequency_group": row.frequency_group,
        "gain_group": row.gain_group,
        "gain_status": row.gain_status,
        "selection_role": row.selection_role,
        "requested_intersection": row.requested_intersection,
        "selection_fallback": bool(row.selection_fallback),
        "delta_psnr": row.delta_psnr,
        "crop_x": x,
        "crop_y": y,
        "crop_width": width,
        "crop_height": height,
        "y_error_vmax": scales["y_absolute_error"],
        "gradient_error_vmax": scales["gradient_error"],
    }


def create_selected_montage(
    selected: pd.DataFrame,
    paths: dict[str, dict[str, Path]],
    imresize,
    output: Path,
) -> None:
    fig, axes = plt.subplots(len(selected), 4, figsize=(8.8, 2.0 * len(selected)))
    for row_index, row in selected.iterrows():
        hr = read_rgb(paths["HR"][row.filename])
        lq = read_rgb(paths["LQ"][row.filename])
        m = read_rgb(paths["MambaIR"][row.filename])
        o = read_rgb(paths["Ours6"][row.filename])
        bicubic = np.clip(np.asarray(imresize(lq.astype(np.float32), 4), dtype=float), 0, 1)
        x, y, width, height = highest_energy_crop(basicsr_y(hr), 96)
        for column, (image, label) in enumerate(
            zip([bicubic, m, o, hr], ["Bicubic", "MambaIR", "Ours6", "HR"])
        ):
            ax = axes[row_index, column]
            ax.imshow(image[y : y + height, x : x + width])
            if row_index == 0:
                ax.set_title(label)
            ax.axis("off")
            if column == 0:
                ax.text(
                    -0.08,
                    0.5,
                    f"{Path(row.filename).stem}\n{row.frequency_group}x{row.gain_group}",
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=8,
                )
    fig.suptitle("Objectively selected 96 x 96 high-frequency crops", y=1.005)
    fig.subplots_adjust(left=0.17, hspace=0.2, wspace=0.12)
    save_figure(fig, output, "selected_crop_comparison")


def copy_classified_images(
    frame: pd.DataFrame,
    paths: dict[str, dict[str, Path]],
    frequency_root: Path,
    gain_root: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    frequency_rows: list[dict[str, object]] = []
    gain_rows: list[dict[str, object]] = []
    for model in ("MambaIR", "Ours6"):
        for group in GROUPS_Q:
            (frequency_root / model / group).mkdir(parents=True, exist_ok=True)
    for source in ("MambaIR", "Ours6", "HR", "LQ"):
        for group in GROUPS_G:
            (gain_root / source / group).mkdir(parents=True, exist_ok=True)

    for row in frame.itertuples(index=False):
        for model in ("MambaIR", "Ours6"):
            source = paths[model][row.filename]
            destination = frequency_root / model / row.frequency_group / row.filename
            shutil.copy2(source, destination)
            frequency_rows.append(
                {
                    "filename": row.filename,
                    "model": model,
                    "frequency_group": row.frequency_group,
                    "source_path": str(source),
                    "destination_path": str(destination),
                }
            )
        for source_label in ("MambaIR", "Ours6", "HR", "LQ"):
            source = paths[source_label][row.filename]
            destination = gain_root / source_label / row.gain_group / row.filename
            shutil.copy2(source, destination)
            gain_rows.append(
                {
                    "filename": row.filename,
                    "source_type": source_label,
                    "gain_group": row.gain_group,
                    "gain_rank": row.gain_rank,
                    "delta_psnr": row.delta_psnr,
                    "gain_status": row.gain_status,
                    "source_path": str(source),
                    "destination_path": str(destination),
                }
            )
    return pd.DataFrame(frequency_rows), pd.DataFrame(gain_rows)


def verify_copies(frequency_root: Path, gain_root: Path) -> None:
    for model in ("MambaIR", "Ours6"):
        counts = {group: len(list((frequency_root / model / group).glob("*.png"))) for group in GROUPS_Q}
        if counts != EXPECTED_Q_COUNTS:
            raise ValueError(f"Frequency copy mismatch for {model}: {counts}")
    for source in ("MambaIR", "Ours6", "HR", "LQ"):
        counts = {group: len(list((gain_root / source / group).glob("*.png"))) for group in GROUPS_G}
        if counts != EXPECTED_G_COUNTS:
            raise ValueError(f"Gain copy mismatch for {source}: {counts}")


def build_report(
    frame: pd.DataFrame,
    q_summary: pd.DataFrame,
    counts: pd.DataFrame,
    statistics_rows: list[dict[str, object]],
    class_summary: pd.DataFrame,
) -> str:
    q = q_summary.set_index("group")
    spearman = next(item for item in statistics_rows if item["test"] == "spearman_all")
    controlled = next(item for item in statistics_rows if item["test"] == "spearman_class_controlled")
    chi = next(item for item in statistics_rows if item["test"] == "chi_square_q_by_g")
    q3_g3 = counts.loc["Q3", "G3"] / counts.loc["Q3"].sum()
    q1_g3 = counts.loc["Q1", "G3"] / counts.loc["Q1"].sum()
    conditions = {
        "Q组ΔPSNR严格递增": q.loc["Q3", "delta_psnr_mean"]
        > q.loc["Q2", "delta_psnr_mean"]
        > q.loc["Q1", "delta_psnr_mean"],
        "Q3中的G3占比高于Q1": q3_g3 > q1_g3,
        "Sobel与ΔPSNR显著正相关": spearman["statistic"] > 0 and spearman["p_value"] < 0.05,
        "Q3的Grad-MAE改善大于Q1": q.loc["Q3", "grad_reduction_mean"]
        > q.loc["Q1", "grad_reduction_mean"],
        "Q3的HF-MAE改善大于Q1": q.loc["Q3", "hf_reduction_mean"]
        > q.loc["Q1", "hf_reduction_mean"],
        "控制场景类别后仍显著正相关": controlled["statistic"] > 0
        and controlled["p_value"] < 0.05,
    }
    passed = sum(conditions.values())
    if passed >= 4 and conditions["控制场景类别后仍显著正相关"]:
        conclusion = "当前多数证据支持：Ours6/DFM在高频复杂图像上具有更明显的平均收益。"
        paper_wording = "DFM-Mamba在高频复杂遥感场景中表现出更明显的重建收益，并在边缘与小波高频误差上呈现一致改善。"
    elif passed >= 2:
        conclusion = "当前证据仅支持高频复杂度与Ours6高收益案例存在一定关联，尚不足以声称稳定且显著的高频优势。"
        paper_wording = "高频复杂度与DFM-Mamba的相对收益呈现一定关联，但该趋势尚未在全部高频指标上保持一致。"
    else:
        conclusion = "当前数据不支持Ours6在高频复杂图像上收益更明显的核心结论。"
        paper_wording = "在当前实验协议下，尚未观察到相对收益随高频复杂度稳定增强的证据。"

    positive_classes = int(np.sum(class_summary.delta_psnr_mean > 0))
    top_classes = class_summary.nlargest(5, "delta_psnr_mean")
    bottom_classes = class_summary.nsmallest(5, "delta_psnr_mean")
    status_counts = frame.gain_status.value_counts()
    lines = [
        "# Ours6 与 MambaIR 的 AID 频率-收益双维度分析",
        "",
        "## 结论",
        "",
        conclusion,
        "",
        f"建议论文表述：**{paper_wording}**",
        "",
        "## 核心结果",
        "",
        "| 分组 | MambaIR PSNR | Ours6 PSNR | ΔPSNR | 正收益比例 | Grad-MAE改善 | HF-MAE改善 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for group in GROUPS_Q:
        row = q.loc[group]
        lines.append(
            f"| {group} | {row.mambair_psnr_mean:.4f} | {row.ours6_psnr_mean:.4f} | "
            f"{row.delta_psnr_mean:+.4f} | {row.positive_psnr_ratio:.1%} | "
            f"{row.grad_reduction_mean:+.6f} | {row.hf_reduction_mean:+.6f} |"
        )
    overall = q_summary[q_summary.group == "Overall"].iloc[0]
    lines.append(
        f"| Overall | {overall.mambair_psnr_mean:.4f} | {overall.ours6_psnr_mean:.4f} | "
        f"{overall.delta_psnr_mean:+.4f} | {overall.positive_psnr_ratio:.1%} | "
        f"{overall.grad_reduction_mean:+.6f} | {overall.hf_reduction_mean:+.6f} |"
    )
    lines += [
        "",
        f"- 全体 Sobel-ΔPSNR Spearman：ρ={spearman['statistic']:.4f}，p={spearman['p_value']:.4g}。",
        f"- 类别内中心化并置换检验：ρ={controlled['statistic']:.4f}，p={controlled['p_value']:.4g}。",
        f"- Q×G列联检验：χ²={chi['statistic']:.3f}，p={chi['p_value']:.4g}，Cramér's V={chi['effect_size']:.4f}。",
        f"- Q3中的G3占比为{q3_g3:.1%}，Q1中为{q1_g3:.1%}。",
        f"- 30个AID类别中，{positive_classes}个类别的平均ΔPSNR为正。",
        f"- 实际差异状态：improvement={status_counts.get('improvement', 0)}，comparable={status_counts.get('comparable', 0)}，regression={status_counts.get('regression', 0)}。",
        "",
        "## 预设判断条件",
        "",
    ]
    for name, value in conditions.items():
        lines.append(f"- {'通过' if value else '未通过'}：{name}")
    lines += [
        "",
        "## 场景类别",
        "",
        "平均收益最高的5类：",
        "",
    ]
    for row in top_classes.itertuples(index=False):
        lines.append(f"- {row.class_name}: ΔPSNR={row.delta_psnr_mean:+.4f} dB")
    lines += ["", "平均收益最低的5类：", ""]
    for row in bottom_classes.itertuples(index=False):
        lines.append(f"- {row.class_name}: ΔPSNR={row.delta_psnr_mean:+.4f} dB")
    lines += [
        "",
        "## 解释边界",
        "",
        "- Q组由HR Sobel复杂度独立确定，用于检验高频假设。",
        "- G组由模型结果排序得到，只用于成功/失败诊断，不能作为高频优势的直接证据。",
        "- ±0.02 dB是预先声明的实际差异阈值，不代表逐图统计显著性。",
        "- Grad-MAE与HF-MAE是补充性高频保真指标，应与PSNR、SSIM和可视化共同解释。",
        "",
    ]
    return "\n".join(lines)


def safe_prepare_targets(output_root: Path, overwrite: bool) -> list[Path]:
    targets = [
        output_root / "SR_by_frequency",
        output_root / "SR_by_gain",
        output_root / "analysis_ours6_vs_mambair",
    ]
    existing = [path for path in targets if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(f"Target paths already exist: {existing}")
    if overwrite:
        root_resolved = output_root.resolve()
        for path in existing:
            resolved = path.resolve()
            if resolved.parent != root_resolved:
                raise ValueError(f"Refusing to delete unsafe path: {resolved}")
            shutil.rmtree(resolved)
    return targets


def publish_stage(stage: Path, output_root: Path, targets: list[Path]) -> None:
    moved: list[Path] = []
    try:
        for target in targets:
            source = stage / target.name
            if not source.exists():
                raise FileNotFoundError(f"Staged output missing: {source}")
            shutil.move(str(source), str(target))
            moved.append(target)
    except Exception:
        for path in moved:
            if path.exists() and path.parent.resolve() == output_root.resolve():
                shutil.rmtree(path)
        raise


def main() -> int:
    args = parse_args()
    run_self_tests()
    if args.self_test_only:
        print("Self-tests passed.")
        return 0
    if args.crop_border < 0 or args.bootstrap <= 0:
        raise ValueError("crop-border must be nonnegative and bootstrap must be positive")

    args.output_root.mkdir(parents=True, exist_ok=True)
    targets = safe_prepare_targets(args.output_root, args.overwrite)
    stage = args.output_root / f".aid_frequency_gain_staging_{os.getpid()}"
    if stage.exists():
        shutil.rmtree(stage)
    analysis = stage / "analysis_ours6_vs_mambair"
    data_dir = analysis / "data"
    figures_dir = analysis / "figures"
    qualitative_dir = analysis / "qualitative"
    report_dir = analysis / "report"
    for path in (data_dir, figures_dir, qualitative_dir, report_dir):
        path.mkdir(parents=True, exist_ok=True)

    try:
        hr = list_pngs(args.hr)
        lq = list_pngs(args.lq)
        mambair = list_pngs(args.mambair, model_output=True)
        ours = list_pngs(args.ours, model_output=True)
        validate_image_sets(hr, lq, mambair, ours)
        mapping = read_frequency_mapping(args.mapping)
        if set(mapping.filename) != set(hr):
            raise ValueError("mapping.csv filenames do not match HR")
        paths = {"HR": hr, "LQ": lq, "MambaIR": mambair, "Ours6": ours}

        rows: list[dict[str, object]] = []
        manifest_rows: list[dict[str, object]] = []
        mapping_index = mapping.set_index("filename")
        for index, filename in enumerate(sorted(hr), 1):
            record = mapping_index.loc[filename]
            arrays = {label: read_rgb(files[filename]) for label, files in paths.items()}
            if arrays["HR"].shape != (512, 512, 3):
                raise ValueError(f"Unexpected HR size for {filename}: {arrays['HR'].shape}")
            if arrays["LQ"].shape != (128, 128, 3):
                raise ValueError(f"Unexpected LQ size for {filename}: {arrays['LQ'].shape}")
            for label in ("MambaIR", "Ours6"):
                if arrays[label].shape != arrays["HR"].shape:
                    raise ValueError(f"Unexpected {label} size for {filename}: {arrays[label].shape}")
            hr_y = crop_image(basicsr_y(arrays["HR"]), args.crop_border)
            m_y = crop_image(basicsr_y(arrays["MambaIR"]), args.crop_border)
            o_y = crop_image(basicsr_y(arrays["Ours6"]), args.crop_border)
            m_metrics = model_metrics(m_y, hr_y)
            o_metrics = model_metrics(o_y, hr_y)
            row: dict[str, object] = {
                "filename": filename,
                "class_name": record.class_name,
                "sobel_score": float(record.sobel_score),
                "high_gradient_ratio": float(record.high_gradient_ratio),
                "frequency_rank": int(record.global_rank),
                "frequency_group": record.frequency_group,
                "hr_path": str(hr[filename]),
                "lq_path": str(lq[filename]),
                "mambair_path": str(mambair[filename]),
                "ours6_path": str(ours[filename]),
            }
            for prefix, metrics in (("mambair", m_metrics), ("ours6", o_metrics)):
                for key, value in metrics.items():
                    row[f"{prefix}_{key}"] = value
            row.update(
                {
                    "delta_psnr": o_metrics["psnr"] - m_metrics["psnr"],
                    "delta_ssim": o_metrics["ssim"] - m_metrics["ssim"],
                    "grad_reduction": m_metrics["grad_mae"] - o_metrics["grad_mae"],
                    "lh_reduction": m_metrics["lh_mae"] - o_metrics["lh_mae"],
                    "hl_reduction": m_metrics["hl_mae"] - o_metrics["hl_mae"],
                    "hh_reduction": m_metrics["hh_mae"] - o_metrics["hh_mae"],
                    "hf_reduction": m_metrics["hf_mae"] - o_metrics["hf_mae"],
                }
            )
            rows.append(row)
            for label, files in paths.items():
                source = files[filename]
                stat = source.stat()
                manifest_rows.append(
                    {
                        "source_type": label,
                        "filename": filename,
                        "path": str(source),
                        "size_bytes": stat.st_size,
                        "mtime_ns": stat.st_mtime_ns,
                        "sha256": file_sha256(source),
                    }
                )
            if index % 100 == 0:
                print(f"Computed metrics for {index}/900 images", flush=True)

        frame = pd.DataFrame(rows)
        ranking = frame.sort_values(["delta_psnr", "filename"]).index.to_list()
        frame["gain_rank"] = 0
        frame["gain_group"] = ""
        for rank, row_index in enumerate(ranking, 1):
            frame.loc[row_index, "gain_rank"] = rank
            frame.loc[row_index, "gain_group"] = (
                "G1" if rank <= 225 else "G2" if rank <= 675 else "G3"
            )
        frame["gain_rank"] = frame["gain_rank"].astype(int)
        frame["gain_status"] = np.select(
            [frame.delta_psnr < -0.02, frame.delta_psnr > 0.02],
            ["regression", "improvement"],
            default="comparable",
        )
        g_counts = frame.gain_group.value_counts().to_dict()
        if g_counts != EXPECTED_G_COUNTS:
            raise ValueError(f"Unexpected G counts: {g_counts}")
        frame = frame.sort_values("filename").reset_index(drop=True)
        write_csv(data_dir / "per_image_metrics.csv", frame)
        write_csv(data_dir / "input_file_manifest.csv", manifest_rows)

        protocol = {
            "color_space": "BasicSR/BT.601 limited-range Y",
            "input_range": "RGB and Y normalized to [0,1]",
            "crop_border": args.crop_border,
            "psnr_peak": 1.0,
            "ssim_window": "11x11 Gaussian, sigma=1.5, valid region",
            "sobel": "normalized 3x3 kernels divided by 8, reflect padding",
            "haar": "orthonormal 2x2; a,b,c,d divided by 2 before LL/LH/HL/HH combinations",
            "gain_sort": "ascending (delta_psnr, filename), 225/450/225",
            "gain_status_threshold_db": 0.02,
            "bootstrap_iterations": args.bootstrap,
            "random_seed": args.seed,
            "mapping_sha256": file_sha256(args.mapping),
            "source_directories": {key: str(value) for key, value in {
                "HR": args.hr, "LQ": args.lq, "MambaIR": args.mambair, "Ours6": args.ours
            }.items()},
        }
        (data_dir / "metric_protocol.json").write_text(
            json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        frequency_mapping = frame[
            ["filename", "class_name", "sobel_score", "high_gradient_ratio", "frequency_rank", "frequency_group"]
        ].copy()
        gain_mapping = frame[
            ["filename", "class_name", "delta_psnr", "gain_rank", "gain_group", "gain_status", "frequency_group"]
        ].sort_values("gain_rank")
        write_csv(data_dir / "frequency_mapping.csv", frequency_mapping)
        write_csv(data_dir / "gain_mapping.csv", gain_mapping)

        counts = pd.crosstab(frame.frequency_group, frame.gain_group).reindex(
            index=GROUPS_Q, columns=GROUPS_G, fill_value=0
        )
        proportions = counts.div(counts.sum(axis=1), axis=0)
        crosstab_export = counts.copy()
        for group in GROUPS_G:
            crosstab_export[f"{group}_row_ratio"] = proportions[group]
        crosstab_export["G3_ratio"] = proportions["G3"]
        crosstab_export.index.name = "frequency_group"
        write_csv(data_dir / "frequency_gain_crosstab.csv", crosstab_export.reset_index())

        summary_rows: list[dict[str, object]] = []
        seed_offset = 0
        for group in GROUPS_Q:
            summary_rows.append(
                summarize_subset(
                    frame[frame.frequency_group == group], "frequency", group,
                    args.bootstrap, args.seed + seed_offset
                )
            )
            seed_offset += 17
        summary_rows.append(
            summarize_subset(frame, "frequency", "Overall", args.bootstrap, args.seed + 101)
        )
        for group in GROUPS_G:
            summary_rows.append(
                summarize_subset(
                    frame[frame.gain_group == group], "gain", group,
                    args.bootstrap, args.seed + 200 + seed_offset
                )
            )
            seed_offset += 17
        group_summary = pd.DataFrame(summary_rows)
        write_csv(data_dir / "group_summary.csv", group_summary)

        rho, rho_p = stats.spearmanr(frame.sobel_score, frame.delta_psnr)
        controlled_rho, controlled_p = within_class_permutation(
            frame, args.bootstrap, args.seed + 404
        )
        chi2, chi_p, chi_dof, expected = stats.chi2_contingency(counts.to_numpy())
        cramers_v = math.sqrt(chi2 / (len(frame) * min(counts.shape[0] - 1, counts.shape[1] - 1)))
        statistics_rows = [
            {"test": "spearman_all", "statistic": float(rho), "p_value": float(rho_p), "degrees_of_freedom": "", "effect_size": float(rho)},
            {"test": "spearman_class_controlled", "statistic": controlled_rho, "p_value": controlled_p, "degrees_of_freedom": "", "effect_size": controlled_rho},
            {"test": "chi_square_q_by_g", "statistic": float(chi2), "p_value": float(chi_p), "degrees_of_freedom": int(chi_dof), "effect_size": cramers_v},
        ]
        write_csv(data_dir / "statistics.csv", statistics_rows)

        class_rows = []
        for class_name, subset in frame.groupby("class_name"):
            class_rho, class_p = stats.spearmanr(subset.sobel_score, subset.delta_psnr)
            class_rows.append(
                {
                    "class_name": class_name,
                    "count": len(subset),
                    "sobel_mean": subset.sobel_score.mean(),
                    "delta_psnr_mean": subset.delta_psnr.mean(),
                    "delta_psnr_median": subset.delta_psnr.median(),
                    "positive_psnr_ratio": np.mean(subset.delta_psnr > 0),
                    "grad_reduction_mean": subset.grad_reduction.mean(),
                    "hf_reduction_mean": subset.hf_reduction.mean(),
                    "spearman_rho": float(class_rho),
                    "spearman_p": float(class_p),
                }
            )
        class_summary = pd.DataFrame(class_rows).sort_values("class_name")
        write_csv(data_dir / "class_summary.csv", class_summary)

        q_summary = group_summary[
            (group_summary.group_type == "frequency")
        ].copy()
        create_statistical_figures(
            frame, q_summary, counts, proportions, statistics_rows, figures_dir, args.seed
        )

        selected = choose_samples(frame)
        imresize = load_matlab_imresize(args.matlab_functions)
        selection_rows = []
        for row in selected.itertuples(index=False):
            selection_rows.append(
                save_qualitative_sample(
                    pd.Series(row._asdict()), hr[row.filename], lq[row.filename],
                    mambair[row.filename], ours[row.filename], imresize, qualitative_dir
                )
            )
        write_csv(data_dir / "selected_samples.csv", selection_rows)
        create_selected_montage(selected, paths, imresize, qualitative_dir)

        frequency_copy_map, gain_copy_map = copy_classified_images(
            frame, paths, stage / "SR_by_frequency", stage / "SR_by_gain"
        )
        write_csv(data_dir / "frequency_copy_manifest.csv", frequency_copy_map)
        write_csv(data_dir / "gain_copy_manifest.csv", gain_copy_map)
        verify_copies(stage / "SR_by_frequency", stage / "SR_by_gain")

        q_weighted = sum(
            q_summary.loc[q_summary.group == group, "delta_psnr_mean"].iloc[0]
            * EXPECTED_Q_COUNTS[group]
            for group in GROUPS_Q
        ) / 900
        overall_delta = frame.delta_psnr.mean()
        if abs(q_weighted - overall_delta) > 1e-12:
            raise ValueError("Weighted Q summary does not equal overall mean")

        report = build_report(frame, q_summary, counts, statistics_rows, class_summary)
        (report_dir / "analysis_report.md").write_text(report, encoding="utf-8")
        verification = {
            "self_tests": "passed",
            "paired_images": 900,
            "frequency_counts": Counter(frame.frequency_group),
            "gain_counts": Counter(frame.gain_group),
            "weighted_q_delta_psnr": q_weighted,
            "overall_delta_psnr": overall_delta,
            "selected_samples": len(selection_rows),
            "copy_verification": "passed",
        }
        (report_dir / "verification.json").write_text(
            json.dumps(verification, ensure_ascii=False, indent=2, default=dict),
            encoding="utf-8",
        )

        publish_stage(stage, args.output_root, targets)
        print("Analysis completed successfully.")
        print(args.output_root / "analysis_ours6_vs_mambair")
        return 0
    except Exception:
        if stage.exists():
            shutil.rmtree(stage)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
