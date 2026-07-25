from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats


WORKSPACE = Path(__file__).resolve().parent
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from analyze_aid_frequency_gain_groups import (  # noqa: E402
    basicsr_y,
    bootstrap_ci,
    highest_energy_crop,
    matlab_bicubic_imresize,
    read_rgb,
    within_class_permutation,
)


DEFAULT_SOURCE_ROOT = Path(
    r"D:\data\AID_dataset\val_quartiles_sobel\analysis_ours6_vs_mambair"
)
DEFAULT_METRICS = DEFAULT_SOURCE_ROOT / "data" / "per_image_metrics.csv"
DEFAULT_PROTOCOL = DEFAULT_SOURCE_ROOT / "data" / "metric_protocol.json"
DEFAULT_OUTPUT = Path(
    r"D:\data\AID_dataset\val_quartiles_sobel\analysis_ours6_vs_mambair_q_only"
)
Q_GROUPS = ("Q1", "Q2", "Q3")
EXPECTED_COUNTS = {"Q1": 225, "Q2": 450, "Q3": 225}
FORBIDDEN_OUTPUT_TOKENS = ("gain_group", "G1", "G2", "G3", "QxG", "Q×G")

REQUIRED_COLUMNS = {
    "filename",
    "class_name",
    "sobel_score",
    "high_gradient_ratio",
    "frequency_rank",
    "frequency_group",
    "hr_path",
    "lq_path",
    "mambair_path",
    "ours6_path",
    "mambair_psnr",
    "mambair_ssim",
    "mambair_grad_mae",
    "mambair_lh_mae",
    "mambair_hl_mae",
    "mambair_hh_mae",
    "mambair_hf_mae",
    "ours6_psnr",
    "ours6_ssim",
    "ours6_grad_mae",
    "ours6_lh_mae",
    "ours6_hl_mae",
    "ours6_hh_mae",
    "ours6_hf_mae",
    "delta_psnr",
    "delta_ssim",
    "grad_reduction",
    "lh_reduction",
    "hl_reduction",
    "hh_reduction",
    "hf_reduction",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Re-aggregate and visualize model-independent AID Q frequency groups."
    )
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20_260_714)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def configure_plotting() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.2,
            "axes.titlesize": 9.2,
            "axes.labelsize": 8.2,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "axes.grid": True,
            "grid.alpha": 0.20,
            "grid.linewidth": 0.5,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.unicode_minus": False,
        }
    )


def save_figure(fig: plt.Figure, directory: Path, stem: str) -> None:
    fig.savefig(directory / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(directory / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def load_and_validate_metrics(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing metrics CSV: {path}")
    frame = pd.read_csv(path, encoding="utf-8-sig")
    missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(f"Metrics CSV is missing columns: {missing}")
    if len(frame) != 900:
        raise ValueError(f"Expected 900 image rows, found {len(frame)}")
    if frame["filename"].duplicated().any():
        duplicates = frame.loc[frame["filename"].duplicated(), "filename"].tolist()
        raise ValueError(f"Duplicate filenames: {duplicates[:5]}")
    actual = frame["frequency_group"].value_counts().to_dict()
    if actual != EXPECTED_COUNTS:
        raise ValueError(f"Unexpected Q counts: {actual}")
    if not frame["frequency_rank"].astype(int).sort_values().tolist() == list(
        range(1, 901)
    ):
        raise ValueError("frequency_rank must contain each rank from 1 to 900")
    for column in ("hr_path", "lq_path", "mambair_path", "ours6_path"):
        missing_paths = [value for value in frame[column] if not Path(value).is_file()]
        if missing_paths:
            raise FileNotFoundError(f"Missing files in {column}: {missing_paths[:3]}")
    # Preserve the original row order so fixed-seed bootstrap and permutation
    # results remain bit-for-bit consistent with the source analysis.
    return frame.reset_index(drop=True)


def summarize_group(
    frame: pd.DataFrame, group: str, iterations: int, seed: int
) -> dict[str, object]:
    result: dict[str, object] = {
        "group": group,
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
        "positive_psnr_ratio": float((frame["delta_psnr"] > 0).mean()),
        "sobel_mean": frame["sobel_score"].mean(),
    }
    ci_columns = (
        ("delta_psnr", "delta_psnr_ci"),
        ("delta_ssim", "delta_ssim_ci"),
        ("grad_reduction", "grad_reduction_ci"),
        ("hf_reduction", "hf_reduction_ci"),
    )
    for offset, (column, prefix) in enumerate(ci_columns):
        low, high = bootstrap_ci(
            frame[column].to_numpy(float), iterations, seed + offset * 1009
        )
        result[f"{prefix}_low"] = low
        result[f"{prefix}_high"] = high
    return result


def build_summary(
    frame: pd.DataFrame, iterations: int, seed: int
) -> pd.DataFrame:
    rows = []
    for offset, group in enumerate(Q_GROUPS):
        rows.append(
            summarize_group(
                frame.loc[frame.frequency_group == group],
                group,
                iterations,
                seed + offset * 17,
            )
        )
    rows.append(summarize_group(frame, "Overall", iterations, seed + 101))
    return pd.DataFrame(rows)


def build_statistics(
    frame: pd.DataFrame, iterations: int, seed: int
) -> pd.DataFrame:
    spearman = stats.spearmanr(frame["sobel_score"], frame["delta_psnr"])
    controlled_rho, controlled_p = within_class_permutation(
        frame, iterations, seed + 404
    )
    return pd.DataFrame(
        [
            {
                "test": "spearman_all",
                "statistic": float(spearman.statistic),
                "p_value": float(spearman.pvalue),
                "method": "two-sided Spearman rank correlation",
                "iterations": 0,
            },
            {
                "test": "spearman_class_controlled",
                "statistic": controlled_rho,
                "p_value": controlled_p,
                "method": "within-class centering and permutation",
                "iterations": iterations,
            },
        ]
    )


def build_statistical_figure(
    frame: pd.DataFrame,
    summary: pd.DataFrame,
    statistics: pd.DataFrame,
    output: Path,
    seed: int,
) -> None:
    configure_plotting()
    colors = ["#3C8D7A", "#7A7F87", "#D27A35"]
    q_summary = summary.set_index("group").loc[list(Q_GROUPS)]
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.0))

    ax = axes[0, 0]
    values = [
        frame.loc[frame.frequency_group == group, "delta_psnr"].to_numpy(float)
        for group in Q_GROUPS
    ]
    box = ax.boxplot(
        values,
        tick_labels=Q_GROUPS,
        patch_artist=True,
        showmeans=True,
        showfliers=False,
        widths=0.48,
        meanprops={"marker": "^", "markerfacecolor": "#198F45", "markeredgecolor": "none", "markersize": 6},
    )
    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.48)
    rng = np.random.default_rng(seed)
    for index, (group_values, color) in enumerate(zip(values, colors), 1):
        jitter = rng.normal(index, 0.04, len(group_values))
        ax.scatter(jitter, group_values, s=5, alpha=0.20, color=color, linewidths=0)
    ax.axhline(0, color="#333333", linewidth=0.8, linestyle="--")
    ax.set_xlabel("HR frequency group")
    ax.set_ylabel("Paired PSNR gain (dB)")
    ax.set_title("(a) Per-image gain distributions", loc="left")

    ax = axes[0, 1]
    means = q_summary["delta_psnr_mean"].to_numpy(float)
    lows = q_summary["delta_psnr_ci_low"].to_numpy(float)
    highs = q_summary["delta_psnr_ci_high"].to_numpy(float)
    errors = np.vstack([means - lows, highs - means])
    x = np.arange(3)
    ax.errorbar(
        x,
        means,
        yerr=errors,
        fmt="o",
        markersize=6,
        capsize=4,
        color="#1F5B61",
        ecolor="#1F5B61",
        linewidth=1.3,
    )
    ax.axhline(0, color="#333333", linewidth=0.8, linestyle="--")
    ax.set_xticks(x, Q_GROUPS)
    ax.set_xlabel("HR frequency group")
    ax.set_ylabel("Mean paired gain (dB)")
    ax.set_title("(b) Mean gain with 95% bootstrap CI", loc="left")
    for index, (mean, high) in enumerate(zip(means, highs)):
        ax.text(index, high + 0.0013, f"{mean:+.4f}", ha="center", va="bottom", fontsize=7)

    ax = axes[1, 0]
    metric_specs = (
        ("grad_reduction", "Grad-MAE", "#2A6F97"),
        ("hf_reduction", "HF-MAE", "#B85C38"),
    )
    width = 0.34
    for metric_index, (prefix, label, color) in enumerate(metric_specs):
        metric_means = q_summary[f"{prefix}_mean"].to_numpy(float) * 1e5
        metric_lows = q_summary[f"{prefix}_ci_low"].to_numpy(float) * 1e5
        metric_highs = q_summary[f"{prefix}_ci_high"].to_numpy(float) * 1e5
        positions = x + (metric_index - 0.5) * width
        ax.bar(positions, metric_means, width=width, color=color, alpha=0.82, label=label)
        ax.errorbar(
            positions,
            metric_means,
            yerr=np.vstack([metric_means - metric_lows, metric_highs - metric_means]),
            fmt="none",
            ecolor="#303030",
            elinewidth=0.8,
            capsize=2.5,
        )
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_xticks(x, Q_GROUPS)
    ax.set_xlabel("HR frequency group")
    ax.set_ylabel("Error reduction (x1e-5)")
    ax.set_title("(c) Detail-error reductions", loc="left")
    ax.legend(frameon=False, fontsize=7, loc="upper left")

    ax = axes[1, 1]
    for group, color in zip(Q_GROUPS, colors):
        subset = frame.loc[frame.frequency_group == group]
        ax.scatter(
            subset.sobel_score,
            subset.delta_psnr,
            s=7,
            alpha=0.38,
            color=color,
            linewidths=0,
            label=group,
        )
    coefficients = np.polyfit(frame.sobel_score, frame.delta_psnr, 1)
    x_line = np.linspace(frame.sobel_score.min(), frame.sobel_score.max(), 200)
    ax.plot(x_line, np.polyval(coefficients, x_line), color="#222222", linewidth=1.2)
    ax.axhline(0, color="#555555", linewidth=0.7, linestyle="--")
    spearman = statistics.loc[statistics.test == "spearman_all"].iloc[0]
    ax.text(
        0.03,
        0.96,
        f"Spearman rho={spearman.statistic:.3f}, p={spearman.p_value:.3f}",
        transform=ax.transAxes,
        va="top",
        fontsize=7,
    )
    ax.set_xlabel("HR Sobel complexity")
    ax.set_ylabel("Paired PSNR gain (dB)")
    ax.set_title("(d) Continuous complexity-gain relation", loc="left")
    ax.legend(frameon=False, ncol=3, fontsize=6.5, loc="lower right")

    fig.subplots_adjust(
        left=0.09, right=0.985, top=0.975, bottom=0.08, hspace=0.38, wspace=0.31
    )
    save_figure(fig, output, "q_frequency_analysis")


def nearest_row(frame: pd.DataFrame, target: float) -> pd.Series:
    ranked = frame.assign(_distance=(frame.delta_psnr - target).abs()).sort_values(
        ["_distance", "filename"]
    )
    return ranked.iloc[0]


def select_samples(frame: pd.DataFrame) -> pd.DataFrame:
    q1 = frame.loc[frame.frequency_group == "Q1"]
    q3 = frame.loc[frame.frequency_group == "Q3"]
    q3_negative = q3.loc[q3.delta_psnr < 0]
    requests = [
        ("q1_median", q1, float(q1.delta_psnr.median())),
        ("q3_median", q3, float(q3.delta_psnr.median())),
        ("q3_75th_percentile", q3, float(q3.delta_psnr.quantile(0.75))),
        ("q3_negative_median", q3_negative, float(q3_negative.delta_psnr.median())),
    ]
    rows: list[dict[str, object]] = []
    for role, subset, target in requests:
        selected = nearest_row(subset, target)
        hr = read_rgb(Path(selected.hr_path))
        x, y, width, height = highest_energy_crop(basicsr_y(hr), 96)
        rows.append(
            {
                "filename": selected.filename,
                "frequency_group": selected.frequency_group,
                "selection_role": role,
                "target_delta_psnr": target,
                "delta_psnr": selected.delta_psnr,
                "sobel_score": selected.sobel_score,
                "crop_x": x,
                "crop_y": y,
                "crop_width": width,
                "crop_height": height,
            }
        )
    selected_frame = pd.DataFrame(rows)
    expected = [
        "pond_115.png",
        "storagetanks_109.png",
        "church_127.png",
        "denseresidential_120.png",
    ]
    if selected_frame.filename.tolist() != expected:
        raise ValueError(
            "Deterministic selection changed; expected "
            f"{expected}, got {selected_frame.filename.tolist()}"
        )
    return selected_frame


def build_qualitative_figure(
    frame: pd.DataFrame, selected: pd.DataFrame, output: Path
) -> None:
    configure_plotting()
    indexed = frame.set_index("filename")
    fig, axes = plt.subplots(4, 4, figsize=(7.3, 6.35))
    labels = ("Bicubic", "MambaIR", "DFM-Mamba", "HR")
    for row_index, sample in selected.reset_index(drop=True).iterrows():
        metric = indexed.loc[sample.filename]
        hr = read_rgb(Path(metric.hr_path))
        lq = read_rgb(Path(metric.lq_path))
        mambair = read_rgb(Path(metric.mambair_path))
        ours = read_rgb(Path(metric.ours6_path))
        bicubic = np.clip(matlab_bicubic_imresize(lq.astype(np.float32), 4), 0, 1)
        x = int(sample.crop_x)
        y = int(sample.crop_y)
        width = int(sample.crop_width)
        height = int(sample.crop_height)
        for column, (image, label) in enumerate(
            zip((bicubic, mambair, ours, hr), labels)
        ):
            ax = axes[row_index, column]
            ax.imshow(image[y : y + height, x : x + width])
            ax.axis("off")
            if row_index == 0:
                ax.set_title(label, pad=4, fontsize=9)
            if column == 0:
                ax.text(
                    -0.12,
                    0.5,
                    f"{Path(sample.filename).stem}\n{sample.frequency_group}\nDelta PSNR={sample.delta_psnr:+.4f} dB",
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=6.8,
                )
    fig.subplots_adjust(
        left=0.205, right=0.995, top=0.955, bottom=0.015, hspace=0.13, wspace=0.07
    )
    save_figure(fig, output, "q_objective_crops")


def build_report(
    summary: pd.DataFrame, statistics: pd.DataFrame, selected: pd.DataFrame
) -> str:
    q = summary.set_index("group")
    spearman = statistics.loc[statistics.test == "spearman_all"].iloc[0]
    controlled = statistics.loc[
        statistics.test == "spearman_class_controlled"
    ].iloc[0]
    lines = [
        "# AID Q1/Q2/Q3 频率复杂度分组分析",
        "",
        "## 核心结论",
        "",
        (
            "DFM-Mamba 在高频复杂图像上取得了更大的平均收益，并在 Q3 上表现出更明显的梯度与小波高频误差改善；"
            "但逐图连续相关性较弱，因此不能声称收益随频率复杂度稳定单调增加，也不能声称所有高频图像均获得提升。"
        ),
        "",
        "## 分组结果",
        "",
        "| Group | N | MambaIR PSNR | DFM-Mamba PSNR | Delta PSNR | 95% CI | Positive | Delta SSIM | Grad reduction | HF reduction |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for group in (*Q_GROUPS, "Overall"):
        row = q.loc[group]
        lines.append(
            f"| {group} | {int(row['count'])} | {row['mambair_psnr_mean']:.4f} | "
            f"{row['ours6_psnr_mean']:.4f} | {row['delta_psnr_mean']:+.4f} | "
            f"[{row['delta_psnr_ci_low']:+.4f}, {row['delta_psnr_ci_high']:+.4f}] | "
            f"{row['positive_psnr_ratio']:.1%} | {row['delta_ssim_mean']:+.6f} | "
            f"{row['grad_reduction_mean']:+.6e} | {row['hf_reduction_mean']:+.6e} |"
        )
    lines.extend(
        [
            "",
            "## 连续相关性与解释边界",
            "",
            f"- 全体样本 Spearman rho={spearman.statistic:.4f}, p={spearman.p_value:.4f}。",
            (
                f"- 类别内中心化后 rho={controlled.statistic:.4f}，"
                f"{int(controlled.iterations):,} 次类别内置换 p={controlled.p_value:.4f}。"
            ),
            "- Q 组均值呈递增趋势，但连续相关证据未达到 0.05 显著性阈值。",
            "- 频率复杂度是收益差异的关联因素之一，而不是逐图收益的充分条件。",
            "",
            "## 客观样例",
            "",
            "| Filename | Group | Selection rule | Delta PSNR | Crop (x,y,w,h) |",
            "|---|---|---|---:|---|",
        ]
    )
    for row in selected.itertuples(index=False):
        lines.append(
            f"| {row.filename} | {row.frequency_group} | {row.selection_role} | "
            f"{row.delta_psnr:+.4f} | ({row.crop_x},{row.crop_y},{row.crop_width},{row.crop_height}) |"
        )
    lines.extend(
        [
            "",
            "## 协议",
            "",
            "- Q1/Q2/Q3 由 HR Sobel 平均梯度按固定排名独立确定，数量为 225/450/225。",
            "- PSNR、SSIM、Grad-MAE 和 HF-MAE 均复用原逐图指标表，不重新筛选或修改图像。",
            "- 所有定性裁剪均由 HR 最大 Sobel 能量的 96x96 窗口确定。",
        ]
    )
    return "\n".join(lines) + "\n"


def validate_outputs(temp_root: Path, frame: pd.DataFrame, summary: pd.DataFrame) -> None:
    expected = EXPECTED_COUNTS
    actual = frame.frequency_group.value_counts().to_dict()
    if actual != expected:
        raise AssertionError(f"Q counts changed: {actual}")
    q_rows = summary.set_index("group").loc[list(Q_GROUPS)]
    weighted = float(
        np.average(q_rows.delta_psnr_mean, weights=q_rows["count"].to_numpy(float))
    )
    overall = float(summary.loc[summary.group == "Overall", "delta_psnr_mean"].iloc[0])
    if not math.isclose(weighted, overall, rel_tol=0, abs_tol=1e-12):
        raise AssertionError(f"Weighted Q mean {weighted} != overall {overall}")
    for path in temp_root.rglob("*"):
        if path.is_file() and path.suffix.lower() in {".csv", ".json", ".md"}:
            text = path.read_text(encoding="utf-8-sig")
            present = [token for token in FORBIDDEN_OUTPUT_TOKENS if token in text]
            if present:
                raise AssertionError(f"Forbidden tokens {present} in {path}")
    required = [
        temp_root / "data" / "q_per_image_metrics.csv",
        temp_root / "data" / "q_group_summary.csv",
        temp_root / "data" / "q_statistics.csv",
        temp_root / "data" / "q_selected_samples.csv",
        temp_root / "figures" / "q_frequency_analysis.png",
        temp_root / "figures" / "q_frequency_analysis.pdf",
        temp_root / "qualitative" / "q_objective_crops.png",
        temp_root / "qualitative" / "q_objective_crops.pdf",
        temp_root / "report" / "analysis_report.md",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise AssertionError(f"Missing outputs: {missing}")


def main() -> int:
    args = parse_args()
    if args.bootstrap <= 0:
        raise ValueError("--bootstrap must be positive")
    output = args.output_root.resolve()
    if output.exists() and not args.overwrite:
        raise FileExistsError(
            f"Output already exists; use --overwrite explicitly: {output}"
        )

    frame = load_and_validate_metrics(args.metrics)
    summary = build_summary(frame, args.bootstrap, args.seed)
    statistics = build_statistics(frame, args.bootstrap, args.seed)
    selected = select_samples(frame)

    temp_parent = output.parent
    temp_parent.mkdir(parents=True, exist_ok=True)
    temp_root = Path(
        tempfile.mkdtemp(prefix=f".{output.name}_tmp_", dir=str(temp_parent))
    )
    try:
        data_dir = temp_root / "data"
        figures_dir = temp_root / "figures"
        qualitative_dir = temp_root / "qualitative"
        report_dir = temp_root / "report"
        for directory in (data_dir, figures_dir, qualitative_dir, report_dir):
            directory.mkdir(parents=True, exist_ok=True)

        q_columns = [column for column in frame.columns if not column.startswith("gain_")]
        q_frame = frame[q_columns].copy()
        q_frame.to_csv(
            data_dir / "q_per_image_metrics.csv",
            index=False,
            encoding="utf-8-sig",
            float_format="%.12g",
        )
        summary.to_csv(
            data_dir / "q_group_summary.csv",
            index=False,
            encoding="utf-8-sig",
            float_format="%.12g",
        )
        statistics.to_csv(
            data_dir / "q_statistics.csv",
            index=False,
            encoding="utf-8-sig",
            float_format="%.12g",
        )
        selected.to_csv(
            data_dir / "q_selected_samples.csv",
            index=False,
            encoding="utf-8-sig",
            float_format="%.12g",
        )

        protocol = json.loads(args.protocol.read_text(encoding="utf-8-sig"))
        clean_protocol = {
            key: value
            for key, value in protocol.items()
            if not any(token in key for token in ("gain", "crosstab"))
        }
        clean_protocol.update(
            {
                "analysis": "Q1/Q2/Q3 HR Sobel frequency groups only",
                "source_metrics": str(args.metrics.resolve()),
                "source_directories": {
                    "HR": str(Path(frame.iloc[0].hr_path).parent),
                    "LQ": str(Path(frame.iloc[0].lq_path).parent),
                    "MambaIR": str(Path(frame.iloc[0].mambair_path).parent),
                    "DFM-Mamba": str(Path(frame.iloc[0].ours6_path).parent),
                },
                "bootstrap_iterations": args.bootstrap,
                "random_seed": args.seed,
                "sample_selection": [
                    "Q1 delta-PSNR median",
                    "Q3 delta-PSNR median",
                    "Q3 delta-PSNR 75th percentile",
                    "Q3 negative-delta median",
                ],
            }
        )
        (data_dir / "q_metric_protocol.json").write_text(
            json.dumps(clean_protocol, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        build_statistical_figure(frame, summary, statistics, figures_dir, args.seed)
        build_qualitative_figure(frame, selected, qualitative_dir)
        (report_dir / "analysis_report.md").write_text(
            build_report(summary, statistics, selected), encoding="utf-8"
        )
        validation = {
            "image_count": len(frame),
            "q_counts": frame.frequency_group.value_counts().sort_index().to_dict(),
            "weighted_q_delta_psnr": float(
                np.average(
                    summary.iloc[:3].delta_psnr_mean,
                    weights=summary.iloc[:3]["count"],
                )
            ),
            "overall_delta_psnr": float(summary.iloc[3].delta_psnr_mean),
            "selected_samples": selected.filename.tolist(),
            "q_only_content_scan_passed": True,
        }
        (report_dir / "verification.json").write_text(
            json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        validate_outputs(temp_root, q_frame, summary)

        if output.exists():
            shutil.rmtree(output)
        temp_root.replace(output)
        print(output)
        return 0
    except Exception:
        shutil.rmtree(temp_root, ignore_errors=True)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
