"""Render the parameter-count versus average-PSNR comparison figure.

The script reads the paper's extracted comparison table rather than duplicating
the reported values.  Average PSNR is calculated over AID, DIOR, and DOTA at
×4 for each learned method.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
TABLE_PATH = ROOT / "_paper_openxml3" / "tables.json"
OUTPUT_DIR = ROOT / "figures"
MARKER_AREA = 100
OTHER_METHOD_COLOR = "#2b83ba"
OURS_COLOR = "#d7191c"


@dataclass(frozen=True)
class MethodPoint:
    """A learned method's parameter count and mean ×4 PSNR."""

    name: str
    params_m: float
    average_psnr: float
    is_ours: bool


def display_name(raw_name: str) -> str:
    """Remove reference indices and the legend qualifier from a table label."""
    name = re.sub(r"\s*\[\d+\]", "", raw_name)
    name = re.sub(r"\[\d+\]", "", name)
    return name.replace(" (Ours)", "").strip()


def load_plot_data(table_path: Path = TABLE_PATH) -> list[MethodPoint]:
    """Extract the learned-method comparison rows from the paper table."""
    tables = json.loads(table_path.read_text(encoding="utf-8-sig"))
    comparison_table = next(
        table["data"]
        for table in tables
        if table["data"][0]
        == ["方法", "Params", "类型", "指标", "AID ×4", "DIOR ×4", "DOTA ×4"]
    )

    points: list[MethodPoint] = []
    for row in comparison_table[1:]:
        if len(row) != 7 or row[3] != "PSNR↑" or row[1] == "/":
            continue
        psnr_values = [float(value) for value in row[4:7]]
        points.append(
            MethodPoint(
                name=display_name(row[0]),
                params_m=float(row[1].removesuffix("M")),
                average_psnr=round(sum(psnr_values) / len(psnr_values), 4),
                is_ours="Ours" in row[0],
            )
        )
    return points


def render_figure(points: list[MethodPoint], output_dir: Path = OUTPUT_DIR) -> tuple[Path, Path]:
    """Render uniform, borderless markers and return the PNG and PDF paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 5.2), constrained_layout=True)

    for point in points:
        color = OURS_COLOR if point.is_ours else OTHER_METHOD_COLOR
        ax.scatter(
            point.params_m,
            point.average_psnr,
            s=MARKER_AREA,
            color=color,
            edgecolors="none",
            linewidths=0,
            zorder=3,
        )
        x_offset, y_offset = (0.0, 10) if point.is_ours else (0.0, 9)
        ax.annotate(
            point.name,
            (point.params_m, point.average_psnr),
            xytext=(x_offset, y_offset),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            color=color,
            fontweight="bold" if point.is_ours else "normal",
        )

    ax.set_xlabel("Parameters (M)")
    ax.set_ylabel("Average PSNR (dB)")
    ax.set_xlim(0, 24.5)
    ax.set_ylim(31.55, 32.42)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.45, zorder=0)
    ax.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", label="Other methods", markerfacecolor=OTHER_METHOD_COLOR, markeredgecolor="none", markersize=6),
            Line2D([0], [0], marker="o", color="none", label="EBSFFormer (Ours)", markerfacecolor=OURS_COLOR, markeredgecolor="none", markersize=6),
        ],
        loc="upper left",
        frameon=True,
        fontsize=8,
    )

    png_path = output_dir / "parameter_psnr_tradeoff.png"
    pdf_path = output_dir / "parameter_psnr_tradeoff.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def main() -> None:
    points = load_plot_data()
    png_path, pdf_path = render_figure(points)
    print(png_path)
    print(pdf_path)


if __name__ == "__main__":
    main()
