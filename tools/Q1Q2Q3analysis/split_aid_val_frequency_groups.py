from __future__ import annotations

import argparse
import csv
import math
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


SUPPORTED_EXTENSIONS = {".png"}
SOBEL_MAX = math.sqrt(2.0)
HISTOGRAM_BINS = 65536


@dataclass
class ImageRecord:
    filename: str
    class_name: str
    hr_source: Path
    lq_source: Path
    sobel_score: float
    high_gradient_ratio: float = 0.0
    global_rank: int = 0
    frequency_group: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split paired AID validation images by HR Sobel complexity."
    )
    parser.add_argument("--root", type=Path, required=True, help="Directory containing HR and LQ.")
    parser.add_argument("--output", type=Path, required=True, help="Fresh output directory.")
    parser.add_argument("--crop-border", type=int, default=4)
    return parser.parse_args()


def list_images(directory: Path) -> dict[str, Path]:
    return {
        path.name: path
        for path in sorted(directory.iterdir())
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    }


def rgb_to_basicsr_y(rgb: np.ndarray) -> np.ndarray:
    return (
        65.481 * rgb[..., 0]
        + 128.553 * rgb[..., 1]
        + 24.966 * rgb[..., 2]
        + 16.0
    ) / 255.0


def sobel_magnitude(image_path: Path, crop_border: int) -> tuple[np.ndarray, tuple[int, int]]:
    with Image.open(image_path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.float64) / 255.0
        size = image.size

    y = rgb_to_basicsr_y(rgb)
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
    magnitude = np.sqrt(gx * gx + gy * gy)
    if crop_border:
        if min(magnitude.shape) <= crop_border * 2:
            raise ValueError(f"{image_path} is too small for crop_border={crop_border}.")
        magnitude = magnitude[crop_border:-crop_border, crop_border:-crop_border]
    return magnitude, size


def class_name_from_filename(filename: str) -> str:
    stem = Path(filename).stem
    return stem.rsplit("_", 1)[0] if "_" in stem else stem


def percentile_from_histogram(histogram: np.ndarray, percentile: float) -> float:
    cumulative = np.cumsum(histogram, dtype=np.int64)
    target = int(math.ceil(cumulative[-1] * percentile))
    index = int(np.searchsorted(cumulative, target, side="left"))
    return (index + 0.5) * SOBEL_MAX / HISTOGRAM_BINS


def build_records(root: Path, crop_border: int) -> tuple[list[ImageRecord], float]:
    hr_dir = root / "HR"
    lq_dir = root / "LQ"
    if not hr_dir.is_dir() or not lq_dir.is_dir():
        raise FileNotFoundError(f"Expected HR and LQ directories under {root}.")

    hr_images = list_images(hr_dir)
    lq_images = list_images(lq_dir)
    if set(hr_images) != set(lq_images):
        missing_lq = sorted(set(hr_images) - set(lq_images))
        missing_hr = sorted(set(lq_images) - set(hr_images))
        raise ValueError(
            f"HR/LQ filename mismatch. Missing LQ: {missing_lq[:5]}; "
            f"missing HR: {missing_hr[:5]}."
        )
    if len(hr_images) != 900:
        raise ValueError(f"Expected 900 paired PNG files, found {len(hr_images)}.")

    records: list[ImageRecord] = []
    histogram = np.zeros(HISTOGRAM_BINS, dtype=np.int64)
    for filename in sorted(hr_images):
        magnitude, hr_size = sobel_magnitude(hr_images[filename], crop_border)
        with Image.open(lq_images[filename]) as lq_image:
            lq_size = lq_image.size
        if hr_size != (lq_size[0] * 4, lq_size[1] * 4):
            raise ValueError(f"Non-x4 pair {filename}: HR={hr_size}, LQ={lq_size}.")

        counts, _ = np.histogram(magnitude, bins=HISTOGRAM_BINS, range=(0.0, SOBEL_MAX))
        histogram += counts.astype(np.int64)
        records.append(
            ImageRecord(
                filename=filename,
                class_name=class_name_from_filename(filename),
                hr_source=hr_images[filename],
                lq_source=lq_images[filename],
                sobel_score=float(magnitude.mean()),
            )
        )

    high_gradient_threshold = percentile_from_histogram(histogram, 0.75)
    for record in records:
        magnitude, _ = sobel_magnitude(record.hr_source, crop_border)
        record.high_gradient_ratio = float(np.mean(magnitude > high_gradient_threshold))

    records.sort(key=lambda item: (item.sobel_score, item.filename))
    q1_count = len(records) // 4
    q3_start = len(records) - q1_count
    for index, record in enumerate(records):
        record.global_rank = index + 1
        if index < q1_count:
            record.frequency_group = "Q1"
        elif index < q3_start:
            record.frequency_group = "Q2"
        else:
            record.frequency_group = "Q3"
    return records, high_gradient_threshold


def write_mapping(path: Path, records: list[ImageRecord]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "filename",
                "class_name",
                "hr_source",
                "lq_source",
                "sobel_score",
                "high_gradient_ratio",
                "global_rank",
                "frequency_group",
            ]
        )
        for record in records:
            writer.writerow(
                [
                    record.filename,
                    record.class_name,
                    str(record.hr_source),
                    str(record.lq_source),
                    f"{record.sobel_score:.12f}",
                    f"{record.high_gradient_ratio:.12f}",
                    record.global_rank,
                    record.frequency_group,
                ]
            )


def group_summary(records: list[ImageRecord], group: str) -> dict[str, object]:
    selected = [record for record in records if record.frequency_group == group]
    scores = np.asarray([record.sobel_score for record in selected], dtype=np.float64)
    ratios = np.asarray([record.high_gradient_ratio for record in selected], dtype=np.float64)
    return {
        "group": group,
        "count": len(selected),
        "sobel_min": float(scores.min()),
        "sobel_mean": float(scores.mean()),
        "sobel_median": float(np.median(scores)),
        "sobel_max": float(scores.max()),
        "high_ratio_min": float(ratios.min()),
        "high_ratio_mean": float(ratios.mean()),
        "high_ratio_median": float(np.median(ratios)),
        "high_ratio_max": float(ratios.max()),
        "class_count": len({record.class_name for record in selected}),
    }


def write_summary(path: Path, summaries: list[dict[str, object]]) -> None:
    fieldnames = list(summaries[0])
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for summary in summaries:
            writer.writerow(summary)


def make_contact_sheet(records: list[ImageRecord], path: Path, title: str) -> None:
    columns, rows = 4, 5
    cell_width, cell_height = 210, 190
    title_height = 34
    canvas = Image.new("RGB", (columns * cell_width, title_height + rows * cell_height), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((10, 10), title, fill="black", font=font)

    for index, record in enumerate(records):
        row, column = divmod(index, columns)
        x = column * cell_width
        y = title_height + row * cell_height
        with Image.open(record.hr_source) as image:
            thumbnail = image.convert("RGB")
            thumbnail.thumbnail((190, 155), Image.Resampling.LANCZOS)
        image_x = x + (cell_width - thumbnail.width) // 2
        canvas.paste(thumbnail, (image_x, y + 4))
        label = f"{record.filename}  {record.sobel_score:.5f}"
        draw.text((x + 6, y + 164), label, fill="black", font=font)
    canvas.save(path)


def write_readme(
    path: Path,
    root: Path,
    records: list[ImageRecord],
    threshold: float,
    summaries: list[dict[str, object]],
) -> None:
    q1 = [record for record in records if record.frequency_group == "Q1"][:20]
    q3 = [record for record in records if record.frequency_group == "Q3"][-20:]
    q1_max = max(record.sobel_score for record in records if record.frequency_group == "Q1")
    q2_min = min(record.sobel_score for record in records if record.frequency_group == "Q2")
    q2_max = max(record.sobel_score for record in records if record.frequency_group == "Q2")
    q3_min = min(record.sobel_score for record in records if record.frequency_group == "Q3")
    lines = [
        "# AID validation frequency groups",
        "",
        f"Source: `{root}`",
        "",
        "- Q1: lowest 25% Sobel complexity (225 paired images).",
        "- Q2: middle 50% (450 paired images).",
        "- Q3: highest 25% Sobel complexity (225 paired images).",
        "- Complexity is computed from HR only; LQ is copied by filename pairing.",
        "- RGB is converted to BasicSR/BT.601 Y, normalized Sobel magnitude is computed,",
        "  and the gradient map is cropped by 4 pixels before averaging.",
        f"- High-gradient pixels are those above the global 75th-percentile threshold `{threshold:.12f}`.",
        "",
        "## Observed group boundaries",
        "",
        f"- Q1 max / Q2 min: `{q1_max:.12f}` / `{q2_min:.12f}`",
        f"- Q2 max / Q3 min: `{q2_max:.12f}` / `{q3_min:.12f}`",
        "",
        "## Group summary",
        "",
        "| Group | Count | Sobel mean | High-gradient ratio mean | Classes |",
        "|---|---:|---:|---:|---:|",
    ]
    for summary in summaries:
        lines.append(
            f"| {summary['group']} | {summary['count']} | "
            f"{summary['sobel_mean']:.8f} | {summary['high_ratio_mean']:.8f} | "
            f"{summary['class_count']} |"
        )
    lines.extend(["", "## Q1 lowest 20", ""])
    lines.extend(f"- {record.filename}: {record.sobel_score:.12f}" for record in q1)
    lines.extend(["", "## Q3 highest 20", ""])
    lines.extend(f"- {record.filename}: {record.sobel_score:.12f}" for record in reversed(q3))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def validate_output(stage: Path, records: list[ImageRecord], summaries: list[dict[str, object]]) -> None:
    expected = {"Q1": 225, "Q2": 450, "Q3": 225}
    if {summary["group"]: summary["count"] for summary in summaries} != expected:
        raise AssertionError("Unexpected group counts.")

    score_means = [float(summary["sobel_mean"]) for summary in summaries]
    ratio_means = [float(summary["high_ratio_mean"]) for summary in summaries]
    if not (score_means[0] < score_means[1] < score_means[2]):
        raise AssertionError("Sobel means are not strictly increasing.")
    if not (ratio_means[0] < ratio_means[1] < ratio_means[2]):
        raise AssertionError("High-gradient ratios are not strictly increasing.")

    copied_names: list[str] = []
    for group, count in expected.items():
        hr_files = sorted((stage / "HR" / group).glob("*.png"))
        lq_files = sorted((stage / "LQ" / group).glob("*.png"))
        if len(hr_files) != count or len(lq_files) != count:
            raise AssertionError(f"Copied count mismatch in {group}.")
        if [path.name for path in hr_files] != [path.name for path in lq_files]:
            raise AssertionError(f"HR/LQ copied filenames differ in {group}.")
        copied_names.extend(path.name for path in hr_files)
        for hr_path, lq_path in zip(hr_files, lq_files):
            record = next(item for item in records if item.filename == hr_path.name)
            if hr_path.stat().st_size != record.hr_source.stat().st_size:
                raise AssertionError(f"HR copy size mismatch: {hr_path.name}.")
            if lq_path.stat().st_size != record.lq_source.stat().st_size:
                raise AssertionError(f"LQ copy size mismatch: {lq_path.name}.")
    if len(copied_names) != len(set(copied_names)) or len(copied_names) != len(records):
        raise AssertionError("Copied files contain duplicates or omissions.")


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    output = args.output.resolve()
    stage = output.with_name(output.name + ".tmp")
    if output.exists() or stage.exists():
        raise FileExistsError(f"Output or staging directory already exists: {output}")
    if root == output or root in output.parents:
        raise ValueError("Output must not be inside the source validation directory.")

    records, threshold = build_records(root, args.crop_border)
    stage.mkdir(parents=True)
    try:
        for group in ("Q1", "Q2", "Q3"):
            (stage / "HR" / group).mkdir(parents=True)
            (stage / "LQ" / group).mkdir(parents=True)

        for record in records:
            shutil.copy2(record.hr_source, stage / "HR" / record.frequency_group / record.filename)
            shutil.copy2(record.lq_source, stage / "LQ" / record.frequency_group / record.filename)

        summaries = [group_summary(records, group) for group in ("Q1", "Q2", "Q3")]
        write_mapping(stage / "mapping.csv", records)
        write_summary(stage / "summary.csv", summaries)
        write_readme(stage / "README.md", root, records, threshold, summaries)
        make_contact_sheet(records[:20], stage / "Q1_lowest20_contact.png", "Q1 lowest-frequency examples")
        make_contact_sheet(records[-20:], stage / "Q3_highest20_contact.png", "Q3 highest-frequency examples")
        validate_output(stage, records, summaries)
        stage.rename(output)
    except Exception:
        if stage.exists():
            shutil.rmtree(stage)
        raise

    print(f"Created {output}")
    for summary in summaries:
        print(
            f"{summary['group']}: n={summary['count']}, "
            f"sobel_mean={summary['sobel_mean']:.8f}, "
            f"high_ratio_mean={summary['high_ratio_mean']:.8f}, "
            f"classes={summary['class_count']}"
        )
    print(f"High-gradient threshold: {threshold:.12f}")


if __name__ == "__main__":
    main()
