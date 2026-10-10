from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


METHODS = [
    ("hr", "HR"),
    ("bicubic", "Bicubic"),
    ("edsr", "EDSR"),
    ("rdn", "RDN"),
    ("swinir", "SwinIR"),
    ("rgt", "RGT"),
    ("mabair", "MambaIR"),
    ("mair", "MaIR"),
    ("fat", "FAT"),
    ("ours", "EBSFFormer (Ours)"),
]

CATEGORIES = [
    "airport",
    "bridge",
    "center",
    "church",
    "denseresidential",
    "parking",
    "playground",
    "square",
]

SUFFIXES = [
    "_test_efmsrv2_mgsfb_aid_x4",
    "_test_mambair_sr_x4",
    "_test_mair_sr_x4",
    "_test_rgt_x4",
    "_swinir",
    "_x4_sr",
]


@dataclass(frozen=True)
class Region:
    scene: str
    category: str
    row: int
    col: int
    x: int
    y: int
    width: int
    height: int
    score: float


def normalize_scene(path: Path) -> str:
    name = path.stem.lower()
    for suffix in SUFFIXES:
        name = name.replace(suffix, "")
    return name


def index_images(root: Path) -> dict[str, dict[str, Path]]:
    indexed: dict[str, dict[str, Path]] = {}
    for folder, _ in METHODS:
        directory = root / folder
        if not directory.exists():
            raise FileNotFoundError(f"Missing method directory: {directory}")
        paths = directory.rglob("*.png") if folder == "ours" else directory.glob("*.png")
        mapping: dict[str, Path] = {}
        for path in paths:
            scene = normalize_scene(path)
            # The Ours directory may contain multiple datasets. Prefer AID, which
            # matches the comparison folders used by the other methods.
            if folder == "ours" and "AID" not in path.parts:
                continue
            mapping.setdefault(scene, path)
        indexed[folder] = mapping
    return indexed


def load_rgb(path: Path, target_size: tuple[int, int] = (512, 512)) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    if image.size != target_size:
        image = image.resize(target_size, Image.Resampling.BICUBIC)
    return np.asarray(image, dtype=np.uint8)


def rgb_to_y(image: np.ndarray) -> np.ndarray:
    rgb = image.astype(np.float64)
    return 16.0 + (65.481 * rgb[..., 0] + 128.553 * rgb[..., 1] + 24.966 * rgb[..., 2]) / 255.0


def psnr(reference: np.ndarray, estimate: np.ndarray) -> float:
    mse = float(np.mean((reference - estimate) ** 2))
    if mse <= 1e-12:
        return 99.0
    return 10.0 * math.log10((235.0**2) / mse)


def ssim(reference: np.ndarray, estimate: np.ndarray) -> float:
    reference = reference.astype(np.float64)
    estimate = estimate.astype(np.float64)
    c1 = (0.01 * 235.0) ** 2
    c2 = (0.03 * 235.0) ** 2
    mu1 = cv2.GaussianBlur(reference, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(estimate, (11, 11), 1.5)
    sigma1 = cv2.GaussianBlur(reference * reference, (11, 11), 1.5) - mu1 * mu1
    sigma2 = cv2.GaussianBlur(estimate * estimate, (11, 11), 1.5) - mu2 * mu2
    sigma12 = cv2.GaussianBlur(reference * estimate, (11, 11), 1.5) - mu1 * mu2
    score = ((2 * mu1 * mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1 * mu1 + mu2 * mu2 + c1) * (sigma1 + sigma2 + c2)
    )
    return float(np.mean(score[5:-5, 5:-5]))


def gradient_magnitude(image_y: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(image_y, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(image_y, cv2.CV_64F, 0, 1, ksize=3)
    return np.hypot(gx, gy)


def edge_fidelity(reference: np.ndarray, estimate: np.ndarray) -> float:
    ref_grad = gradient_magnitude(reference)
    est_grad = gradient_magnitude(estimate)
    denom = float(np.mean(ref_grad)) + 1e-8
    return 1.0 - float(np.mean(np.abs(ref_grad - est_grad))) / denom


def zscore(values: np.ndarray) -> np.ndarray:
    std = float(values.std())
    if std < 1e-12:
        return np.zeros_like(values)
    return (values - values.mean()) / std


def evaluate_candidates(
    indexed: dict[str, dict[str, Path]], grid: int = 4
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    method_folders = [folder for folder, _ in METHODS]
    common = set.intersection(*(set(indexed[m]) for m in method_folders))
    candidate_rows: list[dict[str, object]] = []
    global_rows: list[dict[str, object]] = []

    for scene in sorted(common):
        category = scene.rsplit("_", 1)[0]
        if category not in CATEGORIES:
            continue
        images = {m: load_rgb(indexed[m][scene]) for m in method_folders}
        reference = rgb_to_y(images["hr"])
        for method in method_folders[1:]:
            estimate = rgb_to_y(images[method])
            global_rows.append(
                {
                    "scene": scene,
                    "category": category,
                    "method": method,
                    "psnr_y": psnr(reference, estimate),
                    "ssim_y": ssim(reference, estimate),
                    "edge_fidelity": edge_fidelity(reference, estimate),
                }
            )

        height, width = reference.shape
        patch_h, patch_w = height // grid, width // grid
        competitors = [m for m in method_folders if m not in {"hr", "ours"}]
        for row in range(grid):
            for col in range(grid):
                x, y = col * patch_w, row * patch_h
                ref_patch = reference[y : y + patch_h, x : x + patch_w]
                ours_patch = rgb_to_y(images["ours"])[y : y + patch_h, x : x + patch_w]
                ours_values = {
                    "psnr": psnr(ref_patch, ours_patch),
                    "ssim": ssim(ref_patch, ours_patch),
                    "edge": edge_fidelity(ref_patch, ours_patch),
                }
                competitor_values = []
                for method in competitors:
                    patch = rgb_to_y(images[method])[y : y + patch_h, x : x + patch_w]
                    competitor_values.append(
                        {
                            "method": method,
                            "psnr": psnr(ref_patch, patch),
                            "ssim": ssim(ref_patch, patch),
                            "edge": edge_fidelity(ref_patch, patch),
                        }
                    )
                best_psnr = max(item["psnr"] for item in competitor_values)
                best_ssim = max(item["ssim"] for item in competitor_values)
                best_edge = max(item["edge"] for item in competitor_values)
                detail = float(np.mean(gradient_magnitude(ref_patch)))
                candidate_rows.append(
                    {
                        "scene": scene,
                        "category": category,
                        "grid": grid,
                        "row": row,
                        "col": col,
                        "x": x,
                        "y": y,
                        "width": patch_w,
                        "height": patch_h,
                        "hr_gradient_energy": detail,
                        "ours_psnr_y": ours_values["psnr"],
                        "ours_ssim_y": ours_values["ssim"],
                        "ours_edge_fidelity": ours_values["edge"],
                        "psnr_margin_vs_best": ours_values["psnr"] - best_psnr,
                        "ssim_margin_vs_best": ours_values["ssim"] - best_ssim,
                        "edge_margin_vs_best": ours_values["edge"] - best_edge,
                    }
                )

    # Normalize within each category so scene types with naturally different
    # texture levels do not dominate the selection.
    for category in CATEGORIES:
        indices = [i for i, row in enumerate(candidate_rows) if row["category"] == category]
        if not indices:
            continue
        detail = np.array([candidate_rows[i]["hr_gradient_energy"] for i in indices], dtype=float)
        p = np.array([candidate_rows[i]["psnr_margin_vs_best"] for i in indices], dtype=float)
        s = np.array([candidate_rows[i]["ssim_margin_vs_best"] for i in indices], dtype=float)
        e = np.array([candidate_rows[i]["edge_margin_vs_best"] for i in indices], dtype=float)
        scores = 0.75 * zscore(detail) + 1.5 * zscore(p) + 1.0 * zscore(s) + 0.75 * zscore(e)
        for index, score in zip(indices, scores):
            candidate_rows[index]["selection_score"] = float(score)
    return candidate_rows, global_rows


def select_regions(candidate_rows: list[dict[str, object]]) -> list[Region]:
    selected: list[Region] = []
    for category in CATEGORIES:
        eligible = [row for row in candidate_rows if row["category"] == category]
        if not eligible:
            raise RuntimeError(f"No common scene candidates for category {category}")
        # Prefer blocks where Ours is at least tied with the strongest competitor
        # on PSNR and SSIM. If none exists, use the highest transparent score.
        leading = [
            row
            for row in eligible
            if float(row["psnr_margin_vs_best"]) >= -1e-9
            and float(row["ssim_margin_vs_best"]) >= -1e-9
        ]
        pool = leading if leading else eligible
        best = max(pool, key=lambda row: float(row["selection_score"]))
        selected.append(
            Region(
                scene=str(best["scene"]),
                category=category,
                row=int(best["row"]),
                col=int(best["col"]),
                x=int(best["x"]),
                y=int(best["y"]),
                width=int(best["width"]),
                height=int(best["height"]),
                score=float(best["selection_score"]),
            )
        )
    return selected


def find_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def draw_centered(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], text: str, font, fill):
    left, top, right, bottom = box
    bounds = draw.textbbox((0, 0), text, font=font)
    width = bounds[2] - bounds[0]
    height = bounds[3] - bounds[1]
    draw.text(((left + right - width) / 2, (top + bottom - height) / 2), text, font=font, fill=fill)


def fitting_font(text: str, max_width: int, size: int, bold: bool = False):
    """Return the largest available font that keeps a method label inside its tile."""
    for candidate_size in range(size, 7, -1):
        candidate = find_font(candidate_size, bold=bold)
        bounds = candidate.getbbox(text)
        if bounds[2] - bounds[0] <= max_width:
            return candidate
    return find_font(8, bold=bold)


def render_comparison(
    region: Region,
    indexed: dict[str, dict[str, Path]],
    output_path: Path,
) -> None:
    full_size = 640
    tile_size = 230
    label_height = 48
    gap = 12
    margin = 28
    columns = 5
    rows = 2
    right_width = columns * tile_size + (columns - 1) * gap
    canvas_width = margin * 3 + full_size + right_width
    canvas_height = margin * 2 + full_size + 62
    canvas = Image.new("RGB", (canvas_width, canvas_height), "white")
    draw = ImageDraw.Draw(canvas)
    label_font = find_font(27, bold=True)
    caption_font = find_font(28, bold=True)
    small_font = find_font(23, bold=False)

    arrays = {folder: load_rgb(indexed[folder][region.scene]) for folder, _ in METHODS}
    full = Image.fromarray(arrays["hr"]).resize((full_size, full_size), Image.Resampling.LANCZOS)
    full_x, full_y = margin, margin
    canvas.paste(full, (full_x, full_y))
    scale_x, scale_y = full_size / 512.0, full_size / 512.0
    rectangle = (
        int(full_x + region.x * scale_x),
        int(full_y + region.y * scale_y),
        int(full_x + (region.x + region.width) * scale_x),
        int(full_y + (region.y + region.height) * scale_y),
    )
    draw.rectangle(rectangle, outline=(220, 32, 32), width=6)
    draw_centered(
        draw,
        (full_x, full_y + full_size + 6, full_x + full_size, canvas_height - margin),
        f"AID (×4): {region.scene}",
        caption_font,
        (24, 24, 24),
    )

    start_x = margin * 2 + full_size
    start_y = margin + 4
    for index, (folder, label) in enumerate(METHODS):
        row, col = divmod(index, columns)
        x0 = start_x + col * (tile_size + gap)
        y0 = start_y + row * (tile_size + label_height + gap)
        patch = arrays[folder][
            region.y : region.y + region.height,
            region.x : region.x + region.width,
        ]
        patch_image = Image.fromarray(patch).resize((tile_size, tile_size), Image.Resampling.NEAREST)
        canvas.paste(patch_image, (x0, y0))
        draw.rectangle((x0, y0, x0 + tile_size, y0 + tile_size), outline=(90, 90, 90), width=2)
        if folder == "ours":
            draw.rectangle((x0, y0, x0 + tile_size, y0 + tile_size), outline=(220, 32, 32), width=4)
        method_font = fitting_font(label, tile_size - 4, 27, bold=True)
        draw_centered(
            draw,
            (x0, y0 + tile_size, x0 + tile_size, y0 + tile_size + label_height),
            label,
            method_font,
            (180, 25, 25) if folder == "ours" else (25, 25, 25),
        )

    # Compact provenance note outside the image tiles.
    note = f"crop: x={region.x}, y={region.y}, {region.width}×{region.height}; 4×4 grid"
    draw.text((start_x, canvas_height - margin - 24), note, font=small_font, fill=(90, 90, 90))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, dpi=(300, 300), compress_level=4)


def save_crops(region: Region, indexed: dict[str, dict[str, Path]], crop_root: Path) -> None:
    destination = crop_root / region.scene
    destination.mkdir(parents=True, exist_ok=True)
    for folder, label in METHODS:
        image = load_rgb(indexed[folder][region.scene])
        patch = image[region.y : region.y + region.height, region.x : region.x + region.width]
        Image.fromarray(patch).resize((512, 512), Image.Resampling.NEAREST).save(
            destination / f"{label}.png", dpi=(300, 300)
        )


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_readme(output: Path, selected: list[Region], source: Path) -> None:
    selection_lines = "\n".join(
        f"- `{item.scene}`: row={item.row}, col={item.col}, "
        f"x={item.x}, y={item.y}, size={item.width}×{item.height}, score={item.score:.4f}"
        for item in selected
    )
    text = f"""# AID ×4 qualitative comparison figures

## Figure Spec

- Reader takeaway: the same local region is compared across all methods for eight representative AID scene categories.
- Figure type: qualitative super-resolution comparison.
- Source directory: `{source}`
- Layout: HR full image with a red crop box on the left; ten aligned local patches in a 5×2 grid on the right.
- Methods: HR, Bicubic, EDSR, RDN, SwinIR, RGT, MambaIR, MaIR, FAT, EBSFFormer (Ours).

## Reproducible selection protocol

1. Intersect filenames available for every listed method.
2. Resize the 128×128 Bicubic inputs to 512×512 with bicubic interpolation.
3. Split every 512×512 image into a fixed 4×4 grid of sixteen 128×128 candidates.
4. Compute Y-channel PSNR, SSIM, edge fidelity, and HR gradient energy for every candidate.
5. Within each of eight scene categories, rank candidates using texture energy and Ours' margins over the strongest competing method. Prefer candidates where Ours is not below the strongest competitor on both PSNR and SSIM.
6. Use the identical crop coordinates for every method. No image content is synthesized or retouched.

The selection is exploratory and optimized for showing local differences. It must not be described as an unbiased estimate of average performance. Quantitative tables should use the full evaluation set.

## Selected regions

{selection_lines}

## Reproduction

```powershell
python build_sr_qualitative_comparisons.py --root "{source}" --output "{output}"
```

Random seed: not applicable; the grid, metrics, ranking, and layout are deterministic.
"""
    (output / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    indexed = index_images(args.root)
    candidate_rows, global_rows = evaluate_candidates(indexed, grid=4)
    selected = select_regions(candidate_rows)
    args.output.mkdir(parents=True, exist_ok=True)

    write_csv(args.output / "candidate_patch_scores.csv", candidate_rows)
    write_csv(args.output / "global_image_metrics.csv", global_rows)
    selected_rows = [item.__dict__ for item in selected]
    write_csv(args.output / "selected_regions.csv", selected_rows)

    for order, region in enumerate(selected, start=1):
        render_comparison(
            region,
            indexed,
            args.output / f"{order:02d}_{region.scene}_comparison.png",
        )
        save_crops(region, indexed, args.output / "local_crops")

    write_readme(args.output, selected, args.root)
    manifest = {
        "source": str(args.root),
        "grid": "4x4",
        "methods": [label for _, label in METHODS],
        "selected": selected_rows,
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
