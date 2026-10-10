"""Discover and render aligned selected qualitative crops for real-image SR.

Candidate scores are only a screening aid. Final crops must be visually reviewed.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

METHODS = ["Bicubic", "EDSR", "RDN", "SwinIR", "RGT", "MambaIR", "MaIR", "Ours"]
PANEL_METHODS = METHODS + ["LR"]
SIZE = 48


def args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--mode", choices=("candidates", "final"), required=True)
    p.add_argument("--selected-crops", type=Path)
    p.add_argument("--dpi", type=int, default=300)
    return p.parse_args()


def rgb(path: str | Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def gray(a: np.ndarray) -> np.ndarray:
    x = a.astype(np.float32)
    return .299 * x[..., 0] + .587 * x[..., 1] + .114 * x[..., 2]


def features(a: np.ndarray) -> tuple[float, float, float]:
    y = gray(a)
    dx, dy = np.diff(y, axis=1), np.diff(y, axis=0)
    ag = float((np.mean(np.abs(dx)) + np.mean(np.abs(dy))) / 2)
    lap = -4*y[1:-1, 1:-1] + y[:-2, 1:-1] + y[2:, 1:-1] + y[1:-1, :-2] + y[1:-1, 2:]
    texture = float(np.std(y))
    return ag, float(np.var(lap)), texture


def validate_manifest(df: pd.DataFrame) -> None:
    if len(df) != 27 or df.sample_id.nunique() != 27:
        raise ValueError("Manifest must contain exactly 27 unique common samples")
    for _, row in df.iterrows():
        for method in METHODS:
            a = rgb(row[f"{method}_path"])
            if a.shape != (512, 512, 3):
                raise ValueError(f"{row.sample_id}/{method}: {a.shape}")
        if rgb(row.lq_path).shape != (128, 128, 3):
            raise ValueError(f"{row.sample_id}/LR has invalid shape")


def discover(df: pd.DataFrame, out: Path) -> pd.DataFrame:
    records = []
    learned = [m for m in METHODS if m not in ("Bicubic", "Ours")]
    for _, row in df.iterrows():
        ims = {m: rgb(row[f"{m}_path"]) for m in METHODS}
        local = []
        for y in range(16, 512-SIZE, 16):
            for x in range(16, 512-SIZE, 16):
                fs = {m: features(a[y:y+SIZE, x:x+SIZE]) for m, a in ims.items()}
                oa, ol, ot = fs["Ours"]
                base_ag = np.median([fs[m][0] for m in learned])
                base_lap = np.median([fs[m][1] for m in learned])
                # Rank aid only: texture gate rejects nearly flat regions; clipping penalty
                clip = np.mean((ims["Ours"][y:y+SIZE, x:x+SIZE] < 3) | (ims["Ours"][y:y+SIZE, x:x+SIZE] > 252))
                score = (oa-base_ag)/(base_ag+1e-6) + .25*(ol-base_lap)/(base_lap+1e-6) - 2*clip
                if ot > 12:
                    local.append((score, x, y, oa-base_ag, ol-base_lap, ot, clip))
        local.sort(reverse=True)
        chosen = []
        for item in local:
            _, x, y, *_ = item
            if all(abs(x-cx) >= SIZE or abs(y-cy) >= SIZE for _, cx, cy, *_ in chosen):
                chosen.append(item)
            if len(chosen) == 4:
                break
        for rank, (score, x, y, da, dl, tex, clip) in enumerate(chosen, 1):
            records.append(dict(sample_id=row.sample_id, rank=rank, x=x, y=y, size=SIZE,
                                screening_score=score, ag_advantage=da, laplacian_advantage=dl,
                                texture_std=tex, clipping_fraction=clip))
    cand = pd.DataFrame(records)
    out.mkdir(parents=True, exist_ok=True)
    cand.to_csv(out/"crop_candidates.csv", index=False, encoding="utf-8-sig")
    render_candidate_catalog(df, cand, out)
    return cand


def render_candidate_catalog(df: pd.DataFrame, cand: pd.DataFrame, out: Path) -> None:
    rows = {r.sample_id: r for _, r in df.iterrows()}
    for page, start in enumerate(range(0, len(cand), 24), 1):
        batch = cand.iloc[start:start+24]
        fig, axes = plt.subplots(6, 4, figsize=(12, 17), constrained_layout=True)
        for ax in axes.flat:
            ax.axis("off")
        for ax, (_, c) in zip(axes.flat, batch.iterrows()):
            row = rows[c.sample_id]
            a = rgb(row.Ours_path)[int(c.y):int(c.y)+SIZE, int(c.x):int(c.x)+SIZE]
            ax.imshow(a, interpolation="nearest")
            ax.set_title(f"{c.sample_id} r{c['rank']} ({int(c.x)},{int(c.y)}) s={c.screening_score:.2f}", fontsize=8)
        fig.savefig(out/f"candidate_catalog_{page:02d}.png", dpi=180, facecolor="white")
        plt.close(fig)


def render_one(row: pd.Series, crop: pd.Series, png: Path, pdf: Path, dpi: int) -> None:
    x, y, size = map(int, (crop.x, crop.y, crop["size"]))
    if size != SIZE or x < 0 or y < 0 or x+size > 512 or y+size > 512 or x % 4 or y % 4:
        raise ValueError(f"Invalid crop for {row.sample_id}: {(x,y,size)}")
    images = {m: rgb(row[f"{m}_path"]) for m in METHODS}
    lr = rgb(row.lq_path)
    fig = plt.figure(figsize=(11.7, 7.4), layout="constrained")
    gs = fig.add_gridspec(3, 5, width_ratios=[1.42, 1.42, 1, 1, 1])
    overview = fig.add_subplot(gs[:, :2])
    overview.imshow(images["Ours"])
    overview.add_patch(plt.Rectangle((x, y), size, size, fill=False, edgecolor="#ef3b32", linewidth=2.2))
    overview.set_title(f"{row.sample_id}   crop=({x},{y},{size})", loc="left", fontsize=10)
    overview.set_xlabel("Ours overview", fontsize=10)
    overview.set_xticks([]); overview.set_yticks([])
    for i, method in enumerate(PANEL_METHODS):
        ax = fig.add_subplot(gs[i//3, 2+i%3])
        if method == "LR":
            patch = lr[y//4:(y+size)//4, x//4:(x+size)//4]
            label = "LR (×4 enlarged)"
        else:
            patch = images[method][y:y+size, x:x+size]
            label = method
        ax.imshow(patch, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        color = "#e1261c" if method == "Ours" else "black"
        width = 2.5 if method == "Ours" else 1.0
        for spine in ax.spines.values():
            spine.set_color(color); spine.set_linewidth(width)
        ax.set_xlabel(label, color=color, fontsize=10, fontweight="bold" if method == "Ours" else "normal")
    fig.suptitle("Selected qualitative example (unpaired real remote-sensing image)", fontsize=11)
    fig.savefig(png, dpi=dpi, facecolor="white")
    fig.savefig(pdf, dpi=dpi, facecolor="white")
    plt.close(fig)


def render_final(df: pd.DataFrame, selected_path: Path, out: Path, dpi: int) -> None:
    sel = pd.read_csv(selected_path)
    required = {"sample_id", "x", "y", "size", "selection_note"}
    if not required.issubset(sel.columns) or len(sel) != 6 or sel.sample_id.nunique() != 6:
        raise ValueError("selected_crops.csv must contain six distinct samples and required columns")
    rows = {r.sample_id: r for _, r in df.iterrows()}
    png_dir, pdf_dir = out/"png", out/"pdf"
    png_dir.mkdir(parents=True, exist_ok=True); pdf_dir.mkdir(parents=True, exist_ok=True)
    for order, (_, crop) in enumerate(sel.iterrows(), 1):
        if crop.sample_id not in rows:
            raise KeyError(crop.sample_id)
        stem = f"{order:02d}_{crop.sample_id}_x{int(crop.x)}_y{int(crop.y)}_s{int(crop['size'])}"
        render_one(rows[crop.sample_id], crop, png_dir/f"{stem}.png", pdf_dir/f"{stem}.pdf", dpi)
    sel.to_csv(out/"selected_crops.csv", index=False, encoding="utf-8-sig")
    make_contact_sheet(sorted(png_dir.glob("*.png")), out/"selected_examples_contact_sheet.png")
    (out/"figure_caption_and_limitations.md").write_text(
        "**Selected qualitative examples.** All SR crops use identical 48×48 coordinates; the LR panel "
        "shows the corresponding 12×12 region enlarged by nearest-neighbor display. These examples were "
        "intentionally selected after visual inspection to illustrate local cases favorable to Ours. "
        "Because paired HR images are unavailable, they do not establish faithful structural recovery or "
        "overall superiority; hallucinated detail, sharpening, ringing, and noise remain possible.\n",
        encoding="utf-8")


def make_contact_sheet(paths: list[Path], output: Path) -> None:
    ims = [Image.open(p).convert("RGB") for p in paths]
    thumb_w = 1000
    thumbs = [im.resize((thumb_w, round(im.height*thumb_w/im.width)), Image.Resampling.LANCZOS) for im in ims]
    margin = 24; h = max(t.height for t in thumbs); canvas = Image.new("RGB", (2*thumb_w+3*margin, 3*h+4*margin), "white")
    for i, im in enumerate(thumbs):
        canvas.paste(im, (margin+(i%2)*(thumb_w+margin), margin+(i//2)*(h+margin)))
    canvas.save(output, quality=95)


def main() -> None:
    a = args(); df = pd.read_csv(a.manifest, dtype={"numeric_id": str})
    validate_manifest(df)
    if a.mode == "candidates":
        discover(df, a.output_root)
    else:
        if not a.selected_crops:
            raise ValueError("--selected-crops is required in final mode")
        render_final(df, a.selected_crops, a.output_root, a.dpi)


if __name__ == "__main__":
    main()
