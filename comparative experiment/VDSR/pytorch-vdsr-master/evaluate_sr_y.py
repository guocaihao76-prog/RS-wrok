from __future__ import print_function

import argparse
import csv
import glob
import os

import cv2
import numpy as np

from test_vdsr_remote import bgr2y, calculate_psnr, calculate_ssim


IMAGE_PATTERNS = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")


def list_images(folder):
    paths = []
    for pattern in IMAGE_PATTERNS:
        paths.extend(glob.glob(os.path.join(folder, pattern)))
    return sorted(set(paths))


def find_image(folder, stem):
    for extension in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
        path = os.path.join(folder, stem + extension)
        if os.path.isfile(path):
            return path
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate saved SR images with one common Y-channel protocol")
    parser.add_argument("--sr_dir", required=True)
    parser.add_argument("--gt_dir", required=True)
    parser.add_argument("--save_dir", required=True)
    parser.add_argument("--crop_border", type=int, default=4)
    parser.add_argument(
        "--filename_suffix", default="",
        help="Suffix appended to the GT stem in SR filenames, e.g. _VDSR")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    gt_paths = list_images(args.gt_dir)
    if not gt_paths:
        raise RuntimeError("No GT images found in {}".format(args.gt_dir))

    rows, psnrs, ssims = [], [], []
    missing = []
    for gt_path in gt_paths:
        gt_stem = os.path.splitext(os.path.basename(gt_path))[0]
        sr_path = find_image(args.sr_dir, gt_stem + args.filename_suffix)
        if sr_path is None:
            missing.append(gt_stem)
            continue
        gt = cv2.imread(gt_path, cv2.IMREAD_COLOR)
        sr = cv2.imread(sr_path, cv2.IMREAD_COLOR)
        if gt is None or sr is None:
            raise RuntimeError("Failed to decode pair: {} / {}".format(
                gt_path, sr_path))
        if gt.shape != sr.shape:
            raise RuntimeError("Shape mismatch for {}: GT={}, SR={}".format(
                gt_stem, gt.shape, sr.shape))
        gt_y = bgr2y(gt)
        sr_y = bgr2y(sr)
        psnr = calculate_psnr(sr_y, gt_y, args.crop_border)
        ssim = calculate_ssim(sr_y, gt_y, args.crop_border)
        rows.append([gt_stem, psnr, ssim, sr_path, gt_path])
        psnrs.append(psnr)
        ssims.append(ssim)

    if missing:
        raise RuntimeError(
            "Missing {} SR images; first missing names: {}".format(
                len(missing), ", ".join(missing[:10])))
    if len(rows) != len(gt_paths):
        raise RuntimeError("Evaluated {} of {} GT images".format(
            len(rows), len(gt_paths)))

    csv_path = os.path.join(args.save_dir, "per_image_metrics.csv")
    with open(csv_path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["name", "psnr_y", "ssim_y", "sr_path", "gt_path"])
        writer.writerows(rows)

    mean_psnr = float(np.mean(psnrs))
    mean_ssim = float(np.mean(ssims))
    summary_path = os.path.join(args.save_dir, "summary.txt")
    with open(summary_path, "w") as handle:
        handle.write("Images: {}\n".format(len(rows)))
        handle.write("Crop border: {}\n".format(args.crop_border))
        handle.write("Mean PSNR_Y: {:.4f}\n".format(mean_psnr))
        handle.write("Mean SSIM_Y: {:.6f}\n".format(mean_ssim))

    print("Images: {}".format(len(rows)))
    print("Mean PSNR_Y: {:.4f}".format(mean_psnr))
    print("Mean SSIM_Y: {:.6f}".format(mean_ssim))
    print("Saved metrics: {}".format(csv_path))
    print("Saved summary: {}".format(summary_path))


if __name__ == "__main__":
    main()
