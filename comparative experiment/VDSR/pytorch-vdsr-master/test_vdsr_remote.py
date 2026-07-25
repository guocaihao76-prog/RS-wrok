import argparse
import csv
import glob
import math
import os
import time

import cv2
import numpy as np
import torch
from torch.autograd import Variable

from vdsr import Net


def bgr2y(img):
    if img.dtype != np.float32:
        img = img.astype(np.float32)
    b, g, r = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    return 16.0 + (24.966 * b + 128.553 * g + 65.481 * r) / 255.0


def calculate_psnr(pred, gt, crop_border=0):
    if crop_border > 0:
        pred = pred[crop_border:-crop_border, crop_border:-crop_border]
        gt = gt[crop_border:-crop_border, crop_border:-crop_border]
    pred = pred.astype(np.float64)
    gt = gt.astype(np.float64)
    mse = np.mean((pred - gt) ** 2)
    if mse == 0:
        return 100.0
    return 20.0 * math.log10(255.0 / math.sqrt(mse))


def calculate_ssim(img1, img2, crop_border=0):
    if crop_border > 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border]
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)

    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img1 ** 2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2 ** 2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return ssim_map.mean()


def list_pairs(hr_dir, lq_dir):
    suffixes = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")
    hr_paths = []
    for suffix in suffixes:
        hr_paths.extend(glob.glob(os.path.join(hr_dir, suffix)))
    hr_paths = sorted(hr_paths)

    pairs = []
    for hr_path in hr_paths:
        name = os.path.basename(hr_path)
        stem, _ = os.path.splitext(name)
        candidates = [os.path.join(lq_dir, name)]
        for ext in [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]:
            candidates.append(os.path.join(lq_dir, stem + ext))
        lq_path = next((p for p in candidates if os.path.exists(p)), None)
        if lq_path is not None:
            pairs.append((stem, lq_path, hr_path))
    return pairs


def load_model(model_path, cuda):
    checkpoint = torch.load(model_path, map_location=lambda storage, loc: storage)
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        loaded = checkpoint["model"]
        if hasattr(loaded, "state_dict"):
            model = Net()
            model.load_state_dict(loaded.state_dict())
        else:
            model = loaded
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        model = Net()
        model.load_state_dict(checkpoint["state_dict"])
    else:
        model = Net()
        model.load_state_dict(checkpoint)

    model.eval()
    if cuda:
        model = model.cuda()
    return model


def run_one(model, lq, hr, scale, cuda):
    h, w = hr.shape[:2]
    bicubic = cv2.resize(lq, (w, h), interpolation=cv2.INTER_CUBIC)
    bicubic_y = bgr2y(bicubic)
    hr_y = bgr2y(hr)

    im_input = bicubic_y.astype(np.float32) / 255.0
    im_input = torch.from_numpy(im_input).float().view(1, 1, im_input.shape[0], im_input.shape[1])
    im_input = Variable(im_input)
    if cuda:
        im_input = im_input.cuda()

    start = time.time()
    with torch.no_grad():
        sr_y = model(im_input)
    elapsed = time.time() - start

    sr_y = sr_y.cpu().data[0].numpy().astype(np.float32)[0, :, :] * 255.0
    sr_y = np.clip(sr_y, 0, 255)

    ycrcb = cv2.cvtColor(bicubic, cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = np.round(sr_y).astype(np.uint8)
    sr_bgr = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

    psnr = calculate_psnr(sr_y, hr_y, crop_border=scale)
    ssim = calculate_ssim(sr_y, hr_y, crop_border=scale)
    return sr_bgr, psnr, ssim, elapsed


def main():
    parser = argparse.ArgumentParser(description="Evaluate VDSR on paired remote sensing SR datasets.")
    parser.add_argument("--model", required=True, help="Path to VDSR checkpoint")
    parser.add_argument("--hr_dir", required=True)
    parser.add_argument("--lq_dir", required=True)
    parser.add_argument("--save_dir", required=True)
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--gpus", default="0")
    args = parser.parse_args()

    if args.cuda:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")

    os.makedirs(args.save_dir, exist_ok=True)
    sr_dir = os.path.join(args.save_dir, "SR")
    os.makedirs(sr_dir, exist_ok=True)

    model = load_model(args.model, args.cuda)
    pairs = list_pairs(args.hr_dir, args.lq_dir)
    if not pairs:
        raise RuntimeError("No HR/LQ pairs found.")

    rows = []
    psnrs, ssims, times = [], [], []
    for idx, (stem, lq_path, hr_path) in enumerate(pairs, 1):
        lq = cv2.imread(lq_path, cv2.IMREAD_COLOR)
        hr = cv2.imread(hr_path, cv2.IMREAD_COLOR)
        if lq is None or hr is None:
            print("Skip unreadable pair:", lq_path, hr_path)
            continue
        sr_bgr, psnr, ssim, elapsed = run_one(model, lq, hr, args.scale, args.cuda)
        cv2.imwrite(os.path.join(sr_dir, stem + "_VDSR.png"), sr_bgr)
        rows.append([stem, psnr, ssim, elapsed])
        psnrs.append(psnr)
        ssims.append(ssim)
        times.append(elapsed)
        if idx % 50 == 0 or idx == len(pairs):
            print("[{}/{}] {} PSNR_Y={:.4f}, SSIM_Y={:.6f}".format(idx, len(pairs), stem, psnr, ssim))

    csv_path = os.path.join(args.save_dir, "per_image_metrics.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "psnr_y", "ssim_y", "time_sec"])
        writer.writerows(rows)

    summary_path = os.path.join(args.save_dir, "summary.txt")
    with open(summary_path, "w") as f:
        f.write("Images: {}\n".format(len(psnrs)))
        f.write("Mean PSNR_Y: {:.4f}\n".format(float(np.mean(psnrs))))
        f.write("Mean SSIM_Y: {:.6f}\n".format(float(np.mean(ssims))))
        f.write("Mean Time: {:.6f} sec\n".format(float(np.mean(times))))

    print("Mean PSNR_Y: {:.4f}".format(float(np.mean(psnrs))))
    print("Mean SSIM_Y: {:.6f}".format(float(np.mean(ssims))))
    print("Saved SR images:", sr_dir)
    print("Saved metrics:", csv_path)
    print("Saved summary:", summary_path)


if __name__ == "__main__":
    main()
