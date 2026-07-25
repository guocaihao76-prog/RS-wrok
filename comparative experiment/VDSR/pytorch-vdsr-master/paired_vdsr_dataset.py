from __future__ import print_function

import glob
import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


IMAGE_PATTERNS = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")


def bgr2y(img):
    """Convert a BGR image in [0, 255] to BT.601 limited-range Y."""
    img = img.astype(np.float32, copy=False)
    b, g, r = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    return 16.0 + (24.966 * b + 128.553 * g + 65.481 * r) / 255.0


def list_image_pairs(hr_dir, lq_dir):
    hr_paths = []
    for pattern in IMAGE_PATTERNS:
        hr_paths.extend(glob.glob(os.path.join(hr_dir, pattern)))
    hr_paths = sorted(set(hr_paths))

    pairs = []
    for hr_path in hr_paths:
        filename = os.path.basename(hr_path)
        stem, _ = os.path.splitext(filename)
        candidates = [os.path.join(lq_dir, filename)]
        candidates.extend(os.path.join(lq_dir, stem + ext) for ext in
                          (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"))
        lq_path = next((path for path in candidates if os.path.isfile(path)), None)
        if lq_path is not None:
            pairs.append((stem, lq_path, hr_path))
    return pairs


def augment_pair(lq, hr, use_hflip=True, use_rot=True):
    hflip = use_hflip and random.random() < 0.5
    vflip = use_rot and random.random() < 0.5
    rot90 = use_rot and random.random() < 0.5

    if hflip:
        lq = np.flip(lq, axis=1)
        hr = np.flip(hr, axis=1)
    if vflip:
        lq = np.flip(lq, axis=0)
        hr = np.flip(hr, axis=0)
    if rot90:
        lq = np.transpose(lq, (1, 0, 2))
        hr = np.transpose(hr, (1, 0, 2))
    return np.ascontiguousarray(lq), np.ascontiguousarray(hr)


class PairedVDSRDataset(Dataset):
    """Dynamic paired crops for the controlled VDSR* training protocol."""

    def __init__(self, hr_dir, lq_dir, scale=4, gt_size=192,
                 use_hflip=True, use_rot=True, expected_pairs=0):
        super(PairedVDSRDataset, self).__init__()
        if gt_size % scale != 0:
            raise ValueError("gt_size must be divisible by scale")
        self.hr_dir = hr_dir
        self.lq_dir = lq_dir
        self.scale = int(scale)
        self.gt_size = int(gt_size)
        self.lq_size = self.gt_size // self.scale
        self.use_hflip = bool(use_hflip)
        self.use_rot = bool(use_rot)
        self.pairs = list_image_pairs(hr_dir, lq_dir)
        if not self.pairs:
            raise RuntimeError("No paired HR/LQ images found")
        if expected_pairs and len(self.pairs) != int(expected_pairs):
            raise RuntimeError("Expected {} image pairs, found {}".format(
                expected_pairs, len(self.pairs)))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        stem, lq_path, hr_path = self.pairs[index]
        lq = cv2.imread(lq_path, cv2.IMREAD_COLOR)
        hr = cv2.imread(hr_path, cv2.IMREAD_COLOR)
        if lq is None or hr is None:
            raise RuntimeError("Failed to read pair {}: {} / {}".format(
                stem, lq_path, hr_path))

        lq_h, lq_w = lq.shape[:2]
        hr_h, hr_w = hr.shape[:2]
        if hr_h != lq_h * self.scale or hr_w != lq_w * self.scale:
            raise RuntimeError(
                "Scale mismatch for {}: LQ={}x{}, HR={}x{}, scale={}".format(
                    stem, lq_w, lq_h, hr_w, hr_h, self.scale))
        if lq_h < self.lq_size or lq_w < self.lq_size:
            raise RuntimeError(
                "Image {} is smaller than requested LQ crop {}".format(
                    stem, self.lq_size))

        top = random.randint(0, lq_h - self.lq_size)
        left = random.randint(0, lq_w - self.lq_size)
        hr_top, hr_left = top * self.scale, left * self.scale
        lq_crop = lq[top:top + self.lq_size, left:left + self.lq_size, :]
        hr_crop = hr[hr_top:hr_top + self.gt_size,
                     hr_left:hr_left + self.gt_size, :]
        lq_crop, hr_crop = augment_pair(
            lq_crop, hr_crop, self.use_hflip, self.use_rot)

        bicubic = cv2.resize(
            lq_crop, (self.gt_size, self.gt_size),
            interpolation=cv2.INTER_CUBIC)
        input_y = bgr2y(bicubic) / 255.0
        target_y = bgr2y(hr_crop) / 255.0

        input_tensor = torch.from_numpy(
            np.ascontiguousarray(input_y[None, :, :])).float()
        target_tensor = torch.from_numpy(
            np.ascontiguousarray(target_y[None, :, :])).float()
        return input_tensor, target_tensor

