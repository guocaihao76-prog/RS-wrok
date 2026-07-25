import argparse
import glob
import os
import random

import cv2
import h5py
import numpy as np


def bgr2y(img):
    """Convert uint8/float BGR image to Y channel in [0, 255]."""
    if img.dtype != np.float32:
        img = img.astype(np.float32)
    b, g, r = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    return 16.0 + (24.966 * b + 128.553 * g + 65.481 * r) / 255.0


def augment_pair(x, y, mode):
    if mode == 0:
        return x, y
    if mode == 1:
        return np.flip(x, 0), np.flip(y, 0)
    if mode == 2:
        return np.flip(x, 1), np.flip(y, 1)
    if mode == 3:
        return np.rot90(x, 1), np.rot90(y, 1)
    if mode == 4:
        return np.rot90(x, 2), np.rot90(y, 2)
    if mode == 5:
        return np.rot90(x, 3), np.rot90(y, 3)
    if mode == 6:
        return np.flip(np.rot90(x, 1), 0), np.flip(np.rot90(y, 1), 0)
    return np.flip(np.rot90(x, 1), 1), np.flip(np.rot90(y, 1), 1)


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
            pairs.append((lq_path, hr_path))
    return pairs


def append_patch(data_ds, label_ds, count, data_patch, label_patch):
    data_ds.resize((count + 1, 1, data_patch.shape[0], data_patch.shape[1]))
    label_ds.resize((count + 1, 1, label_patch.shape[0], label_patch.shape[1]))
    data_ds[count, 0, :, :] = data_patch.astype(np.float32) / 255.0
    label_ds[count, 0, :, :] = label_patch.astype(np.float32) / 255.0


def main():
    parser = argparse.ArgumentParser(description="Prepare VDSR HDF5 data from paired HR/LQ folders.")
    parser.add_argument("--hr_dir", required=True, help="Training HR folder")
    parser.add_argument("--lq_dir", required=True, help="Training LQ folder")
    parser.add_argument("--out_h5", required=True, help="Output HDF5 path")
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--patch_size", type=int, default=64, help="Patch size on bicubic/HR image")
    parser.add_argument("--stride", type=int, default=64)
    parser.add_argument("--aug", type=int, default=4, help="Number of augmentation modes to use, 1-8")
    parser.add_argument("--max_patches", type=int, default=0, help="Optional maximum number of patches")
    parser.add_argument("--seed", type=int, default=10)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(os.path.dirname(args.out_h5), exist_ok=True)

    pairs = list_pairs(args.hr_dir, args.lq_dir)
    if not pairs:
        raise RuntimeError("No HR/LQ pairs found.")
    print("Found {} pairs.".format(len(pairs)))

    aug_modes = list(range(max(1, min(args.aug, 8))))
    count = 0
    with h5py.File(args.out_h5, "w") as h5:
        data_ds = h5.create_dataset(
            "data",
            shape=(0, 1, args.patch_size, args.patch_size),
            maxshape=(None, 1, args.patch_size, args.patch_size),
            chunks=(1, 1, args.patch_size, args.patch_size),
            dtype=np.float32,
        )
        label_ds = h5.create_dataset(
            "label",
            shape=(0, 1, args.patch_size, args.patch_size),
            maxshape=(None, 1, args.patch_size, args.patch_size),
            chunks=(1, 1, args.patch_size, args.patch_size),
            dtype=np.float32,
        )

        for pair_idx, (lq_path, hr_path) in enumerate(pairs, 1):
            lq = cv2.imread(lq_path, cv2.IMREAD_COLOR)
            hr = cv2.imread(hr_path, cv2.IMREAD_COLOR)
            if lq is None or hr is None:
                print("Skip unreadable pair:", lq_path, hr_path)
                continue

            h, w = hr.shape[:2]
            bicubic = cv2.resize(lq, (w, h), interpolation=cv2.INTER_CUBIC)
            data_y = bgr2y(bicubic)
            label_y = bgr2y(hr)

            for top in range(0, h - args.patch_size + 1, args.stride):
                for left in range(0, w - args.patch_size + 1, args.stride):
                    data_patch = data_y[top:top + args.patch_size, left:left + args.patch_size]
                    label_patch = label_y[top:top + args.patch_size, left:left + args.patch_size]
                    for mode in aug_modes:
                        aug_data, aug_label = augment_pair(data_patch, label_patch, mode)
                        append_patch(data_ds, label_ds, count, aug_data, aug_label)
                        count += 1
                        if args.max_patches > 0 and count >= args.max_patches:
                            print("Reached max_patches={}".format(args.max_patches))
                            print("Saved {} patches to {}".format(count, args.out_h5))
                            return

            if pair_idx % 50 == 0:
                print("Processed {}/{} pairs, patches={}".format(pair_idx, len(pairs), count))

    print("Saved {} patches to {}".format(count, args.out_h5))


if __name__ == "__main__":
    main()
