import os
import cv2
import numpy as np
from pathlib import Path

dirs = [
    "/mnt/sdb/train_val_data_20250212_final/AID/val/HR",
    "/mnt/sdb/train_val_data_20250212_final/AID/val/LQ",
    "/mnt/sdb/train_val_data_20250212_final/DIOR/HR",
    "/mnt/sdb/train_val_data_20250212_final/DIOR/LQ",
    "/mnt/sdb/train_val_data_20250212_final/DOTA/HR",
    "/mnt/sdb/train_val_data_20250212_final/DOTA/LQ",
]

bad_files = []

for d in dirs:
    print(f"\nChecking: {d}")
    for path in Path(d).rglob("*"):
        if path.suffix.lower() not in [".png", ".jpg", ".jpeg", ".bmp"]:
            continue

        try:
            with open(path, "rb") as f:
                img_bytes = f.read()

            img_np = np.frombuffer(img_bytes, np.uint8)
            img = cv2.imdecode(img_np, cv2.IMREAD_COLOR)

            if img is None:
                print(f"[BAD] imdecode failed: {path}")
                bad_files.append(str(path))

        except Exception as e:
            print(f"[ERROR] {path} -> {e}")
            bad_files.append(str(path))

print("\n========== Result ==========")
if bad_files:
    print(f"Found {len(bad_files)} bad image(s):")
    for f in bad_files:
        print(f)
else:
    print("No bad images found.")
