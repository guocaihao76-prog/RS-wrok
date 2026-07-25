import os
from PIL import Image

def check_dir(root_dir, gt_name="HR", lq_name="LQ"):
    gt_dir = os.path.join(root_dir, gt_name)
    lq_dir = os.path.join(root_dir, lq_name)
    valid_ext = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
    
    names = sorted([f for f in os.listdir(lq_dir) if f.lower().endswith(valid_ext)])
    bad = []
    for name in names:
        gt_path = os.path.join(gt_dir, name)
        lq_path = os.path.join(lq_dir, name)
        for path in (lq_path, gt_path):
            if not os.path.exists(path):
                print(f"[MISSING] {path}")
                bad.append(path)
                continue
            try:
                # 第一次：verify 只做格式校验，不解码像素
                with Image.open(path) as img:
                    img.verify()
                # 第二次：真正做 convert("RGB")，和你训练代码完全一致
                with Image.open(path) as img:
                    img.convert("RGB")
            except Exception as e:
                print(f"[BAD] {path}  ->  {type(e).__name__}: {e}")
                bad.append(path)
    print(f"\n>>> {root_dir}: total={len(names)}, bad/missing={len(bad)}")
    return bad

if __name__ == "__main__":
    check_dir("/mnt/sdb/train_val_data_20250212_final/AID/train")
    check_dir("/mnt/sdb/train_val_data_20250212_final/AID/val")