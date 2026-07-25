import argparse
import csv
import importlib
import sys
import types
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm


IMG_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def prepare_fat_import(code_dir: str = None) -> None:
    """Prepare imports for both FAT-main and single-file FAT folders.

    Supported layouts:
      1. FAT-main/models/FAT.py + FAT-main/models/FSSA.py
      2. folder/FAT.py + folder/FSSA.py

    The original FAT code imports `from models.FSSA import ...`, so for layout
    2 we create a lightweight `models` package pointing at that folder.
    """

    script_dir = Path(__file__).resolve().parent
    root = Path(code_dir).resolve() if code_dir else script_dir

    candidates = [
        root / "models",
        root,
        script_dir / "models",
        script_dir,
    ]

    for base in candidates:
        fat_py = base / "FAT.py"
        fssa_py = base / "FSSA.py"
        if not (fat_py.is_file() and fssa_py.is_file()):
            continue

        if base.name == "models":
            project_root = base.parent
            if str(project_root) not in sys.path:
                sys.path.insert(0, str(project_root))

            loaded = sys.modules.get("models")
            loaded_paths = [Path(p).resolve() for p in getattr(loaded, "__path__", [])] if loaded else []
            if loaded is not None and base.resolve() not in loaded_paths:
                del sys.modules["models"]
            return

        if str(base) not in sys.path:
            sys.path.insert(0, str(base))
        models_pkg = types.ModuleType("models")
        models_pkg.__path__ = [str(base)]
        sys.modules["models"] = models_pkg
        return

    raise FileNotFoundError(
        f"Cannot find FAT.py and FSSA.py. Searched under: "
        f"{', '.join(str(p) for p in candidates)}"
    )


def import_fat_class(code_dir: str = None):
    prepare_fat_import(code_dir)
    return importlib.import_module("models.FAT").FAT


def find_pair_dirs(root_dir: str) -> Tuple[Path, Path]:
    root = Path(root_dir)
    gt_dir = None
    lq_dir = None
    for name in ("HR", "GT", "hr", "gt"):
        candidate = root / name
        if candidate.is_dir():
            gt_dir = candidate
            break
    for name in ("LQ", "LR", "lq", "lr"):
        candidate = root / name
        if candidate.is_dir():
            lq_dir = candidate
            break
    if gt_dir is None or lq_dir is None:
        raise FileNotFoundError(f"Expected HR/LQ or GT/LR subfolders under {root}")
    return gt_dir, lq_dir


def list_paired_images(test_dir: str) -> List[Tuple[Path, Path, str]]:
    gt_dir, lq_dir = find_pair_dirs(test_dir)
    pairs = []
    for lq_path in sorted(lq_dir.iterdir(), key=lambda p: p.name):
        if lq_path.suffix.lower() not in IMG_EXTENSIONS:
            continue
        gt_path = gt_dir / lq_path.name
        if gt_path.exists():
            pairs.append((lq_path, gt_path, lq_path.name))
    if not pairs:
        raise RuntimeError(f"No paired images found under {test_dir}")
    return pairs


def pil_to_fat_tensor(img: Image.Image, device: torch.device) -> torch.Tensor:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)
    tensor = tensor * 2.0 - 1.0
    return tensor.to(device)


def fat_tensor_to_01(x: torch.Tensor) -> torch.Tensor:
    return ((x + 1.0) * 0.5).clamp(0.0, 1.0)


def tensor_to_uint8_image(x: torch.Tensor) -> np.ndarray:
    x = fat_tensor_to_01(x).squeeze(0).detach().cpu()
    arr = x.permute(1, 2, 0).numpy()
    return np.rint(arr * 255.0).clip(0, 255).astype(np.uint8)


def crop_common(sr: torch.Tensor, gt: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    h = min(sr.shape[-2], gt.shape[-2])
    w = min(sr.shape[-1], gt.shape[-1])
    return sr[..., :h, :w], gt[..., :h, :w]


def pad_lq_for_fat(x: torch.Tensor, window_multiple: int = 12) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """Pad LQ input for FAT window partition, same as train_fat.py validation."""

    _, _, h, w = x.shape
    pad_h = (window_multiple - h % window_multiple) % window_multiple
    pad_w = (window_multiple - w % window_multiple) % window_multiple
    if pad_h == 0 and pad_w == 0:
        return x, (0, 0)
    pad_mode = "reflect" if h > 1 and w > 1 else "replicate"
    return F.pad(x, (0, pad_w, 0, pad_h), mode=pad_mode), (pad_h, pad_w)


def rgb_to_y_basic_sr(x: torch.Tensor) -> torch.Tensor:
    """RGB [0, 1] -> Y [0, 1], matching the FAT training script."""

    if x.shape[1] == 1:
        return x
    r = x[:, 0:1]
    g = x[:, 1:2]
    b = x[:, 2:3]
    return 0.257 * r + 0.504 * g + 0.098 * b + 16.0 / 255.0


def calculate_psnr_y(sr: torch.Tensor, gt: torch.Tensor, crop_border: int) -> float:
    sr = fat_tensor_to_01(sr)
    gt = fat_tensor_to_01(gt)
    sr, gt = crop_common(sr, gt)
    if crop_border > 0:
        sr = sr[:, :, crop_border:-crop_border, crop_border:-crop_border]
        gt = gt[:, :, crop_border:-crop_border, crop_border:-crop_border]
    sr_y = rgb_to_y_basic_sr(sr)
    gt_y = rgb_to_y_basic_sr(gt)
    mse = torch.mean((sr_y - gt_y) ** 2)
    if mse <= 0:
        return float("inf")
    return float((-10.0 * torch.log10(mse)).item())


def gaussian_window(window_size: int, sigma: float, channels: int, device, dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window_2d = (g[:, None] @ g[None, :]).view(1, 1, window_size, window_size)
    return window_2d.repeat(channels, 1, 1, 1)


def calculate_ssim_y(sr: torch.Tensor, gt: torch.Tensor, crop_border: int) -> float:
    sr = fat_tensor_to_01(sr)
    gt = fat_tensor_to_01(gt)
    sr, gt = crop_common(sr, gt)
    if crop_border > 0:
        sr = sr[:, :, crop_border:-crop_border, crop_border:-crop_border]
        gt = gt[:, :, crop_border:-crop_border, crop_border:-crop_border]
    sr = rgb_to_y_basic_sr(sr)
    gt = rgb_to_y_basic_sr(gt)
    if sr.shape[-2] < 11 or sr.shape[-1] < 11:
        return float("nan")

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    window = gaussian_window(11, 1.5, sr.shape[1], sr.device, sr.dtype)
    mu1 = F.conv2d(sr, window, padding=0, groups=sr.shape[1])
    mu2 = F.conv2d(gt, window, padding=0, groups=gt.shape[1])
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2
    sigma1_sq = F.conv2d(sr * sr, window, padding=0, groups=sr.shape[1]) - mu1_sq
    sigma2_sq = F.conv2d(gt * gt, window, padding=0, groups=gt.shape[1]) - mu2_sq
    sigma12 = F.conv2d(sr * gt, window, padding=0, groups=sr.shape[1]) - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return float(ssim_map.mean().item())


def extract_state_dict(ckpt) -> Dict[str, torch.Tensor]:
    if isinstance(ckpt, dict):
        for key in ("params_ema", "params", "model", "state_dict"):
            if key in ckpt and isinstance(ckpt[key], dict):
                return ckpt[key]
        return ckpt
    raise TypeError(f"Unsupported checkpoint type: {type(ckpt)}")


def strip_module_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if state_dict and all(k.startswith("module.") for k in state_dict):
        return {k[len("module.") :]: v for k, v in state_dict.items()}
    return state_dict


def load_fat_model(args, device: torch.device) -> torch.nn.Module:
    FAT = import_fat_class(args.code_dir)
    model = FAT().to(device)
    ckpt = torch.load(args.model_path, map_location=device)
    state_dict = strip_module_prefix(extract_state_dict(ckpt))
    model.load_state_dict(state_dict, strict=not args.non_strict)
    model.eval()
    return model


def write_summary(save_dir: Path, args, mean_psnr: float, mean_ssim: float, rows) -> None:
    text = [
        "FAT Y-channel test summary",
        f"model_path: {args.model_path}",
        f"test_dir: {args.test_dir}",
        f"save_dir: {args.save_dir}",
        f"num_images: {len(rows)}",
        f"crop_border: {args.crop_border}",
        f"mean_psnr_y: {mean_psnr:.4f}",
        f"mean_ssim_y: {mean_ssim:.6f}",
    ]
    (save_dir / "summary.txt").write_text("\n".join(text) + "\n", encoding="utf-8")


@torch.no_grad()
def test(args) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    save_dir = Path(args.save_dir)
    sr_dir = save_dir / "SR"
    save_dir.mkdir(parents=True, exist_ok=True)
    if args.save_images:
        sr_dir.mkdir(parents=True, exist_ok=True)

    model = load_fat_model(args, device)
    pairs = list_paired_images(args.test_dir)

    rows = []
    psnr_values = []
    ssim_values = []
    for lq_path, gt_path, name in tqdm(pairs, desc="Testing FAT"):
        lq_img = Image.open(lq_path).convert("RGB")
        gt_img = Image.open(gt_path).convert("RGB")
        lq = pil_to_fat_tensor(lq_img, device)
        gt = pil_to_fat_tensor(gt_img, device)

        lq_pad, _ = pad_lq_for_fat(lq, window_multiple=args.window_multiple)
        sr = model(lq_pad)
        sr = sr[..., : gt.shape[-2], : gt.shape[-1]]
        sr, gt = crop_common(sr, gt)

        psnr_y = calculate_psnr_y(sr, gt, args.crop_border)
        ssim_y = calculate_ssim_y(sr, gt, args.crop_border)
        psnr_values.append(psnr_y)
        ssim_values.append(ssim_y)

        if args.save_images:
            Image.fromarray(tensor_to_uint8_image(sr)).save(sr_dir / name)

        rows.append({"name": name, "psnr_y": psnr_y, "ssim_y": ssim_y})

    mean_psnr = float(np.mean(psnr_values))
    mean_ssim = float(np.mean(ssim_values))

    csv_path = save_dir / "per_image_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["name", "psnr_y", "ssim_y"])
        writer.writeheader()
        writer.writerows(rows)

    write_summary(save_dir, args, mean_psnr, mean_ssim, rows)
    print(f"Mean PSNR_Y: {mean_psnr:.4f}")
    print(f"Mean SSIM_Y: {mean_ssim:.6f}")
    print(f"Saved SR images: {sr_dir if args.save_images else 'disabled'}")
    print(f"Saved metrics: {csv_path}")
    print(f"Saved summary: {save_dir / 'summary.txt'}")


def parse_args():
    parser = argparse.ArgumentParser(description="Test FAT checkpoint and report Y-channel PSNR/SSIM.")
    script_dir = Path(__file__).resolve().parent
    parser.add_argument("--model_path", type=str, default=str(script_dir / "best.pth"))
    parser.add_argument("--test_dir", type=str, required=True, help="Folder with HR/LQ or GT/LR.")
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--code_dir", type=str, default=str(script_dir), help="FAT project root or folder containing FAT.py.")
    parser.add_argument("--crop_border", type=int, default=4)
    parser.add_argument("--window_multiple", type=int, default=12, help="Pad LQ to a multiple of FAT's largest window size.")
    parser.add_argument("--save_images", action="store_true", default=True)
    parser.add_argument("--no_save_images", dest="save_images", action="store_false")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--non_strict", action="store_true", help="Load checkpoint with strict=False.")
    return parser.parse_args()


if __name__ == "__main__":
    test(parse_args())
