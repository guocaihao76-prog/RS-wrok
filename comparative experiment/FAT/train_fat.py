import os
import argparse
import random
from datetime import datetime
from typing import Dict, Iterable, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from models.FAT import FAT


# =========================
# Reproducibility
# =========================
def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def worker_init_fn(worker_id: int) -> None:
    # BasicSR-style deterministic worker seed derived from global torch seed.
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# =========================
# Dataset aligned to MambaIR PairedImageDataset
# =========================
class SRDataset(Dataset):
    """Paired SR dataset for FAT comparison.

    Supports both directory conventions:
      MambaIR/AID: root/HR + root/LQ
      FAT official: root/GT + root/LR

    Training follows the uploaded MambaIR config:
      gt_size=192, scale=4, random crop, hflip, rotation augmentation.
    Validation loads full images without center crop, like BasicSR validation.
    The model input is padded to window-compatible size during validation.
    """

    def __init__(self, root_dir: str, gt_size: int = 192, scale: int = 4, training: bool = True):
        self.root_dir = root_dir
        self.gt_size = gt_size
        self.scale = scale
        self.lq_size = gt_size // scale
        self.training = training

        self.gt_dir = self._find_dir(root_dir, candidates=("HR", "GT"))
        self.lq_dir = self._find_dir(root_dir, candidates=("LQ", "LR"))

        valid_ext = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
        self.filenames = sorted([
            name for name in os.listdir(self.lq_dir)
            if name.lower().endswith(valid_ext) and os.path.exists(os.path.join(self.gt_dir, name))
        ])
        if not self.filenames:
            raise RuntimeError(
                f"No paired images found. lq_dir={self.lq_dir}, gt_dir={self.gt_dir}. "
                "Expected identical filenames under HR/LQ or GT/LR."
            )

        # FAT original tensor convention: RGB in [-1, 1]
        self.to_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])

    @staticmethod
    def _find_dir(root_dir: str, candidates: Iterable[str]) -> str:
        for name in candidates:
            path = os.path.join(root_dir, name)
            if os.path.isdir(path):
                return path
        raise FileNotFoundError(f"None of {list(candidates)} exists under {root_dir}")

    def __len__(self) -> int:
        return len(self.filenames)

    def _random_crop_pair(self, lq: Image.Image, gt: Image.Image) -> Tuple[Image.Image, Image.Image]:
        lq_w, lq_h = lq.size
        if lq_w < self.lq_size or lq_h < self.lq_size:
            raise ValueError(f"LQ image too small: got {(lq_w, lq_h)}, need at least {self.lq_size}")
        x = random.randint(0, lq_w - self.lq_size)
        y = random.randint(0, lq_h - self.lq_size)
        lq = lq.crop((x, y, x + self.lq_size, y + self.lq_size))
        gt = gt.crop((
            x * self.scale,
            y * self.scale,
            x * self.scale + self.gt_size,
            y * self.scale + self.gt_size,
        ))
        return lq, gt

    @staticmethod
    def _augment_pair(lq: Image.Image, gt: Image.Image) -> Tuple[Image.Image, Image.Image]:
        # BasicSR-style augmentation approximation: hflip + rotation family.
        if random.random() < 0.5:
            lq = lq.transpose(Image.FLIP_LEFT_RIGHT)
            gt = gt.transpose(Image.FLIP_LEFT_RIGHT)
        if random.random() < 0.5:
            lq = lq.transpose(Image.FLIP_TOP_BOTTOM)
            gt = gt.transpose(Image.FLIP_TOP_BOTTOM)
        if random.random() < 0.5:
            lq = lq.transpose(Image.TRANSPOSE)
            gt = gt.transpose(Image.TRANSPOSE)
        return lq, gt

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        name = self.filenames[idx]
        lq = Image.open(os.path.join(self.lq_dir, name)).convert("RGB")
        gt = Image.open(os.path.join(self.gt_dir, name)).convert("RGB")

        if self.training:
            lq, gt = self._random_crop_pair(lq, gt)
            lq, gt = self._augment_pair(lq, gt)
        else:
            # Full-image validation, no resize, no crop. If dimensions differ slightly,
            # metric code crops to the common valid area after inference.
            pass

        return {
            "LR_img": self.to_tensor(lq),
            "HR_img": self.to_tensor(gt),
            "name": name,
        }


# =========================
# Metrics aligned to MambaIR validation
# =========================
def denorm_to_01(x: torch.Tensor) -> torch.Tensor:
    return ((x + 1.0) / 2.0).clamp(0.0, 1.0)


def tensor_rgb_to_y(img: torch.Tensor) -> torch.Tensor:
    """RGB [0,1] -> Y [0,1], BasicSR-compatible convention."""
    if img.shape[1] == 3:
        r = img[:, 0:1]
        g = img[:, 1:2]
        b = img[:, 2:3]
        return 0.257 * r + 0.504 * g + 0.098 * b + 16.0 / 255.0
    return img


def crop_common(sr: torch.Tensor, hr: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    h = min(sr.shape[-2], hr.shape[-2])
    w = min(sr.shape[-1], hr.shape[-1])
    return sr[..., :h, :w], hr[..., :h, :w]


def calculate_psnr_y(sr: torch.Tensor, hr: torch.Tensor, crop_border: int = 4) -> float:
    sr = denorm_to_01(sr)
    hr = denorm_to_01(hr)
    sr, hr = crop_common(sr, hr)
    if crop_border > 0:
        sr = sr[:, :, crop_border:-crop_border, crop_border:-crop_border]
        hr = hr[:, :, crop_border:-crop_border, crop_border:-crop_border]
    sr_y = tensor_rgb_to_y(sr)
    hr_y = tensor_rgb_to_y(hr)
    mse = torch.mean((sr_y - hr_y) ** 2, dim=(1, 2, 3))
    psnr = -10.0 * torch.log10(mse + 1e-10)
    return float(psnr.mean().item())


def _gaussian_window(window_size: int, sigma: float, channels: int, device, dtype):
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window_2d = (g[:, None] @ g[None, :]).view(1, 1, window_size, window_size)
    return window_2d.repeat(channels, 1, 1, 1)


def calculate_ssim_y(sr: torch.Tensor, hr: torch.Tensor, crop_border: int = 4) -> float:
    sr = denorm_to_01(sr)
    hr = denorm_to_01(hr)
    sr, hr = crop_common(sr, hr)
    if crop_border > 0:
        sr = sr[:, :, crop_border:-crop_border, crop_border:-crop_border]
        hr = hr[:, :, crop_border:-crop_border, crop_border:-crop_border]
    sr = tensor_rgb_to_y(sr)
    hr = tensor_rgb_to_y(hr)

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    window = _gaussian_window(11, 1.5, sr.shape[1], sr.device, sr.dtype)
    padding = 0
    mu1 = F.conv2d(sr, window, padding=padding, groups=sr.shape[1])
    mu2 = F.conv2d(hr, window, padding=padding, groups=hr.shape[1])
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2
    sigma1_sq = F.conv2d(sr * sr, window, padding=padding, groups=sr.shape[1]) - mu1_sq
    sigma2_sq = F.conv2d(hr * hr, window, padding=padding, groups=hr.shape[1]) - mu2_sq
    sigma12 = F.conv2d(sr * hr, window, padding=padding, groups=sr.shape[1]) - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
    return float(ssim_map.mean().item())


def pad_lq_for_fat(x: torch.Tensor, window_multiple: int = 12) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """Pad LQ input for FAT window partition. Default 12 because FAT uses window 6 and MAT window 12."""
    _, _, h, w = x.shape
    pad_h = (window_multiple - h % window_multiple) % window_multiple
    pad_w = (window_multiple - w % window_multiple) % window_multiple
    if pad_h == 0 and pad_w == 0:
        return x, (0, 0)
    # Reflect padding is common for SR inference. Fallback to replicate if image is too small.
    mode = "reflect" if h > 1 and w > 1 else "replicate"
    return F.pad(x, (0, pad_w, 0, pad_h), mode=mode), (pad_h, pad_w)


@torch.no_grad()
def validate(model: nn.Module, val_loader: DataLoader, device: torch.device, scale: int, crop_border: int, window_multiple: int) -> Tuple[float, float]:
    model.eval()
    psnr_values = []
    ssim_values = []
    for batch in tqdm(val_loader, desc="Validation", leave=False):
        lq = batch["LR_img"].to(device, non_blocking=True)
        gt = batch["HR_img"].to(device, non_blocking=True)
        lq_pad, _ = pad_lq_for_fat(lq, window_multiple=window_multiple)
        sr = model(lq_pad)
        # Crop padded SR back to expected GT area.
        sr = sr[..., : gt.shape[-2], : gt.shape[-1]]
        psnr_values.append(calculate_psnr_y(sr, gt, crop_border=crop_border))
        ssim_values.append(calculate_ssim_y(sr, gt, crop_border=crop_border))
    model.train()
    return float(np.mean(psnr_values)), float(np.mean(ssim_values))


# =========================
# IO helpers
# =========================
def write_log(save_dir: str, text: str) -> None:
    print(text)
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, "output.txt"), "a", encoding="utf-8") as f:
        f.write(text + "\n")


def load_checkpoint(path: str, model: nn.Module, optimizer=None, scheduler=None, device="cpu") -> Tuple[int, float, float]:
    ckpt = torch.load(path, map_location=device)
    start_iter = 1
    best_psnr = -1.0
    best_ssim = -1.0
    if isinstance(ckpt, dict) and "model" in ckpt:
        model.load_state_dict(ckpt["model"], strict=True)
        if optimizer is not None and "optimizer" in ckpt and ckpt["optimizer"] is not None:
            optimizer.load_state_dict(ckpt["optimizer"])
        if scheduler is not None and "scheduler" in ckpt and ckpt["scheduler"] is not None:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_iter = int(ckpt.get("iter", ckpt.get("epoch", 0))) + 1
        best_psnr = float(ckpt.get("best_psnr", best_psnr))
        best_ssim = float(ckpt.get("best_ssim", best_ssim))
    else:
        model.load_state_dict(ckpt, strict=True)
    return start_iter, best_psnr, best_ssim


# =========================
# Training: iteration-based, aligned with MambaIR BasicSR config
# =========================
def train(args) -> None:
    set_random_seed(args.manual_seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    os.makedirs(args.save_dir, exist_ok=True)

    train_set = SRDataset(args.data_dir, gt_size=args.gt_size, scale=args.scale, training=True)
    val_set = SRDataset(args.val_dir, gt_size=args.gt_size, scale=args.scale, training=False) if args.val_dir else None

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size_per_gpu,
        shuffle=True,
        num_workers=args.num_worker_per_gpu,
        pin_memory=True,
        drop_last=True,
        worker_init_fn=worker_init_fn,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=args.num_worker_per_gpu,
        pin_memory=True,
        drop_last=False,
    ) if val_set is not None else None

    model = FAT().to(device)
    criterion = nn.L1Loss(reduction="mean").to(device)

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        betas=(args.beta1, args.beta2),
        eps=args.eps,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=args.milestones,
        gamma=args.gamma,
    )

    current_iter = 1
    best_psnr = -1.0
    best_ssim = -1.0
    if args.resume:
        current_iter, best_psnr, best_ssim = load_checkpoint(args.resume, model, optimizer, scheduler, device=device)
        if args.resume_iter > 0:
            current_iter = args.resume_iter + 1
            # If only a plain .pth was loaded, align LR to completed iterations.
            decay_count = sum(1 for m in args.milestones if args.resume_iter >= m)
            lr_now = args.lr * (args.gamma ** decay_count)
            for group in optimizer.param_groups:
                group["lr"] = lr_now
            scheduler.last_epoch = args.resume_iter
        write_log(args.save_dir, f"Resume from {args.resume}, start_iter={current_iter}")
    else:
        write_log(args.save_dir, "Train FAT comparison from scratch.")

    steps_per_epoch = len(train_loader)
    approx_epochs = args.total_iter / max(1, steps_per_epoch)
    write_log(args.save_dir,
              "Config aligned with uploaded MambaIR option: "
              f"scale={args.scale}, manual_seed={args.manual_seed}, gt_size={args.gt_size}, "
              f"batch_size_per_gpu={args.batch_size_per_gpu}, num_worker_per_gpu={args.num_worker_per_gpu}, "
              f"optimizer=Adam, lr={args.lr}, betas=({args.beta1}, {args.beta2}), weight_decay={args.weight_decay}, eps={args.eps}, "
              f"scheduler=MultiStepLR, milestones={args.milestones}, gamma={args.gamma}, total_iter={args.total_iter}, warmup_iter=-1/no warmup, "
              f"loss=L1 only, val_freq={args.val_freq}, save_checkpoint_freq={args.save_checkpoint_freq}, "
              f"metrics=PSNR/SSIM on Y channel, crop_border={args.crop_border}, test_y_channel=True, "
              f"train={args.data_dir}, val={args.val_dir}, steps_per_epoch={steps_per_epoch}, approx_epochs={approx_epochs:.2f}")

    data_iter = iter(train_loader)
    running_losses = []
    pbar = tqdm(total=args.total_iter, initial=current_iter - 1, desc="FAT-MambaIR-aligned training")

    while current_iter <= args.total_iter:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)

        model.train()
        lq = batch["LR_img"].to(device, non_blocking=True)
        gt = batch["HR_img"].to(device, non_blocking=True)

        sr = model(lq)
        loss = criterion(sr, gt)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()

        running_losses.append(float(loss.item()))

        if current_iter % args.print_freq == 0:
            avg_loss = float(np.mean(running_losses)) if running_losses else float(loss.item())
            running_losses.clear()
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            epoch_float = current_iter / max(1, steps_per_epoch)
            write_log(args.save_dir,
                      f"{now} | Iter:{current_iter}/{args.total_iter} | Epoch≈{epoch_float:.2f} | "
                      f"Loss:{avg_loss:.5f} Loss1:{avg_loss:.5f} LR:{optimizer.param_groups[0]['lr']:.8f}")

        if val_loader is not None and current_iter % args.val_freq == 0:
            val_psnr, val_ssim = validate(model, val_loader, device, args.scale, args.crop_border, args.window_multiple)
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            msg = f"{now} | Iter:{current_iter}/{args.total_iter} | Val_PSNR_Y:{val_psnr:.4f} | Val_SSIM_Y:{val_ssim:.6f}"
            if val_psnr > best_psnr:
                best_psnr = val_psnr
                best_ssim = val_ssim
                torch.save(model.state_dict(), os.path.join(args.save_dir, "best.pth"))
                msg += f" | Best_PSNR:{best_psnr:.4f} Best_SSIM:{best_ssim:.6f} [save best.pth]"
            write_log(args.save_dir, msg)

        if current_iter % args.save_checkpoint_freq == 0:
            state = {
                "iter": current_iter,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_psnr": best_psnr,
                "best_ssim": best_ssim,
                "args": vars(args),
            }
            torch.save(state, os.path.join(args.save_dir, f"{current_iter}.state"))
            torch.save(model.state_dict(), os.path.join(args.save_dir, f"{current_iter}.pth"))

        current_iter += 1
        pbar.update(1)
    pbar.close()
    write_log(args.save_dir, "Train Complete.")


def parse_args():
    parser = argparse.ArgumentParser(description="Train FAT with MambaIR-aligned comparison settings.")

    # Paths aligned with uploaded MambaIR config.
    parser.add_argument("--data_dir", type=str, default="/mnt/sdb/train_val_data_20250212_final/AID/train")
    parser.add_argument("--val_dir", type=str, default="/mnt/sdb/train_val_data_20250212_final/AID/val")
    parser.add_argument("--save_dir", type=str, default="./checkpoints/fat_aid_x4_mambair_aligned")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--resume_iter", type=int, default=0, help="Set completed iterations when resuming from a plain .pth.")

    # General / dataset.
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--manual_seed", type=int, default=10)
    parser.add_argument("--gt_size", type=int, default=192)
    parser.add_argument("--batch_size_per_gpu", type=int, default=6)
    parser.add_argument("--val_batch_size", type=int, default=1, help="Validation can be 1 to support full-image inputs safely.")
    parser.add_argument("--num_worker_per_gpu", type=int, default=4)
    parser.add_argument("--no_cuda", action="store_true", default=False)
    parser.add_argument("--window_multiple", type=int, default=12, help="Pad validation LQ to multiple of FAT's largest window size.")

    # Optimizer / scheduler exactly from MambaIR YAML.
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.99)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--milestones", type=int, nargs="*", default=[230000, 320000, 380000, 400000])
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--total_iter", type=int, default=600000)

    # Validation / logging exactly from MambaIR YAML where applicable.
    parser.add_argument("--crop_border", type=int, default=4)
    parser.add_argument("--val_freq", type=int, default=5000)
    parser.add_argument("--save_checkpoint_freq", type=int, default=5000)
    parser.add_argument("--print_freq", type=int, default=200)

    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
