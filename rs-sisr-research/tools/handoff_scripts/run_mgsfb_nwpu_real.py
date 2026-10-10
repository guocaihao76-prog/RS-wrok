"""Reproducible MG-SFB x4 inference on unpaired NWPU-RESISC45 LR images.

This script intentionally loads the checkpoint with ``strict=True`` and writes
one PNG per input image using the original filename.  It does not calculate
full-reference metrics because this experiment has no paired HR reference.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor, to_pil_image


def build_model(repo_root: Path, scale: int) -> torch.nn.Module:
    sys.path.insert(0, str(repo_root))
    from basicsr.archs.efmsr_arch import EFMSR

    return EFMSR(
        upscale=scale,
        img_size=64,
        img_range=1.0,
        in_chans=3,
        embed_dim=180,
        depths=(4, 4, 4, 6, 6, 6),
        all_mepa=True,
        all_mepa_group_tail="mepa_guided_sfb",
        mepa_sfb_num_channel_groups=6,
        mepa_sfb_guidance_mode="full",
        mepa_sfb_detach_guidance=False,
        resi_connection="1conv",
        upsampler="pixel_shuffle",
        window_size=16,
        num_heads=(6, 6, 6, 6, 6, 6),
        num_topk=(1024, 1024, 256, 256, 128, 128, 64, 64, 64, 32, 32, 32, 16, 16, 16),
        mlp_ratio=2.0,
        conv_ffn_kernel_size=7,
        compress_ratio=12,
        squeeze_factor=30,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    device = torch.device(args.device)
    model = build_model(args.repo.resolve(), args.scale)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state_dict = checkpoint.get("params_ema", checkpoint.get("params"))
    if state_dict is None:
        raise KeyError("Checkpoint contains neither 'params_ema' nor 'params'.")
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()

    input_paths = sorted(
        path for path in args.input_dir.iterdir() if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if not input_paths:
        raise FileNotFoundError(f"No images found in {args.input_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        for index, input_path in enumerate(input_paths, start=1):
            output_path = args.output_dir / f"{input_path.stem}.png"
            if output_path.exists() and not args.overwrite:
                print(f"[{index}/{len(input_paths)}] skip {output_path.name}")
                continue
            with Image.open(input_path) as image:
                image = image.convert("RGB")
                tensor = pil_to_tensor(image).unsqueeze(0).float().div_(255.0).to(device)
            output = model(tensor).clamp_(0.0, 1.0)[0].cpu()
            expected_size = (tensor.shape[-1] * args.scale, tensor.shape[-2] * args.scale)
            actual_size = (output.shape[-1], output.shape[-2])
            if actual_size != expected_size:
                raise RuntimeError(f"Unexpected output size for {input_path.name}: {actual_size} != {expected_size}")
            to_pil_image(output).save(output_path)
            print(f"[{index}/{len(input_paths)}] wrote {output_path.name}")


if __name__ == "__main__":
    main()
