"""Planning-only structural prototype for C02.

This file is isolated from the target repository. It checks the proposed
tensor contract and profiles a standard-operator implementation; it is not
the confirmatory implementation and its measurements cannot enter the paper.
"""

from __future__ import annotations

import json
import math
import platform
import statistics
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class PartialLargeKernelMixer(nn.Module):
    def __init__(self, channels: int = 64, partial_ratio: float = 0.25, kernel_size: int = 17):
        super().__init__()
        partial_channels = int(channels * partial_ratio)
        if partial_channels <= 0 or partial_channels >= channels:
            raise ValueError("partial_ratio must select between 1 and channels-1 channels")
        if kernel_size % 2 != 1:
            raise ValueError("kernel_size must be odd")
        self.partial_channels = partial_channels
        self.large_kernel = nn.Conv2d(
            partial_channels,
            partial_channels,
            kernel_size,
            padding=kernel_size // 2,
            groups=partial_channels,
            bias=True,
        )

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        partial = feature[:, : self.partial_channels]
        bypass = feature[:, self.partial_channels :]
        return torch.cat((self.large_kernel(partial), bypass), dim=1)


class DetailStateBlock(nn.Module):
    def __init__(
        self,
        channels: int = 64,
        state_channels: int = 16,
        partial_ratio: float = 0.25,
        kernel_size: int = 17,
        use_detail_state: bool = True,
    ):
        super().__init__()
        if state_channels != int(channels * partial_ratio):
            raise ValueError("state_channels must equal int(channels * partial_ratio)")
        self.state_channels = state_channels
        self.use_detail_state = use_detail_state
        self.large_kernel = PartialLargeKernelMixer(channels, partial_ratio, kernel_size)
        self.local_mixer = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, 1, 1),
        )
        self.channel_mixer = nn.Sequential(
            nn.Conv2d(channels, channels * 2, 1),
            nn.GELU(),
            nn.Conv2d(channels * 2, channels, 1),
        )
        if use_detail_state:
            self.detail_filter = nn.Conv2d(
                state_channels, state_channels, 3, 1, 1, groups=state_channels, bias=False
            )
            self.state_to_feature = nn.Conv2d(state_channels, channels, 1)
            self.alpha = nn.Parameter(torch.full((1, state_channels, 1, 1), -2.0))
            self.beta = nn.Parameter(torch.full((1, state_channels, 1, 1), 1.0))
        self.feature_scale = nn.Parameter(torch.full((1, channels, 1, 1), 1e-2))

    def forward(
        self, feature: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mixed = self.local_mixer(self.large_kernel(feature))
        mixed = mixed + self.channel_mixer(mixed)
        if self.use_detail_state:
            partial = feature[:, : self.state_channels]
            highpass = self.detail_filter(partial) - F.avg_pool2d(partial, 3, 1, 1)
            next_state = torch.sigmoid(self.beta) * state + torch.sigmoid(self.alpha) * highpass
            mixed = mixed + self.state_to_feature(next_state)
        else:
            next_state = state
        next_feature = feature + self.feature_scale * mixed
        return next_feature, next_state


class DetailStatePLKSR(nn.Module):
    def __init__(
        self,
        upscale: int = 4,
        in_chans: int = 3,
        channels: int = 64,
        num_blocks: int = 16,
        state_channels: int = 16,
        partial_ratio: float = 0.25,
        kernel_size: int = 17,
        use_detail_state: bool = True,
    ):
        super().__init__()
        if upscale != 4:
            raise ValueError("This candidate is fixed to x4")
        self.upscale = upscale
        self.state_channels = state_channels
        self.stem = nn.Conv2d(in_chans, channels, 3, 1, 1)
        self.blocks = nn.ModuleList(
            [
                DetailStateBlock(
                    channels=channels,
                    state_channels=state_channels,
                    partial_ratio=partial_ratio,
                    kernel_size=kernel_size,
                    use_detail_state=use_detail_state,
                )
                for _ in range(num_blocks)
            ]
        )
        self.body_tail = nn.Conv2d(channels, channels, 3, 1, 1)
        self.reconstruction = nn.Sequential(
            nn.Conv2d(channels, in_chans * upscale * upscale, 3, 1, 1),
            nn.PixelShuffle(upscale),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        shallow = self.stem(image)
        feature = shallow
        state = torch.zeros(
            image.shape[0],
            self.state_channels,
            image.shape[2],
            image.shape[3],
            dtype=image.dtype,
            device=image.device,
        )
        for block in self.blocks:
            feature, state = block(feature, state)
        residual = self.reconstruction(self.body_tail(feature) + shallow)
        base = F.interpolate(image, scale_factor=4, mode="bicubic", align_corners=False)
        return residual + base


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    index = math.ceil(probability * len(ordered)) - 1
    return ordered[max(0, min(index, len(ordered) - 1))]


def check_and_profile(
    model: nn.Module, device: torch.device, train_input: torch.Tensor, profile_input: torch.Tensor
) -> dict:
    model.train()
    local_train_input = train_input.detach().clone().requires_grad_(True)
    train_output = model(local_train_input)
    shape_ok = tuple(train_output.shape) == (1, 3, 192, 192)
    loss = train_output.abs().mean()
    loss.backward()
    finite_gradients = all(
        parameter.grad is None or torch.isfinite(parameter.grad).all().item()
        for parameter in model.parameters()
    )

    model.eval()
    warmup = 10
    repeat = 50
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        for _ in range(warmup):
            model(profile_input)
        if device.type == "cuda":
            torch.cuda.synchronize()
        samples_ms = []
        for _ in range(repeat):
            if device.type == "cuda":
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                model(profile_input)
                end.record()
                torch.cuda.synchronize()
                samples_ms.append(float(start.elapsed_time(end)))
            else:
                start_time = time.perf_counter()
                model(profile_input)
                samples_ms.append((time.perf_counter() - start_time) * 1000.0)

    params = sum(parameter.numel() for parameter in model.parameters())
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else None
    )
    return {
        "shape_ok": shape_ok,
        "finite_gradients": finite_gradients,
        "params": params,
        "params_m": params / 1e6,
        "median_latency_ms": statistics.median(samples_ms),
        "p95_latency_ms": percentile(samples_ms, 0.95),
        "throughput_images_per_s": 1000.0 / statistics.median(samples_ms),
        "peak_vram_mb": peak_vram_mb,
        "warmup": warmup,
        "repeat": repeat,
    }


def main() -> int:
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_input = torch.randn(1, 3, 48, 48, device=device)
    profile_input = torch.randn(1, 3, 120, 120, device=device)
    torch.manual_seed(42)
    matched_baseline = DetailStatePLKSR(use_detail_state=False).to(device)
    torch.manual_seed(42)
    candidate = DetailStatePLKSR(use_detail_state=True).to(device)
    baseline_result = check_and_profile(matched_baseline, device, train_input, profile_input)
    candidate_result = check_and_profile(candidate, device, train_input, profile_input)

    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    result = {
        "evidence_class": "exploratory_planning_only",
        "seed": 42,
        "prototype": "C02 matched PLK baseline versus recurrent detail-state candidate",
        "single_changed_factor": "use_detail_state false -> true",
        "fixed_structure": "64ch/16blocks/state16/partial0.25/kernel17/bicubic-residual",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "device": str(device),
        "gpu": gpu_name,
        "dtype": "float32",
        "train_check_input": [1, 3, 48, 48],
        "train_check_output": [1, 3, 192, 192],
        "profile_input": [1, 3, 120, 120],
        "matched_baseline": baseline_result,
        "candidate": candidate_result,
        "candidate_minus_baseline": {
            "params": candidate_result["params"] - baseline_result["params"],
            "params_pct": (
                candidate_result["params"] / baseline_result["params"] - 1.0
            )
            * 100.0,
            "median_latency_ms": (
                candidate_result["median_latency_ms"] - baseline_result["median_latency_ms"]
            ),
            "median_latency_pct": (
                candidate_result["median_latency_ms"] / baseline_result["median_latency_ms"]
                - 1.0
            )
            * 100.0,
            "p95_latency_ms": (
                candidate_result["p95_latency_ms"] - baseline_result["p95_latency_ms"]
            ),
            "peak_vram_mb": (
                candidate_result["peak_vram_mb"] - baseline_result["peak_vram_mb"]
                if device.type == "cuda"
                else None
            ),
        },
        "stop_reason": "structural checks and fixed-repeat profile completed",
        "exit_status": (
            0
            if baseline_result["shape_ok"]
            and baseline_result["finite_gradients"]
            and candidate_result["shape_ok"]
            and candidate_result["finite_gradients"]
            else 2
        ),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result["exit_status"]


if __name__ == "__main__":
    raise SystemExit(main())
