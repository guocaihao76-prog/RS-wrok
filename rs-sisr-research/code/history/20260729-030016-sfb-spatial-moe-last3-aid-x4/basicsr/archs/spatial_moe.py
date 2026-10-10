"""Lightweight spatial routing logits for EFMSRv2 mixture-of-experts blocks."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class SpatialMoERouter(nn.Module):
    """Generate per-pixel logits for the three fixed multi-scale experts."""

    def __init__(self, dim: int, num_experts: int = 3, reduction: int = 8):
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be positive, but got {dim}.")
        if reduction <= 0:
            raise ValueError(f"reduction must be positive, but got {reduction}.")
        if dim < reduction:
            raise ValueError(f"dim must be at least reduction={reduction}, but got {dim}.")
        if num_experts != 3:
            raise ValueError(f"SpatialMoERouter requires exactly 3 experts, but got {num_experts}.")

        hidden_dim = dim // reduction
        self.dim = dim
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim

        self.projection = nn.Sequential(
            nn.Conv2d(dim, hidden_dim, 1, 1, 0),
            nn.GELU(),
        )
        self.native_branch = self._make_depthwise_branch(hidden_dim, kernel_size=3)
        self.half_branch = self._make_depthwise_branch(hidden_dim, kernel_size=7)
        self.quarter_branch = self._make_depthwise_branch(hidden_dim, kernel_size=5)
        self.eighth_branch = self._make_depthwise_branch(hidden_dim, kernel_size=3)
        self.fusion = nn.Conv2d(hidden_dim * 4, num_experts, 1, 1, 0)

    @staticmethod
    def _make_depthwise_branch(channels: int, kernel_size: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size,
                stride=1,
                padding=kernel_size // 2,
                groups=channels,
            ),
            nn.GELU(),
        )

    @staticmethod
    def _pooled_branch(x: Tensor, scale: int, branch: nn.Module) -> Tensor:
        height, width = x.shape[-2:]
        pooled_size = (max(1, height // scale), max(1, width // scale))
        pooled = F.adaptive_max_pool2d(x, pooled_size)
        pooled = branch(pooled)
        return F.interpolate(pooled, size=(height, width), mode="bilinear", align_corners=False)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected x with shape [B,C,H,W], but got rank {x.ndim}.")
        if x.shape[1] != self.dim:
            raise ValueError(f"Expected {self.dim} input channels, but got {x.shape[1]}.")

        projected = self.projection(x)
        native = self.native_branch(projected)
        half = self._pooled_branch(projected, 2, self.half_branch)
        quarter = self._pooled_branch(projected, 4, self.quarter_branch)
        eighth = self._pooled_branch(projected, 8, self.eighth_branch)
        return self.fusion(torch.cat((native, half, quarter, eighth), dim=1))


__all__ = ["SpatialMoERouter"]
