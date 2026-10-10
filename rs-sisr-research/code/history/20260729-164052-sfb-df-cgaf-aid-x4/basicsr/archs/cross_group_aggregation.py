from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Integral

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class FixedHaarDirectionalEnergy(nn.Module):
    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        if eps <= 0:
            raise ValueError(f"eps must be positive, but got {eps}.")
        self.eps = float(eps)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4:
            raise ValueError(f"x must have shape [B,C,H,W], but got rank {x.ndim}.")
        if x.shape[-2] < 1 or x.shape[-1] < 1:
            raise ValueError(f"H and W must be positive, but got {tuple(x.shape[-2:])}.")

        with torch.autocast(device_type=x.device.type, enabled=False):
            feature = x.float()
            pad_h = feature.shape[-2] % 2
            pad_w = feature.shape[-1] % 2
            if pad_h or pad_w:
                feature = F.pad(feature, (0, pad_w, 0, pad_h), mode="replicate")
            a = feature[..., 0::2, 0::2]
            b = feature[..., 0::2, 1::2]
            c = feature[..., 1::2, 0::2]
            d = feature[..., 1::2, 1::2]
            ll = (a + b + c + d) * 0.5
            lh = (-a + b - c + d) * 0.5
            hl = (-a - b + c + d) * 0.5
            hh = (a - b - c + d) * 0.5
            energies = torch.stack(
                [band.square().mean(dim=(-2, -1)) for band in (ll, lh, hl, hh)], dim=1
            )
            ratio = energies[:, 1:].sum(dim=1) / (energies[:, 0] + self.eps)
            return torch.cat((torch.log1p(energies), torch.log1p(ratio).unsqueeze(1)), dim=1)


class DirectionalFrequencyCrossGroupAggregation(nn.Module):
    VALID_GATES = {"uniform", "channel", "dwt"}

    def __init__(
        self,
        dim: int,
        gate_type: str = "dwt",
        reduction: int = 8,
        gate_groups: int = 6,
        residual_scale_init: float = 1e-3,
    ) -> None:
        super().__init__()
        if gate_type not in self.VALID_GATES:
            raise ValueError(
                f"gate_type must be one of {sorted(self.VALID_GATES)}, but got {gate_type!r}."
            )
        for name, value in (("dim", dim), ("reduction", reduction), ("gate_groups", gate_groups)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, but got {value!r}.")
        dim = int(dim)
        reduction = int(reduction)
        gate_groups = int(gate_groups)
        if dim % gate_groups != 0:
            raise ValueError(f"dim={dim} must be divisible by gate_groups={gate_groups}.")

        self.dim = dim
        self.gate_type = gate_type
        self.gate_groups = gate_groups
        self.hidden_dim = max(dim // reduction, 1)
        self.group_width = dim // gate_groups
        self.output_projection = nn.Conv2d(dim, dim, 1)
        self.gamma = nn.Parameter(torch.tensor(float(residual_scale_init)))

        if gate_type == "uniform":
            self.descriptor_projection = None
            self.descriptor_norm = None
            self.gate_mlp = None
            self.haar = None
        else:
            descriptor_dim = 5 * self.hidden_dim
            self.descriptor_projection = nn.Conv2d(dim, self.hidden_dim, 1)
            self.descriptor_norm = nn.LayerNorm(descriptor_dim)
            self.gate_mlp = nn.Sequential(
                nn.Linear(descriptor_dim, self.hidden_dim),
                nn.GELU(),
                nn.Linear(self.hidden_dim, gate_groups),
            )
            nn.init.zeros_(self.gate_mlp[-1].weight)
            nn.init.zeros_(self.gate_mlp[-1].bias)
            self.haar = FixedHaarDirectionalEnergy() if gate_type == "dwt" else None

    def _validate_residuals(self, residuals: Sequence[Tensor], x_size: tuple[int, int]) -> None:
        if len(residuals) != 3:
            raise ValueError(f"residuals must contain exactly 3 tensors, but got {len(residuals)}.")
        h, w = x_size
        reference = residuals[0]
        expected = (reference.shape[0], h * w, self.dim)
        if tuple(reference.shape) != expected:
            raise ValueError(f"residuals[0] must have shape {expected}, but got {tuple(reference.shape)}.")
        for index, residual in enumerate(residuals):
            if residual.shape != reference.shape:
                raise ValueError(
                    f"residuals[{index}] must match residuals[0] shape {tuple(reference.shape)}, "
                    f"but got {tuple(residual.shape)}."
                )
            if residual.dtype != reference.dtype:
                raise ValueError(
                    f"residuals[{index}] must match residuals[0] dtype {reference.dtype}, "
                    f"but got {residual.dtype}."
                )
            if residual.device != reference.device:
                raise ValueError(
                    f"residuals[{index}] must match residuals[0] device {reference.device}, "
                    f"but got {residual.device}."
                )

    def _validate_forward(
        self, stage_output: Tensor, residuals: Sequence[Tensor], x_size: tuple[int, int]
    ) -> None:
        self._validate_residuals(residuals, x_size)
        reference = residuals[0]
        if (
            stage_output.shape != reference.shape
            or stage_output.dtype != reference.dtype
            or stage_output.device != reference.device
        ):
            raise ValueError(
                "stage_output must match residuals[0] shape, dtype, and device; "
                f"got {tuple(stage_output.shape)}, {stage_output.dtype}, {stage_output.device} versus "
                f"{tuple(reference.shape)}, {reference.dtype}, {reference.device}."
            )

    @staticmethod
    def _tokens_to_map(x: Tensor, x_size: tuple[int, int]) -> Tensor:
        h, w = x_size
        return x.transpose(1, 2).reshape(x.shape[0], x.shape[2], h, w).contiguous()

    @staticmethod
    def _map_to_tokens(x: Tensor) -> Tensor:
        return x.flatten(2).transpose(1, 2).contiguous()

    @staticmethod
    def _channel_statistics(x: Tensor) -> Tensor:
        value = x.float()
        mean = value.mean(dim=(-2, -1))
        spatial_normalizer = math.sqrt(value.shape[-2] * value.shape[-1])
        centered = value - mean.unsqueeze(-1).unsqueeze(-1)
        std = torch.linalg.vector_norm(centered, dim=(-2, -1)) / spatial_normalizer
        absolute = value.abs()
        absolute_mean = absolute.mean(dim=(-2, -1))
        rms = torch.linalg.vector_norm(value, dim=(-2, -1)) / spatial_normalizer
        maximum = absolute.amax(dim=(-2, -1))
        return torch.stack((mean, std, absolute_mean, rms, maximum), dim=1)

    def routing_weights(
        self, residuals: Sequence[Tensor], x_size: tuple[int, int]
    ) -> Tensor:
        self._validate_residuals(residuals, x_size)
        batch = residuals[0].shape[0]
        if self.gate_type == "uniform":
            return residuals[0].new_full((batch, 3, self.gate_groups), 1 / 3)

        logits = []
        for residual in residuals:
            projected = self.descriptor_projection(self._tokens_to_map(residual, x_size))
            descriptor = (
                self.haar(projected)
                if self.gate_type == "dwt"
                else self._channel_statistics(projected)
            )
            normalized = self.descriptor_norm(descriptor.flatten(1))
            logits.append(self.gate_mlp(normalized))
        return torch.stack(logits, dim=1).softmax(dim=1)

    def forward(
        self, stage_output: Tensor, residuals: Sequence[Tensor], x_size: tuple[int, int]
    ) -> Tensor:
        self._validate_forward(stage_output, residuals, x_size)
        weights = self.routing_weights(residuals, x_size)
        weights = weights.repeat_interleave(self.group_width, dim=2).unsqueeze(-1).unsqueeze(-1)
        maps = torch.stack([self._tokens_to_map(residual, x_size) for residual in residuals], dim=1)
        fused = (maps * weights.to(dtype=maps.dtype)).sum(dim=1)
        correction = self._map_to_tokens(self.output_projection(fused))
        return stage_output + self.gamma.to(dtype=stage_output.dtype) * correction


__all__ = ["DirectionalFrequencyCrossGroupAggregation", "FixedHaarDirectionalEnergy"]
