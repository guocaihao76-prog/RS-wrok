"""Spatial-frequency group-tail blocks for EFMSRv2."""

import torch
from torch import Tensor, nn


def aggregate_mepa_guidance(stats: Tensor, eps: float = 1e-8) -> Tensor:
    """Aggregate per-block MEPA statistics into fixed-width group guidance."""

    if stats.ndim != 3 or stats.shape[-1] != 6:
        raise ValueError(
            f"stats must have shape [B,D,6], but got {tuple(stats.shape)}."
        )
    mean = stats.mean(dim=1)
    variance = (stats - mean[:, None]).square().mean(dim=1)
    return torch.cat((mean, torch.sqrt(variance + eps)), dim=1)


class SpatialResidualBranch(nn.Module):
    """Preserve local edges and structures with a two-convolution residual."""

    def __init__(self, dim: int):
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be positive, but got {dim}.")
        self.body = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(dim, dim, 3, 1, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.body(x) + x


class FourierUnit(nn.Module):
    """Mix real and imaginary frequency features and restore the input shape."""

    def __init__(self, dim: int, fft_norm: str = "ortho"):
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be positive, but got {dim}.")
        self.frequency_mixer = nn.Conv2d(dim * 2, dim * 2, 1, 1, 0)
        self.activation = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        self.fft_norm = fft_norm

    def forward(self, x: Tensor) -> Tensor:
        input_dtype = x.dtype
        fft_input = x.float() if input_dtype in (torch.float16, torch.bfloat16) else x

        with torch.autocast(device_type=x.device.type, enabled=False):
            transformed = torch.fft.rfft2(fft_input, dim=(-2, -1), norm=self.fft_norm)
            packed = torch.stack((transformed.real, transformed.imag), dim=2)
            packed = packed.reshape(x.shape[0], x.shape[1] * 2, x.shape[2], transformed.shape[-1])
            packed = self.activation(self.frequency_mixer(packed))
            unpacked = packed.reshape(x.shape[0], x.shape[1], 2, x.shape[2], transformed.shape[-1])
            complex_features = torch.complex(unpacked[:, :, 0], unpacked[:, :, 1])
            output = torch.fft.irfft2(
                complex_features,
                s=x.shape[-2:],
                dim=(-2, -1),
                norm=self.fft_norm,
            )

        return output.to(dtype=input_dtype)


class SpectralTransform(nn.Module):
    """Apply a reduced-width Fourier residual and restore the original width."""

    def __init__(self, dim: int):
        super().__init__()
        if dim <= 0 or dim % 2 != 0:
            raise ValueError(f"dim must be a positive even integer, but got {dim}.")
        reduced_dim = dim // 2
        self.pre = nn.Sequential(
            nn.Conv2d(dim, reduced_dim, 1, 1, 0),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
        )
        self.fourier = FourierUnit(reduced_dim)
        self.post = nn.Conv2d(reduced_dim, dim, 1, 1, 0)

    def forward(self, x: Tensor) -> Tensor:
        reduced = self.pre(x)
        return self.post(reduced + self.fourier(reduced))


class SpatialFrequencyBlock(nn.Module):
    """Fuse local spatial detail with image-wide frequency information."""

    def __init__(self, dim: int):
        super().__init__()
        if dim <= 0 or dim % 2 != 0:
            raise ValueError(f"dim must be a positive even integer, but got {dim}.")
        self.spatial = SpatialResidualBranch(dim)
        self.spectral = SpectralTransform(dim)
        self.fusion = nn.Conv2d(dim * 2, dim, 1, 1, 0)

    def forward(self, x: Tensor) -> Tensor:
        spatial = self.spatial(x)
        spectral = self.spectral(x)
        return self.fusion(torch.cat((spatial, spectral), dim=1))


class MEPAGuidanceController(nn.Module):
    """Convert group residuals and MEPA statistics into branch gains."""

    def __init__(
        self,
        dim: int,
        num_channel_groups: int = 6,
        reduction: int = 8,
        guidance_mode: str = "full",
        detach_guidance: bool = False,
    ):
        super().__init__()
        if dim <= 0 or num_channel_groups <= 0 or dim % num_channel_groups:
            raise ValueError("num_channel_groups must be positive and divide dim.")
        if reduction <= 0:
            raise ValueError("reduction must be positive.")
        if guidance_mode not in {"gate", "contribution", "full"}:
            raise ValueError(f"Unknown guidance_mode: {guidance_mode!r}.")

        hidden = max(dim // reduction, 1)
        self.dim = dim
        self.num_channel_groups = num_channel_groups
        self.guidance_mode = guidance_mode
        self.detach_guidance = detach_guidance
        self.residual_projection = nn.Linear(dim, hidden)
        self.expert_projection = nn.Linear(12, hidden)
        self.activation = nn.GELU()
        self.output = nn.Linear(hidden, 2 * num_channel_groups)
        self.output._mepa_guidance_identity_output = True
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(
        self, group_residual: Tensor, expert_descriptor: Tensor
    ) -> tuple[Tensor, Tensor]:
        residual_descriptor = group_residual.abs().mean(dim=(-2, -1))
        if self.detach_guidance:
            residual_descriptor = residual_descriptor.detach()
            expert_descriptor = expert_descriptor.detach()

        if self.guidance_mode != "full":
            residual_descriptor = torch.zeros_like(residual_descriptor)
            mask = expert_descriptor.new_zeros(12)
            if self.guidance_mode == "gate":
                mask[0:3] = 1
                mask[6:9] = 1
            else:
                mask[3:6] = 1
                mask[9:12] = 1
            expert_descriptor = expert_descriptor * mask

        hidden = self.residual_projection(residual_descriptor)
        hidden = hidden + self.expert_projection(expert_descriptor)
        gains = 1 + torch.tanh(self.output(self.activation(hidden)))
        spatial_gain, spectral_gain = gains.chunk(2, dim=1)
        repeats = self.dim // self.num_channel_groups
        spatial_gain = spatial_gain.repeat_interleave(repeats, dim=1)
        spectral_gain = spectral_gain.repeat_interleave(repeats, dim=1)
        return spatial_gain[:, :, None, None], spectral_gain[:, :, None, None]


class MEPAGuidedSpatialFrequencyBlock(SpatialFrequencyBlock):
    """Modulate the SFB branches with identity-initialized MEPA guidance."""

    def __init__(
        self,
        dim: int,
        num_channel_groups: int = 6,
        reduction: int = 8,
        guidance_mode: str = "full",
        detach_guidance: bool = False,
    ):
        super().__init__(dim)
        self.guidance = MEPAGuidanceController(
            dim,
            num_channel_groups,
            reduction,
            guidance_mode,
            detach_guidance,
        )

    def forward(
        self,
        x: Tensor,
        group_residual: Tensor,
        expert_descriptor: Tensor,
    ) -> Tensor:
        spatial_gain, spectral_gain = self.guidance(
            group_residual, expert_descriptor
        )
        spatial = spatial_gain * self.spatial(x)
        spectral = spectral_gain * self.spectral(x)
        return self.fusion(torch.cat((spatial, spectral), dim=1))


__all__ = [
    "FourierUnit",
    "MEPAGuidanceController",
    "MEPAGuidedSpatialFrequencyBlock",
    "SpatialFrequencyBlock",
    "SpatialResidualBranch",
    "SpectralTransform",
    "aggregate_mepa_guidance",
]
