"""Spatial-frequency group-tail blocks for EFMSRv2."""

import torch
from torch import Tensor, nn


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


__all__ = [
    "FourierUnit",
    "SpatialFrequencyBlock",
    "SpatialResidualBranch",
    "SpectralTransform",
]
