"""Deployable partial-large-kernel SR with a recurrent detail state.

The network uses only standard PyTorch operators.  Setting
``use_detail_state=False`` produces the matched partial-large-kernel baseline
used by the ablation protocol.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from basicsr.utils.registry import ARCH_REGISTRY


class PartialLargeKernelMixer(nn.Module):
    """Apply a large depthwise kernel to a fixed prefix of the channels."""

    def __init__(self, channels: int = 64, partial_ratio: float = 0.25, kernel_size: int = 17):
        super().__init__()
        partial_channels = int(channels * partial_ratio)
        if channels <= 1:
            raise ValueError(f'channels must be greater than one, got {channels}')
        if not 0 < partial_channels < channels:
            raise ValueError(
                'partial_ratio must select between one and channels-1 channels; '
                f'got channels={channels}, partial_ratio={partial_ratio}')
        if kernel_size <= 1 or kernel_size % 2 == 0:
            raise ValueError(f'kernel_size must be an odd integer greater than one, got {kernel_size}')

        self.channels = channels
        self.partial_channels = partial_channels
        self.partial_ratio = partial_ratio
        self.kernel_size = kernel_size
        self.large_kernel = nn.Conv2d(
            partial_channels,
            partial_channels,
            kernel_size,
            stride=1,
            padding=kernel_size // 2,
            groups=partial_channels,
            bias=True)

    def forward(self, feature: Tensor) -> Tensor:
        if feature.ndim != 4 or feature.shape[1] != self.channels:
            raise ValueError(
                f'expected feature [B,{self.channels},H,W], got {tuple(feature.shape)}')
        mixed = self.large_kernel(feature[:, :self.partial_channels])
        return torch.cat((mixed, feature[:, self.partial_channels:]), dim=1)


class DetailStateBlock(nn.Module):
    """Update a compact high-frequency state and write it into SR features."""

    def __init__(
            self,
            channels: int = 64,
            state_channels: int = 16,
            partial_ratio: float = 0.25,
            kernel_size: int = 17,
            use_detail_state: bool = True,
            inject_state: bool = True):
        super().__init__()
        expected_state_channels = int(channels * partial_ratio)
        if state_channels != expected_state_channels:
            raise ValueError(
                'state_channels must equal int(channels * partial_ratio); '
                f'got state_channels={state_channels}, expected={expected_state_channels}')

        self.channels = channels
        self.state_channels = state_channels
        self.use_detail_state = use_detail_state
        self.inject_state = inject_state
        self.large_kernel = PartialLargeKernelMixer(channels, partial_ratio, kernel_size)
        self.local_mixer = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, 1, 1))
        self.channel_mixer = nn.Sequential(
            nn.Conv2d(channels, channels * 2, 1),
            nn.GELU(),
            nn.Conv2d(channels * 2, channels, 1))

        if use_detail_state:
            self.state_to_feature = nn.Conv2d(state_channels, channels, 1)
            self.alpha = nn.Parameter(torch.full((1, state_channels, 1, 1), -2.0))
            self.beta = nn.Parameter(torch.full((1, state_channels, 1, 1), 1.0))
            if not inject_state:
                del self.state_to_feature

        self.feature_scale = nn.Parameter(torch.full((1, channels, 1, 1), 1e-2))

    def forward(
            self,
            feature: Tensor,
            state: Optional[Tensor]) -> Tuple[Tensor, Optional[Tensor]]:
        mixed = self.local_mixer(self.large_kernel(feature))
        mixed = mixed + self.channel_mixer(mixed)

        next_state = state
        if self.use_detail_state:
            if state is None:
                raise ValueError('state must be a tensor when use_detail_state=True')
            expected_shape = (feature.shape[0], self.state_channels, feature.shape[2], feature.shape[3])
            if tuple(state.shape) != expected_shape:
                raise ValueError(f'expected state shape {expected_shape}, got {tuple(state.shape)}')
            partial = feature[:, :self.state_channels]
            highpass = partial - F.avg_pool2d(partial, 3, 1, 1)
            next_state = torch.sigmoid(self.beta) * state + torch.sigmoid(self.alpha) * highpass
            if self.inject_state:
                mixed = mixed + self.state_to_feature(next_state)

        next_feature = feature + self.feature_scale * mixed
        return next_feature, next_state


@ARCH_REGISTRY.register()
class DetailStatePLKSR(nn.Module):
    """Partial-large-kernel x4 SR network with an optional recurrent detail state."""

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
            detail_fusion_mode: str = 'per_block',
            state_update_interval: int = 1,
            detail_hidden_channels: int = 32,
            residual_mode: str = 'bicubic'):
        super().__init__()
        if upscale != 4:
            raise ValueError(f'DetailStatePLKSR is fixed to x4, got upscale={upscale}')
        if in_chans != 3:
            raise ValueError(f'DetailStatePLKSR expects RGB input, got in_chans={in_chans}')
        if num_blocks <= 0:
            raise ValueError(f'num_blocks must be positive, got {num_blocks}')
        if residual_mode not in {'bicubic', 'none'}:
            raise ValueError(f"residual_mode must be 'bicubic' or 'none', got {residual_mode!r}")
        if detail_fusion_mode not in {
                'per_block', 'late', 'subpixel', 'multiscale_subpixel', 'spectral_subpixel'}:
            raise ValueError(
                "detail_fusion_mode must be 'per_block', 'late', 'subpixel', or "
                "'multiscale_subpixel', or 'spectral_subpixel', "
                f'got {detail_fusion_mode!r}')
        if state_update_interval <= 0:
            raise ValueError(
                f'state_update_interval must be positive, got {state_update_interval}')
        if detail_hidden_channels <= 0:
            raise ValueError(
                f'detail_hidden_channels must be positive, got {detail_hidden_channels}')

        self.upscale = upscale
        self.in_chans = in_chans
        self.channels = channels
        self.num_blocks = num_blocks
        self.state_channels = state_channels
        self.partial_ratio = partial_ratio
        self.kernel_size = kernel_size
        self.use_detail_state = use_detail_state
        self.detail_fusion_mode = detail_fusion_mode
        self.state_update_interval = state_update_interval
        self.detail_hidden_channels = detail_hidden_channels
        self.residual_mode = residual_mode

        self.stem = nn.Conv2d(in_chans, channels, 3, 1, 1)
        self.blocks = nn.ModuleList([
            DetailStateBlock(
                channels=channels,
                state_channels=state_channels,
                partial_ratio=partial_ratio,
                kernel_size=kernel_size,
                use_detail_state=(
                    use_detail_state and (block_index + 1) % state_update_interval == 0),
                inject_state=detail_fusion_mode == 'per_block')
            for block_index in range(num_blocks)
        ])
        if use_detail_state and detail_fusion_mode == 'late':
            self.detail_fusion = nn.Conv2d(state_channels, channels, 1, bias=False)
            self.detail_gain = nn.Parameter(torch.ones(1, channels, 1, 1))
        elif use_detail_state and detail_fusion_mode == 'subpixel':
            self.detail_reconstruction = nn.Sequential(
                nn.Conv2d(state_channels + in_chans, in_chans * upscale * upscale, 3, 1, 1, bias=False),
                nn.PixelShuffle(upscale))
            self.detail_gain = nn.Parameter(torch.ones(1))
        elif use_detail_state and detail_fusion_mode == 'multiscale_subpixel':
            self.detail_reconstruction = nn.Sequential(
                nn.Conv2d(state_channels + 2 * in_chans, detail_hidden_channels, 3, 1, 1),
                nn.GELU(),
                nn.Conv2d(
                    detail_hidden_channels,
                    in_chans * upscale * upscale,
                    3,
                    1,
                    1,
                    bias=False),
                nn.PixelShuffle(upscale))
            self.detail_gain = nn.Parameter(torch.ones(1))
        elif use_detail_state and detail_fusion_mode == 'spectral_subpixel':
            self.detail_reconstruction = nn.Sequential(
                nn.Conv2d(
                    state_channels + channels + in_chans,
                    in_chans * upscale * upscale,
                    3,
                    1,
                    1,
                    bias=False),
                nn.PixelShuffle(upscale))
            self.detail_gain = nn.Parameter(torch.ones(1))
        self.body_tail = nn.Conv2d(channels, channels, 3, 1, 1)
        self.reconstruction = nn.Sequential(
            nn.Conv2d(channels, in_chans * upscale * upscale, 3, 1, 1),
            nn.PixelShuffle(upscale))
        self._init_reconstruction()

    def _init_reconstruction(self) -> None:
        reconstruction_conv = self.reconstruction[0]
        nn.init.normal_(reconstruction_conv.weight, mean=0.0, std=1e-3)
        if reconstruction_conv.bias is not None:
            nn.init.zeros_(reconstruction_conv.bias)
        if hasattr(self, 'detail_reconstruction'):
            if self.detail_fusion_mode == 'multiscale_subpixel':
                nn.init.normal_(self.detail_reconstruction[2].weight, mean=0.0, std=1e-3)
            else:
                nn.init.normal_(self.detail_reconstruction[0].weight, mean=0.0, std=1e-3)

    def forward_features(
            self,
            feature: Tensor,
            return_state: bool = False):
        """Process LR features and optionally expose the final state for analysis."""
        state: Optional[Tensor]
        if self.use_detail_state:
            state = feature.new_zeros(
                feature.shape[0], self.state_channels, feature.shape[2], feature.shape[3])
        else:
            state = None
        for block in self.blocks:
            feature, state = block(feature, state)
        if return_state:
            return feature, state
        return feature

    def forward(self, image: Tensor) -> Tensor:
        if image.ndim != 4 or image.shape[1] != self.in_chans:
            raise ValueError(f'expected image [B,{self.in_chans},H,W], got {tuple(image.shape)}')
        shallow = self.stem(image)
        state = None
        if self.use_detail_state and self.detail_fusion_mode in {
                'late', 'subpixel', 'multiscale_subpixel', 'spectral_subpixel'}:
            body_feature, state = self.forward_features(shallow, return_state=True)
            if state is None:
                raise RuntimeError(f'{self.detail_fusion_mode} detail fusion requires a detail state')
            if self.detail_fusion_mode == 'late':
                body_feature = body_feature + self.detail_gain * self.detail_fusion(state)
        else:
            body_feature = self.forward_features(shallow)
        feature = self.body_tail(body_feature) + shallow
        residual = self.reconstruction(feature)
        if self.use_detail_state and self.detail_fusion_mode in {
                'subpixel', 'multiscale_subpixel', 'spectral_subpixel'}:
            input_detail = image - F.avg_pool2d(image, 3, 1, 1)
            if self.detail_fusion_mode == 'multiscale_subpixel':
                input_detail_5 = image - F.avg_pool2d(image, 5, 1, 2)
                detail_input = torch.cat((state, input_detail, input_detail_5), dim=1)
            elif self.detail_fusion_mode == 'spectral_subpixel':
                body_detail = body_feature - F.avg_pool2d(body_feature, 3, 1, 1)
                detail_input = torch.cat((state, body_detail, input_detail), dim=1)
            else:
                detail_input = torch.cat((state, input_detail), dim=1)
            residual = residual + self.detail_gain * self.detail_reconstruction(
                detail_input)
        if self.residual_mode == 'none':
            return residual
        base = F.interpolate(image, scale_factor=self.upscale, mode='bicubic', align_corners=False)
        return residual + base
