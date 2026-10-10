"""Factories for locally verified super-resolution comparison models.

Every factory is deliberately argument-free so it can be loaded by the
isolated-process profiler.  Paths are supplied through the profiler's
``--python-path`` option, not hard-coded into the model definitions.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class _ResidualBlockNoBN(nn.Module):
    def __init__(self, num_feat=64, res_scale=1.0):
        super().__init__()
        self.res_scale = res_scale
        self.conv1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return x + self.conv2(self.relu(self.conv1(x))) * self.res_scale


class _Upsample(nn.Sequential):
    def __init__(self, scale, num_feat):
        layers = []
        if scale > 0 and (scale & (scale - 1)) == 0:
            for _ in range(int(math.log2(scale))):
                layers.extend((nn.Conv2d(num_feat, 4 * num_feat, 3, 1, 1), nn.PixelShuffle(2)))
        elif scale == 3:
            layers.extend((nn.Conv2d(num_feat, 9 * num_feat, 3, 1, 1), nn.PixelShuffle(3)))
        else:
            raise ValueError(f"Unsupported EDSR scale: {scale}")
        super().__init__(*layers)


class _EDSR(nn.Module):
    """Exact local BasicSR EDSR graph without importing its training package."""
    def __init__(self):
        super().__init__()
        self.img_range = 255.0
        self.register_buffer("mean", torch.tensor((0.4488, 0.4371, 0.4040)).view(1, 3, 1, 1))
        self.conv_first = nn.Conv2d(3, 64, 3, 1, 1)
        self.body = nn.Sequential(*[_ResidualBlockNoBN(64, 1.0) for _ in range(16)])
        self.conv_after_body = nn.Conv2d(64, 64, 3, 1, 1)
        self.upsample = _Upsample(4, 64)
        self.conv_last = nn.Conv2d(64, 3, 3, 1, 1)

    def forward(self, x):
        x = (x - self.mean) * self.img_range
        shallow = self.conv_first(x)
        body = self.conv_after_body(self.body(shallow)) + shallow
        return self.conv_last(self.upsample(body)) / self.img_range + self.mean


def build_edsr_m_x4():
    """Build BasicSR EDSR-M x4: 16 residual blocks and 64 features."""
    return _EDSR()


class _RDBConv(nn.Module):
    def __init__(self, in_channels, growth_rate):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, growth_rate, 3, 1, 1)

    def forward(self, x):
        out = torch.relu(self.conv(x))
        return torch.cat((x, out), dim=1)


class _RDB(nn.Module):
    def __init__(self, base_channels=64, growth_rate=64, conv_count=8):
        super().__init__()
        self.convs = nn.Sequential(
            *[
                _RDBConv(base_channels + index * growth_rate, growth_rate)
                for index in range(conv_count)
            ]
        )
        self.local_fusion = nn.Conv2d(
            base_channels + conv_count * growth_rate, base_channels, 1
        )

    def forward(self, x):
        return self.local_fusion(self.convs(x)) + x


class _RDN(nn.Module):
    """Canonical RDN-B graph selected by the archived experiment config."""
    def __init__(self):
        super().__init__()
        base = growth = 64
        block_count, conv_count = 16, 8
        self.shallow1 = nn.Conv2d(3, base, 3, 1, 1)
        self.shallow2 = nn.Conv2d(base, base, 3, 1, 1)
        self.blocks = nn.ModuleList(
            [_RDB(base, growth, conv_count) for _ in range(block_count)]
        )
        self.global_fusion = nn.Sequential(
            nn.Conv2d(block_count * base, base, 1),
            nn.Conv2d(base, base, 3, 1, 1),
        )
        self.upsample = nn.Sequential(
            nn.Conv2d(base, 4 * growth, 3, 1, 1),
            nn.PixelShuffle(2),
            nn.Conv2d(base, 4 * growth, 3, 1, 1),
            nn.PixelShuffle(2),
            nn.Conv2d(base, 3, 3, 1, 1),
        )

    def forward(self, x):
        shallow1 = self.shallow1(x)
        features = self.shallow2(shallow1)
        local_features = []
        for block in self.blocks:
            features = block(features)
            local_features.append(features)
        features = self.global_fusion(torch.cat(local_features, dim=1)) + shallow1
        return self.upsample(features)


def build_rdn_b_x4():
    """Build RDN-B x4: D=16, C=8, G0=G=64, as archived in config.txt."""
    return _RDN()


def build_swinir_classical_x4():
    """Build the classical SwinIR x4 variant used by the local AID config."""
    from models.network_swinir import SwinIR

    return SwinIR(
        upscale=4,
        in_chans=3,
        img_size=64,
        window_size=8,
        img_range=1.0,
        depths=[6, 6, 6, 6, 6, 6],
        embed_dim=180,
        num_heads=[6, 6, 6, 6, 6, 6],
        mlp_ratio=2,
        upsampler="pixelshuffle",
        resi_connection="1conv",
    )


def _count_swinir_window_attention(module, inputs, output):
    """Add q·k^T and attention·v MACs hidden from THOP's Linear rules."""
    x = inputs[0]
    batch_windows, tokens, channels = x.shape
    attention_macs = 2 * batch_windows * tokens * tokens * channels
    module.total_ops += attention_macs


def swinir_thop_custom_ops():
    from models.network_swinir import WindowAttention

    return {WindowAttention: _count_swinir_window_attention}


def _count_rgt_window_attention(module, inputs, output):
    qkv, height, width = inputs[:3]
    _, batch, _, channels = qkv.shape
    tokens = module.H_sp * module.W_sp
    batch_windows = batch * int(height) * int(width) // tokens
    module.total_ops += 2 * batch_windows * tokens * tokens * channels


def _count_rgt_recursive_attention(module, inputs, output):
    x, height, width = inputs[:3]
    batch, tokens, channels = x.shape
    time_count = max(
        int(math.log(int(height) // 16, 4)),
        int(math.log(int(width) // 16, 4)),
    )
    time_count = max(time_count, 2)
    scale = 4 ** time_count
    reduced_tokens = (int(height) // scale) * (int(width) // scale)
    module.total_ops += batch * tokens * reduced_tokens * (module.cr + channels)


def rgt_thop_custom_ops():
    from basicsr.archs.rgt_arch import RG_SA, WindowAttention

    return {
        WindowAttention: _count_rgt_window_attention,
        RG_SA: _count_rgt_recursive_attention,
    }


class _FATPadCrop(nn.Module):
    """Apply FAT's official multiple-of-12 padding and crop to x4 output."""
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.scale = 4

    def forward(self, x):
        height, width = x.shape[-2:]
        pad_h = (12 - height % 12) % 12
        pad_w = (12 - width % 12) % 12
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        output = self.model(x)
        return output[..., : height * self.scale, : width * self.scale]


def build_fat_x4_padded():
    """Build the archived FAT x4 graph with its official inference wrapper."""
    from models.FAT import FAT

    return _FATPadCrop(FAT(input_size=72, scale=4))


def _count_fat_window_attention(module, inputs, output):
    x = inputs[0]
    batch_windows, tokens, channels = x.shape
    module.total_ops += 2 * batch_windows * tokens * tokens * channels


def _count_fat_fourier_transform(module, inputs, output):
    x = inputs[0]
    batch, channels, height, width = x.shape
    points = height * width
    # rFFT + irFFT: 2 * 2.5*N*log2(N) FLOPs. Convert to MAC-equivalent.
    module.total_ops += 2.5 * batch * channels * points * math.log2(points)


def _count_fat_sparse_attention(module, inputs, output):
    x = inputs[0]
    batch, channels, height, width = x.shape
    length = height * width
    reduced_channels = channels // module.reduction
    quotient = length // module.chunk_size
    hash_buckets = min(quotient + quotient % 2, 64)
    padded_length = math.ceil(length / module.chunk_size) * module.chunk_size
    chunks = padded_length // module.chunk_size

    lsh_macs = (
        batch
        * length
        * reduced_channels
        * module.n_hashes
        * (hash_buckets // 2)
    )
    score_macs = (
        batch
        * module.n_hashes
        * chunks
        * module.chunk_size
        * (3 * module.chunk_size)
        * reduced_channels
    )
    assembly_macs = (
        batch
        * module.n_hashes
        * chunks
        * module.chunk_size
        * (3 * module.chunk_size)
        * channels
    )
    module.total_ops += lsh_macs + score_macs + assembly_macs


def fat_thop_custom_ops():
    from models.FAT import WindowAttention
    from models.FSSA import FourierSparseSelfAttention, SparseAttention

    return {
        WindowAttention: _count_fat_window_attention,
        FourierSparseSelfAttention: _count_fat_fourier_transform,
        SparseAttention: _count_fat_sparse_attention,
    }
