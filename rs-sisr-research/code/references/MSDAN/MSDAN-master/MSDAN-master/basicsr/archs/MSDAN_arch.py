import torch
import math
import numpy as np
import cv2
import torch.nn as nn
from torch.nn import functional as F
import torch.nn.init as init
from basicsr.utils.registry import ARCH_REGISTRY
from thop import profile

# ==============================================================================
# 1. 基础轻量卷积组件 (原 MSDAN 自带)
# ==============================================================================
class BSConvU(torch.nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size, padding=1, stride=1, dilation=1, bias=True,
                 padding_mode="zeros", with_bn=False, bn_kwargs=None):
        super().__init__()
        if bn_kwargs is None:
            bn_kwargs = {}
        self.add_module("pw", torch.nn.Conv2d(
            in_channels=in_channels, out_channels=out_channels, kernel_size=(1, 1),
            stride=1, padding=0, dilation=1, groups=1, bias=False,
        ))
        if with_bn:
            self.add_module("bn", torch.nn.BatchNorm2d(num_features=out_channels, **bn_kwargs))
        self.add_module("dw", torch.nn.Conv2d(
            in_channels=out_channels, out_channels=out_channels, kernel_size=kernel_size,
            stride=stride, padding=padding, dilation=dilation, groups=out_channels,
            bias=bias, padding_mode=padding_mode,
        ))

# ==============================================================================
# 2. 你的核心创新组件：V5 频域模块与空频门控
# ==============================================================================
class LightDWTFrequency(nn.Module):
    """
    V5版 DWT 模块：LL 透传 + 高频轻量残差卷积
    完全适配 2D CNN 架构。
    """
    def __init__(self, dim, act_layer=nn.GELU):
        super().__init__()
        self.hf_dw = nn.Conv2d(3 * dim, 3 * dim, 3, padding=1, groups=3 * dim, bias=False)
        self.act = act_layer()
        self.hf_pw = nn.Conv2d(3 * dim, 3 * dim, 1, bias=False)

        self.out_conv = nn.Conv2d(dim, dim, 1, bias=True)

        # 零初始化技巧：确保初始状态下频域分支输出极小，保护 X2 原始低频
        for m in [self.out_conv]:
            if isinstance(m, nn.Conv2d):
                init.constant_(m.weight, 0.0)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def _pad_to_even(self, x):
        _, _, H, W = x.shape
        pad_h, pad_w = H % 2, W % 2
        if pad_h == 0 and pad_w == 0:
            return x, (0,0,0,0)
        pad = (0, 1 if pad_w else 0, 0, 1 if pad_h else 0)
        return F.pad(x, pad, mode='reflect'), pad

    def _dwt2(self, x):
        a = x[:, :, 0::2, 0::2]
        b = x[:, :, 0::2, 1::2]
        c = x[:, :, 1::2, 0::2]
        d = x[:, :, 1::2, 1::2]
        LL = (a + b + c + d) * 0.5
        LH = (a - b + c - d) * 0.5
        HL = (a + b - c - d) * 0.5
        HH = (a - b - c + d) * 0.5
        return LL, LH, HL, HH

    def _idwt2(self, LL, LH, HL, HH):
        a = 0.5 * (LL + LH + HL + HH)
        b = 0.5 * (LL - LH + HL - HH)
        c = 0.5 * (LL + LH - HL - HH)
        d = 0.5 * (LL - LH - HL + HH)
        B, C, h, w = a.shape
        out = torch.zeros((B, C, h * 2, w * 2), device=a.device, dtype=a.dtype)
        out[:, :, 0::2, 0::2] = a
        out[:, :, 0::2, 1::2] = b
        out[:, :, 1::2, 0::2] = c
        out[:, :, 1::2, 1::2] = d
        return out

    def forward(self, x):
        x_p, pad = self._pad_to_even(x)
        LL, LH, HL, HH = self._dwt2(x_p)

        hf = torch.cat([LH, HL, HH], dim=1)
        # 高频残差结构
        hf_feat = self.hf_pw(self.act(self.hf_dw(hf)))
        hf_out = hf + hf_feat

        LH_p, HL_p, HH_p = torch.chunk(hf_out, 3, dim=1)
        out = self._idwt2(LL, LH_p, HL_p, HH_p)

        if pad != (0,0,0,0):
            if pad[3] > 0: out = out[:, :, :-pad[3], :]
            if pad[1] > 0: out = out[:, :, :, :-pad[1]]

        return self.out_conv(out)

class FreqSEGate(nn.Module):
    """空-频自适应门控机制"""
    def __init__(self, dim, reduction=4):
        super().__init__()
        self.spatial_gate = nn.Conv2d(2 * dim, dim, 1, bias=True)
        nn.init.constant_(self.spatial_gate.bias, 1.0)

        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(2 * dim, dim // reduction, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(dim // reduction, dim, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        s_gate = torch.sigmoid(self.spatial_gate(x))
        c_gate = self.channel_gate(x)
        return s_gate * c_gate

# ==============================================================================
# 3. MSDAN 原本的多尺度空间特征提取模块
# ==============================================================================
class EMSSA(nn.Module):
    def __init__(self, channels):
        super(EMSSA, self).__init__()
        self.BSConv3 = BSConvU(channels // 4, channels // 4, kernel_size=3, padding=1)
        self.BSConv5 = BSConvU(channels // 4, channels // 4, kernel_size=5, padding=2)
        self.BSConv7 = BSConvU(channels // 4, channels // 4, kernel_size=7, padding=3)
        self.conv1 = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=1, stride=1, padding=0)
        self.conv1_mid = nn.Conv2d(in_channels=channels // 4, out_channels=channels // 4, kernel_size=1, stride=1, padding=0)
        self.conv1_down = nn.Conv2d(in_channels=channels, out_channels=channels // 4, kernel_size=1, stride=1, padding=0)
        self.conv1_up = nn.Conv2d(in_channels=channels // 4, out_channels=channels, kernel_size=1, stride=1, padding=0)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x0):
        h, w = x0.size(2), x0.size(3)
        x = self.conv1_down(x0)
        down_size2 = (h // 2, w // 2)
        down_size4 = (h // 4, w // 4)
        down_size8 = (h // 8, w // 8)
        s0 = self.conv1_mid(x)
        s1 = self.BSConv7(F.adaptive_max_pool2d(x, down_size2))
        s1 = F.interpolate(s1, size=(h, w), mode='nearest')
        s2 = self.BSConv5(F.adaptive_max_pool2d(x, down_size4))
        s2 = F.interpolate(s2, size=(h, w), mode='nearest')
        s3 = self.BSConv3(F.adaptive_max_pool2d(x, down_size8))
        s3 = F.interpolate(s3, size=(h, w), mode='nearest')
        out = torch.add(self.conv1(torch.cat((s0, s1, s2, s3), dim=1)), self.conv1_up(x))
        out = self.sigmoid(self.conv1(out))
        return x0 * out

class EBFB(nn.Module):
    def __init__(self, channels):
        super(EBFB, self).__init__()
        self.BSConv3 = BSConvU(channels, channels, kernel_size=3, padding=1)
        self.BSConv5 = BSConvU(channels, channels, kernel_size=5, padding=2)
        self.BSConv7 = BSConvU(channels, channels, kernel_size=7, padding=3)
        self.conv1 = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=1, stride=1, padding=0)
        self.conv1_down = nn.Conv2d(in_channels=channels * 4, out_channels=channels, kernel_size=1, stride=1, padding=0)
        self.GELU = nn.GELU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = torch.mul(self.sigmoid(self.conv1(x)), self.GELU(self.BSConv3(x)))
        out1 = torch.add(x1, x2)
        x3 = self.conv1(out1)
        x4 = torch.mul(self.sigmoid(self.conv1(out1)), self.GELU(self.BSConv5(out1)))
        out2 = torch.add(x3, x4)
        x5 = self.conv1(out2)
        x6 = torch.mul(self.sigmoid(self.conv1(out2)), self.GELU(self.BSConv7(out2)))
        out = self.conv1_down(torch.cat((x1, x3, x5, x6), 1))
        return out


# ==============================================================================
# 4. 【核心魔改】双分支空频特征提取块 (替代原版的 DFEB 和 ASSB)
# ==============================================================================
class DualBranch_DFEB(nn.Module):
    def __init__(self, channels):
        super(DualBranch_DFEB, self).__init__()

        # 【主支路】：MSDAN原本的多尺度 CNN 特征提取
        self.spatial_branch = nn.Sequential(
            EBFB(channels),
            EMSSA(channels)
        )

        # 【辅支路】：你的 V5 轻量频域模块
        self.freq_branch = LightDWTFrequency(dim=channels)

        # 【门控融合】：你的自适应门控机制
        self.fsm_gate = FreqSEGate(dim=channels, reduction=4)
        self.fuse_proj = nn.Conv2d(2 * channels, channels, 1, bias=True)

        # 用于监控 gamma
        self.current_gamma_mean = 0.0

    def forward(self, x0):
        # 1. 空间主路
        space_out = self.spatial_branch(x0)

        # 2. 频域辅路
        freq_out = self.freq_branch(x0)

        # 3. 自适应门控融合
        cat_feat = torch.cat([space_out, freq_out], dim=1)
        gamma = self.fsm_gate(cat_feat)
        self.current_gamma_mean = gamma.mean().item()

        fused = gamma * space_out + (1.0 - gamma) * freq_out
        fused = fused + self.fuse_proj(cat_feat)

        # 4. 残差连接 (原 MSDAN 也有这个残差)
        out = torch.add(fused, x0)
        return out


def make_layer(basic_block, num_basic_block, **kwarg):
    layers = []
    for _ in range(num_basic_block):
        layers.append(basic_block(**kwarg))
    return nn.Sequential(*layers)

class upsampler(nn.Module):
    def __init__(self, channels, upscale_factor, mid_channels=54):
        super(upsampler, self).__init__()
        self.upscale_factor = upscale_factor
        self.GELU = nn.GELU()

        # 根据任务尺度严格分配网络层，杜绝 DDP 中出现未使用的 parameter
        if upscale_factor in [2, 4]:
            self.BSConv_2 = BSConvU(channels, channels, kernel_size=3, padding=1)
            self.BSConv1_2 = BSConvU(channels // 4, channels, kernel_size=3, padding=1)
            self.up_2 = nn.PixelShuffle(upscale_factor=2)

        elif upscale_factor == 3:
            self.BSConv_3 = BSConvU(channels, mid_channels, kernel_size=3, padding=1)
            self.BSConv1_3 = BSConvU(mid_channels // 9, channels, kernel_size=3, padding=1)
            self.up_3 = nn.PixelShuffle(upscale_factor=3)

    def forward(self, x):
        if self.upscale_factor == 2:
            x = self.GELU(self.BSConv1_2(self.up_2(self.BSConv_2(x))))
            return x
        elif self.upscale_factor == 3:
            x = self.GELU(self.BSConv1_3(self.up_3(self.BSConv_3(x))))
            return x
        elif self.upscale_factor == 4:
            x = self.GELU(self.BSConv1_2(self.up_2(self.BSConv_2(x))))
            x = self.GELU(self.BSConv1_2(self.up_2(self.BSConv_2(x))))
            return x

# ==============================================================================
# 5. 顶层网络封装
# ==============================================================================
@ARCH_REGISTRY.register()
class MSDAN_DWT(nn.Module):
    """
    融合了 MSDAN 多尺度 CNN 与 V5 DWT 空频双分支的超级轻量网络
    """
    def __init__(self, channels=48, num_DFEB=6, upscale_factor=4, **kwargs):
        super(MSDAN_DWT, self).__init__()

        self.BSConv_first = BSConvU(3, channels, kernel_size=3, padding=1)

        # 【核心修改】：使用我们新打造的 DualBranch_DFEB 替换原版的 DFEB
        self.layers = make_layer(basic_block=DualBranch_DFEB, num_basic_block=num_DFEB, channels=channels)

        self.upsampler = upsampler(channels, upscale_factor)
        self.BSConv_last = BSConvU(channels, 3, kernel_size=3, padding=1)
        self.upscale_factor = upscale_factor

    def forward(self, x0):
        x1 = self.BSConv_first(x0)
        x = self.layers(x1)
        x = torch.add(x, x1)

        if self.upscale_factor == 2:
            x = self.upsampler(x)
            x_up = F.interpolate(x0, scale_factor=2, mode='bicubic')
        elif self.upscale_factor == 3:
            x = self.upsampler(x)
            x_up = F.interpolate(x0, scale_factor=3, mode='bicubic')
        elif self.upscale_factor == 4:
            x = self.upsampler(x)
            x_up = F.interpolate(x0, scale_factor=4, mode='bicubic')

        out = torch.add(x_up, self.BSConv_last(x))
        return out

    # ================= 监控 Gamma 用 =================
    def get_custom_metrics(self):
        metrics = {}
        gammas = []
        for m in self.modules():
            # 找到我们封装了 gamma 的那个块
            if isinstance(m, DualBranch_DFEB) and hasattr(m, 'current_gamma_mean'):
                gammas.append(m.current_gamma_mean)

        if gammas:
            metrics['fsm_gamma'] = sum(gammas) / len(gammas)
        return metrics

if __name__ == '__main__':
    # 测试代码
    model = MSDAN_DWT(channels=48, num_DFEB=6, upscale_factor=4).cuda()

    total = sum(param.nelement() for param in model.parameters())
    print(f"Total Parameters: {total / 1e6:.3f} M")

    _input = torch.randn([2, 3, 64, 64]).cuda()
    with torch.no_grad():
        output = model(_input)
    print(f"Input Shape:  {_input.shape}")
    print(f"Output Shape: {output.shape}")