# Code Implementation of the MambaIR Model (Ours v6: Directional Detail Frequency Enhancement)
# Fusion of ours1's detail-residual idea and ours5's non-sampling stable framework
import math
import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint
import torch.nn.functional as F
from functools import partial
from typing import Optional, Callable
from basicsr.utils.registry import ARCH_REGISTRY
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
from einops import rearrange, repeat
from torch.nn import init as init

NEG_INF = -1000000


class DetailFrequencyEnhance(nn.Module):
    """
    Detail-aware Frequency Enhancement Module (v6)
    
    Supports three frequency decomposition modes for ablation study:
    - 'directional': Directional Sobel filter bank (recommended for Remote Sensing)
    - 'laplacian':   Single-level Laplacian (from ours5)
    - 'dwt':         Haar DWT on detail residual (from ours1, fixed)
    
    Design principles:
    1. NO downsampling — strictly preserves spatial resolution and phase
    2. Processes DETAIL residual only (space_out - token_in), not full features
    3. Triple gating: scalar + channel + spatial (directional)
    4. Zero-initialized output projection — training starts as identity
    """
    def __init__(self, dim, reduction=4, freq_mode='directional'):
        super().__init__()
        assert freq_mode in ('directional', 'laplacian', 'dwt')
        self.dim = dim
        self.freq_mode = freq_mode
        
        # ---------- Frequency Decomposition Kernels ----------
        if freq_mode == 'directional':
            # Sobel horizontal edge detector
            h_kernel = torch.tensor([[[[-1., -2., -1.],
                                       [ 0.,  0.,  0.],
                                       [ 1.,  2.,  1.]]]], dtype=torch.float32)
            # Sobel vertical edge detector
            v_kernel = torch.tensor([[[[-1.,  0.,  1.],
                                       [-2.,  0.,  2.],
                                       [-1.,  0.,  1.]]]], dtype=torch.float32)
            # Laplacian for diagonal approximation
            lap_kernel = torch.tensor([[[[-1., -1., -1.],
                                         [-1.,  8., -1.],
                                         [-1., -1., -1.]]]], dtype=torch.float32)
            
            self.register_buffer('h_kernel', h_kernel)
            self.register_buffer('v_kernel', v_kernel)
            self.register_buffer('lap_kernel', lap_kernel)
            
            # Fuse 3 directional responses back to dim channels
            self.dir_fuse = nn.Conv2d(dim * 3, dim, 1, bias=False)
            # Spatial gate observes directional responses
            self.spatial_gate = nn.Conv2d(dim * 3, 1, 3, padding=1, bias=False)
            
            mid_ch = dim
            
        elif freq_mode == 'laplacian':
            # Fixed Gaussian low-pass (sigma=1.0, 3x3)
            # Note: Device will be handled in register_buffer, so create on CPU first
            self.register_buffer('gaussian_kernel', self._create_gaussian_kernel(3, 1.0, device=None))
            # Spatial gate observes input content
            self.spatial_gate = nn.Conv2d(dim, 1, 3, padding=1, bias=False)
            with torch.no_grad():
                laplacian = torch.tensor([[[[-1., -1., -1.],
                                            [-1.,  8., -1.],
                                            [-1., -1., -1.]]]], dtype=torch.float32, device=self.spatial_gate.weight.device)
                self.spatial_gate.weight.copy_(laplacian.repeat(1, dim, 1, 1))
            
            mid_ch = dim
            
        elif freq_mode == 'dwt':
            # No fixed kernels; DWT is computed in forward
            self.spatial_gate = nn.Conv2d(dim * 3, 1, 3, padding=1, bias=False)
            with torch.no_grad():
                laplacian = torch.tensor([[[[-1., -1., -1.],
                                            [-1.,  8., -1.],
                                            [-1., -1., -1.]]]], dtype=torch.float32, device=self.spatial_gate.weight.device)
                self.spatial_gate.weight.copy_(laplacian.repeat(1, dim * 3, 1, 1))
            mid_ch = dim * 3
        
        # ---------- High-frequency processing (lightweight) ----------
        self.hf_dw = nn.Conv2d(mid_ch, mid_ch, 3, padding=1, groups=mid_ch, bias=False)
        self.hf_act = nn.GELU()
        if freq_mode == 'dwt':
            self.hf_pw = nn.Conv2d(mid_ch, mid_ch, 1, bias=False)  # DWT 保持 3c 输出
        else:
            self.hf_pw = nn.Conv2d(mid_ch, dim, 1, bias=False)    # 其他模式输出 c
        
        # ---------- Triple Gating ----------
        # Scalar gate: overall on/off, init -1.0 -> sigmoid ~0.27
        self.scalar_gate = nn.Parameter(torch.tensor([-1.0]))
        
        # Channel gate: SE-style
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim // reduction, 1, bias=False), nn.GELU(),
            nn.Conv2d(dim // reduction, dim, 1, bias=False), nn.Sigmoid()
        )
        
        # ---------- Output projection (near-zero init) ----------
        self.out_proj = nn.Conv2d(dim, dim, 1, bias=True)
        nn.init.normal_(self.out_proj.weight, mean=0, std=0.001)
        nn.init.zeros_(self.out_proj.bias)
        
        # Monitoring
        self.last_gate_info = {}
    
    @staticmethod
    def _create_gaussian_kernel(kernel_size, sigma, device=None):
        """Create Gaussian kernel on specified device."""
        ax = torch.arange(-kernel_size // 2 + 1., kernel_size // 2 + 1., device=device)
        xx, yy = torch.meshgrid(ax, ax, indexing='ij')
        kernel = torch.exp(-(xx**2 + yy**2) / (2. * sigma**2))
        return (kernel / kernel.sum()).view(1, 1, kernel_size, kernel_size)
    
    def _low_pass(self, x):
        b, c, h, w = x.shape
        # Ensure kernel is on same device as input
        kernel = self.gaussian_kernel.to(x.device).repeat(c, 1, 1, 1)
        return F.conv2d(x, kernel, padding=1, groups=c)
    
    def _dwt2(self, x):
        """Haar DWT: returns LL, LH, HL, HH"""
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
        """Haar IDWT"""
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
    
    def _pad_to_even(self, x):
        _, _, H, W = x.shape
        pad_h, pad_w = H % 2, W % 2
        if pad_h == 0 and pad_w == 0:
            return x, (0, 0, 0, 0)
        pad = (0, 1 if pad_w else 0, 0, 1 if pad_h else 0)
        return F.pad(x, pad, mode='reflect'), pad
    
    def _crop_from_pad(self, x, pad):
        if pad[3] > 0:
            x = x[:, :, :-pad[3], :]
        if pad[1] > 0:
            x = x[:, :, :, :-pad[1]]
        return x
    
    def forward(self, x):
            """
            x: detail residual [B, dim, H, W], expected to be small at early training
            returns: enhanced detail [B, dim, H, W]
            """
            # Ensure all parameters are on same device as input
            device = x.device
            b, c, h, w = x.shape
            
            # ---- Step 1: Frequency Decomposition ----
            if self.freq_mode == 'directional':
                # Multi-directional edge extraction (depthwise, each channel independent)
                # Ensure kernels are on same device as input
                h_k = self.h_kernel.to(device).repeat(c, 1, 1, 1)    # [c, 1, 3, 3]
                v_k = self.v_kernel.to(device).repeat(c, 1, 1, 1)
                l_k = self.lap_kernel.to(device).repeat(c, 1, 1, 1)
                
                h_edge = F.conv2d(x, h_k, padding=1, groups=c)   # [B, c, H, W]
                v_edge = F.conv2d(x, v_k, padding=1, groups=c)
                lap_edge = F.conv2d(x, l_k, padding=1, groups=c)
                # Diagonal approx = Laplacian - H - V
                diag_edge = lap_edge - h_edge - v_edge
                
                # Fuse to dim channels
                dir_cat = torch.cat([h_edge, v_edge, diag_edge], dim=1)  # [B, 3c, H, W]
                high = self.dir_fuse(dir_cat)  # [B, c, H, W]
                
                # Spatial gate on absolute directional responses
                spatial_resp = torch.cat([h_edge.abs(), v_edge.abs(), diag_edge.abs()], dim=1)
                g_spatial = torch.sigmoid(self.spatial_gate(spatial_resp))
                
            elif self.freq_mode == 'laplacian':
                low = self._low_pass(x)
                high = x - low  # Laplacian residual, x = low + high
                g_spatial = torch.sigmoid(self.spatial_gate(x))
                high = high  # processed high-frequency component
                
            elif self.freq_mode == 'dwt':
                x_pad, pad = self._pad_to_even(x)
                LL, LH, HL, HH = self._dwt2(x_pad)
                # Process high-frequency subbands only (detail is already residual, LL is near zero)
                hf = torch.cat([LH, HL, HH], dim=1)  # [B, 3c, H/2, W/2]
                
                # DWT spatial gate operates on subbands (shape is H/2, W/2)
                g_spatial_half = torch.sigmoid(self.spatial_gate(hf))
                # 【修复点1：将 g_spatial 上采样回原始输入尺寸 H, W，解决维度崩溃】
                g_spatial = F.interpolate(g_spatial_half, size=(h, w), mode='bilinear', align_corners=False)
                
                # Process HF in subband space
                hf_feat = self.hf_pw(self.hf_act(self.hf_dw(hf)))
                hf_out = hf + hf_feat
                
                LH_p, HL_p, HH_p = torch.chunk(hf_out, 3, dim=1)
                high = self._idwt2(LL, LH_p, HL_p, HH_p)
                high = self._crop_from_pad(high, pad)
            
            # ---- Step 2: High-frequency enhancement (shared for directional & laplacian) ----
            if self.freq_mode != 'dwt':
                hf_feat = self.hf_pw(self.hf_act(self.hf_dw(high)))
                high = high + hf_feat  # local residual within frequency branch
            
            # ---- Step 3: Triple Gating ----
            # Ensure scalar_gate is on correct device
            scalar_gate_val = self.scalar_gate.to(device)
            _scalar_val = torch.sigmoid(scalar_gate_val)
            g_scalar = _scalar_val.view(1) if _scalar_val.dim() > 0 else _scalar_val.unsqueeze(0)
            
            g_channel = self.channel_gate(x)
            # g_spatial already computed above for all modes (and size matches x)
            # Ensure g_scalar has correct shape [B, c, H, W] for broadcasting
            gate = g_scalar.view(1, 1, 1, 1) * g_channel * g_spatial  # [B, c, H, W]
            
            # ---- Step 4: Output (zero-init => early training enhanced ≈ 0) ----
            enhanced = self.out_proj(gate * high)
            
            # Monitoring
            self.last_gate_info = {
                'scalar': g_scalar.item(),
                'channel_mean': g_channel.mean().item(),
                'spatial_mean': g_spatial.mean().item(),
                'enhanced_norm': enhanced.norm().item() / (x.numel() / x.shape[1]) if x.numel() > 0 else 0.0
            }
            
            return enhanced

# ================= Original MambaIR Components =================

class ChannelAttention(nn.Module):
    def __init__(self, num_feat, squeeze_factor=16):
        super(ChannelAttention, self).__init__()
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(num_feat, num_feat // squeeze_factor, 1, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_feat // squeeze_factor, num_feat, 1, padding=0),
            nn.Sigmoid())

    def forward(self, x):
        y = self.attention(x)
        return x * y


class CAB(nn.Module):
    def __init__(self, num_feat, is_light_sr=False, compress_ratio=3, squeeze_factor=30):
        super(CAB, self).__init__()
        if is_light_sr:
            compress_ratio = 2
            self.cab = nn.Sequential(
                nn.Conv2d(num_feat, num_feat // compress_ratio, 1, 1, 0),
                nn.Conv2d(num_feat // compress_ratio, num_feat // compress_ratio, 3, 1, 1,
                          groups=num_feat // compress_ratio),
                nn.GELU(),
                nn.Conv2d(num_feat // compress_ratio, num_feat, 1, 1, 0),
                nn.Conv2d(num_feat, num_feat, 3, 1, padding=2, groups=num_feat, dilation=2),
                ChannelAttention(num_feat, squeeze_factor)
            )
        else:
            self.cab = nn.Sequential(
                nn.Conv2d(num_feat, num_feat // compress_ratio, 3, 1, 1),
                nn.GELU(),
                nn.Conv2d(num_feat // compress_ratio, num_feat, 3, 1, 1),
                ChannelAttention(num_feat, squeeze_factor)
            )

    def forward(self, x):
        return self.cab(x)


class SS2D(nn.Module):
    def __init__(
            self,
            d_model,
            d_state=16,
            d_conv=3,
            expand=2.,
            dt_rank="auto",
            dt_min=0.001,
            dt_max=0.1,
            dt_init="random",
            dt_scale=1.0,
            dt_init_floor=1e-4,
            dropout=0.,
            conv_bias=True,
            bias=False,
            device=None,
            dtype=None,
            **kwargs,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        self.conv2d = nn.Conv2d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            groups=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            padding=(d_conv - 1) // 2,
            **factory_kwargs,
        )
        self.act = nn.SiLU()

        self.x_proj = (
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
        )
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0))
        del self.x_proj

        self.dt_projs = (
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                         **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                         **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                         **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                         **factory_kwargs),
        )
        self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in self.dt_projs], dim=0))
        self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs], dim=0))
        del self.dt_projs

        self.A_logs = self.A_log_init(self.d_state, self.d_inner, copies=4, merge=True)
        self.Ds = self.D_init(self.d_inner, copies=4, merge=True)

        self.selective_scan = selective_scan_fn

        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else None

    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1,
                dt_init_floor=1e-4, **factory_kwargs):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)
        dt_init_std = dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        dt_proj.bias._no_reinit = True
        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=1, device=None, merge=True):
        A = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=d_inner,
        ).contiguous()
        A_log = torch.log(A)
        if copies > 1:
            A_log = repeat(A_log, "d n -> r d n", r=copies)
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=1, device=None, merge=True):
        D = torch.ones(d_inner, device=device)
        if copies > 1:
            D = repeat(D, "n1 -> r n1", r=copies)
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)
        D._no_weight_decay = True
        return D

    def forward_core(self, x: torch.Tensor):
        B, C, H, W = x.shape
        L = H * W
        K = 4
        x_hwwh = torch.stack([x.view(B, -1, L), torch.transpose(x, dim0=2, dim1=3).contiguous().view(B, -1, L)],
                             dim=1).view(B, 2, -1, L)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)
        xs = xs.float().view(B, -1, L)
        dts = dts.contiguous().float().view(B, -1, L)
        Bs = Bs.float().view(B, K, -1, L)
        Cs = Cs.float().view(B, K, -1, L)
        Ds = self.Ds.float().view(-1)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1)

        out_y = self.selective_scan(
            xs, dts,
            As, Bs, Cs, Ds, z=None,
            delta_bias=dt_projs_bias,
            delta_softplus=True,
            return_last_state=False,
        ).view(B, K, -1, L)

        inv_y = torch.flip(out_y[:, 2:4], dims=[-1]).view(B, 2, -1, L)
        wh_y = torch.transpose(out_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
        invwh_y = torch.transpose(inv_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)

        return out_y[:, 0], inv_y[:, 0], wh_y, invwh_y

    def forward(self, x: torch.Tensor, **kwargs):
        B, H, W, C = x.shape
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)

        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.act(self.conv2d(x))
        y1, y2, y3, y4 = self.forward_core(x)
        y = y1 + y2 + y3 + y4
        y = torch.transpose(y, dim0=1, dim1=2).contiguous().view(B, H, W, -1)
        y = self.out_norm(y)
        y = y * F.silu(z)
        out = self.out_proj(y)
        if self.dropout is not None:
            out = self.dropout(out)
        return out


class VSSBlock(nn.Module):
    def __init__(
            self,
            hidden_dim: int = 0,
            drop_path: float = 0,
            norm_layer: Callable[..., torch.nn.Module] = partial(nn.LayerNorm, eps=1e-6),
            attn_drop_rate: float = 0,
            d_state: int = 16,
            expand: float = 2.,
            is_light_sr: bool = False,
            **kwargs,
    ):
        super().__init__()
        self.ln_1 = norm_layer(hidden_dim)
        self.self_attention = SS2D(d_model=hidden_dim, d_state=d_state, expand=expand,
                                   dropout=attn_drop_rate, **kwargs)
        self.drop_path = DropPath(drop_path)
        self.skip_scale = nn.Parameter(torch.ones(hidden_dim))
        self.conv_blk = CAB(hidden_dim, is_light_sr)
        self.ln_2 = nn.LayerNorm(hidden_dim)
        self.skip_scale2 = nn.Parameter(torch.ones(hidden_dim))

    def forward(self, input, x_size):
        B, L, C = input.shape
        input = input.view(B, *x_size, C).contiguous()
        x = self.ln_1(input)
        x = input * self.skip_scale + self.drop_path(self.self_attention(x))
        x = x * self.skip_scale2 + self.conv_blk(
            self.ln_2(x).permute(0, 3, 1, 2).contiguous()).permute(0, 2, 3, 1).contiguous()
        x = x.view(B, -1, C).contiguous()
        return x


class BasicLayer(nn.Module):
    def __init__(self,
                 dim,
                 input_resolution,
                 depth,
                 drop_path=0.,
                 d_state=16,
                 mlp_ratio=2.,
                 norm_layer=nn.LayerNorm,
                 downsample=None,
                 use_checkpoint=False,
                 is_light_sr=False):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.mlp_ratio = mlp_ratio
        self.use_checkpoint = use_checkpoint

        self.blocks = nn.ModuleList()
        for i in range(depth):
            self.blocks.append(VSSBlock(
                hidden_dim=dim,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=nn.LayerNorm,
                attn_drop_rate=0,
                d_state=d_state,
                expand=self.mlp_ratio,
                input_resolution=input_resolution,
                is_light_sr=is_light_sr))

        if downsample is not None:
            self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x, x_size):
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x, x_size)
            else:
                x = blk(x, x_size)
        if self.downsample is not None:
            x = self.downsample(x)
        return x

    def flops(self):
        flops = 0
        for blk in self.blocks:
            flops += blk.flops()
        if self.downsample is not None:
            flops += self.downsample.flops()
        return flops


class ResidualGroup(nn.Module):
    def __init__(self,
                 dim,
                 input_resolution,
                 depth,
                 d_state=16,
                 mlp_ratio=4.,
                 drop_path=0.,
                 norm_layer=nn.LayerNorm,
                 downsample=None,
                 use_checkpoint=False,
                 img_size=None,
                 patch_size=None,
                 resi_connection='1conv',
                 is_light_sr=False,
                 use_freq=True,
                 freq_mode='directional'):
        super(ResidualGroup, self).__init__()

        self.dim = dim
        self.input_resolution = input_resolution
        self.use_freq = use_freq
        self.freq_mode = freq_mode

        # 1. Spatial main path (Mamba stack)
        self.residual_group = BasicLayer(
            dim=dim,
            input_resolution=input_resolution,
            depth=depth,
            d_state=d_state,
            mlp_ratio=mlp_ratio,
            drop_path=drop_path,
            norm_layer=norm_layer,
            downsample=downsample,
            use_checkpoint=use_checkpoint,
            is_light_sr=is_light_sr)

        # 2. Tail convolution
        if resi_connection == '1conv':
            self.conv = nn.Conv2d(dim, dim, 3, 1, 1)
        elif resi_connection == '3conv':
            self.conv = nn.Sequential(
                nn.Conv2d(dim, dim // 4, 3, 1, 1), nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(dim // 4, dim // 4, 1, 1, 0), nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(dim // 4, dim, 3, 1, 1))

        self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size,
                                      in_chans=0, embed_dim=dim, norm_layer=None)
        self.patch_unembed = PatchUnEmbed(img_size=img_size, patch_size=patch_size,
                                          in_chans=0, embed_dim=dim, norm_layer=None)

        # 3. Detail-aware frequency branch
        if self.use_freq:
            self.freq_enhance = DetailFrequencyEnhance(dim=dim, freq_mode=freq_mode)
        else:
            self.freq_enhance = None

    def forward(self, x, x_size):
        shortcut = x
        
        # 1. Mamba main path
        spatial_out_seq = self.residual_group(x, x_size)
        space_spatial = self.patch_unembed(spatial_out_seq, x_size)  # [B, C, H, W]
        
        # 2. Detail-aware frequency enhancement
        if self.freq_enhance is not None:
            # Compute DETAIL = what the spatial branch newly learned
            token_spatial = self.patch_unembed(shortcut, x_size)  # [B, C, H, W]
            detail = space_spatial - token_spatial  # [B, C, H, W]
            
            # Enhance only the detail residual in frequency domain
            enhanced_detail = self.freq_enhance(detail)
            
            # Add enhanced detail back to spatial output
            enhanced = space_spatial + enhanced_detail
        else:
            enhanced = space_spatial
        
        # 3. Tail conv + residual connection
        out = self.patch_embed(self.conv(enhanced)) + shortcut
        return out

    def flops(self):
        flops = 0
        flops += self.residual_group.flops()
        h, w = self.input_resolution
        flops += h * w * self.dim * self.dim * 9
        
        if self.use_freq:
            # Frequency branch FLOPs (approximate)
            if self.freq_mode == 'directional':
                # 3x depthwise Sobel + dir_fuse 1x1
                flops += 3 * h * w * self.dim * 9
                flops += h * w * self.dim * 3 * self.dim
                # hf_dw + hf_pw
                flops += h * w * self.dim * 9 + h * w * self.dim * self.dim
            elif self.freq_mode == 'laplacian':
                flops += h * w * self.dim * 9  # gaussian low-pass
                flops += h * w * self.dim * 9 + h * w * self.dim * self.dim
            elif self.freq_mode == 'dwt':
                flops += (h // 2) * (w // 2) * (3 * self.dim) * 9  # hf_dw at half res
                flops += (h // 2) * (w // 2) * (3 * self.dim) * self.dim  # hf_pw
            # out_proj 1x1
            flops += h * w * self.dim * self.dim
        
        flops += self.patch_embed.flops()
        flops += self.patch_unembed.flops()
        return flops


class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)
        if self.norm is not None:
            x = self.norm(x)
        return x

    def flops(self):
        flops = 0
        h, w = self.img_size
        if self.norm is not None:
            flops += h * w * self.embed_dim
        return flops


class PatchUnEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]
        self.in_chans = in_chans
        self.embed_dim = embed_dim

    def forward(self, x, x_size):
        x = x.transpose(1, 2).view(x.shape[0], self.embed_dim, x_size[0], x_size[1])
        return x

    def flops(self):
        return 0


class UpsampleOneStep(nn.Sequential):
    def __init__(self, scale, num_feat, num_out_ch):
        self.num_feat = num_feat
        m = []
        m.append(nn.Conv2d(num_feat, (scale ** 2) * num_out_ch, 3, 1, 1))
        m.append(nn.PixelShuffle(scale))
        super(UpsampleOneStep, self).__init__(*m)


class Upsample(nn.Sequential):
    def __init__(self, scale, num_feat):
        m = []
        if (scale & (scale - 1)) == 0:
            for _ in range(int(math.log(scale, 2))):
                m.append(nn.Conv2d(num_feat, 4 * num_feat, 3, 1, 1))
                m.append(nn.PixelShuffle(2))
        elif scale == 3:
            m.append(nn.Conv2d(num_feat, 9 * num_feat, 3, 1, 1))
            m.append(nn.PixelShuffle(3))
        else:
            raise ValueError(f'scale {scale} is not supported.')
        super(Upsample, self).__init__(*m)


@ARCH_REGISTRY.register()
class MambaIR(nn.Module):
    def __init__(self,
                 img_size=64,
                 patch_size=1,
                 in_chans=3,
                 embed_dim=96,
                 depths=(6, 6, 6, 6),
                 drop_rate=0.,
                 d_state=16,
                 mlp_ratio=2.,
                 drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm,
                 patch_norm=True,
                 use_checkpoint=False,
                 upscale=2,
                 img_range=1.,
                 upsampler='',
                 resi_connection='1conv',
                 freq_mode='directional',  # 'directional' | 'laplacian' | 'dwt' | None
                 freq_layers='last_half',  # 'last_half' | 'all' | 'last_one'
                 **kwargs):
        super(MambaIR, self).__init__()
        num_in_ch = in_chans
        num_out_ch = in_chans
        num_feat = 64
        self.img_range = img_range
        if in_chans == 3:
            rgb_mean = (0.4488, 0.4371, 0.4040)
            self.register_buffer('mean', torch.Tensor(rgb_mean).view(1, 3, 1, 1))
        else:
            self.register_buffer('mean', torch.zeros(1, 1, 1, 1))
        self.upscale = upscale
        self.upsampler = upsampler
        self.mlp_ratio = mlp_ratio
        self.conv_first = nn.Conv2d(num_in_ch, embed_dim, 3, 1, 1)

        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.patch_norm = patch_norm
        self.num_features = embed_dim
        self.freq_mode = freq_mode

        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=embed_dim,
            embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        num_patches = self.patch_embed.num_patches
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution

        self.patch_unembed = PatchUnEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=embed_dim,
            embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)

        self.pos_drop = nn.Dropout(p=drop_rate)
        self.is_light_sr = True if self.upsampler == 'pixelshuffledirect' else False
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        # Build Residual Groups with configurable frequency enhancement
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            # Determine which layers use frequency branch
            if freq_layers == 'last_half':
                use_freq = (i_layer >= self.num_layers // 2)
            elif freq_layers == 'all':
                use_freq = True
            elif freq_layers == 'last_one':
                use_freq = (i_layer == self.num_layers - 1)
            else:
                use_freq = False

            layer = ResidualGroup(
                dim=embed_dim,
                input_resolution=(patches_resolution[0], patches_resolution[1]),
                depth=depths[i_layer],
                d_state=d_state,
                mlp_ratio=self.mlp_ratio,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                norm_layer=norm_layer,
                downsample=None,
                use_checkpoint=use_checkpoint,
                img_size=img_size,
                patch_size=patch_size,
                resi_connection=resi_connection,
                is_light_sr=self.is_light_sr,
                use_freq=use_freq,
                freq_mode=freq_mode if use_freq else 'directional'  # dummy when not used
            )
            self.layers.append(layer)

        # Print config once
        for i, layer in enumerate(self.layers):
            print(f"[MambaIR-v6] Layer {i}: use_freq={layer.use_freq}, mode={freq_mode if layer.use_freq else 'N/A'}, depth={depths[i]}")

        self.norm = norm_layer(self.num_features)

        if resi_connection == '1conv':
            self.conv_after_body = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1)
        elif resi_connection == '3conv':
            self.conv_after_body = nn.Sequential(
                nn.Conv2d(embed_dim, embed_dim // 4, 3, 1, 1), nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(embed_dim // 4, embed_dim // 4, 1, 1, 0), nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(embed_dim // 4, embed_dim, 3, 1, 1))

        if self.upsampler == 'pixelshuffle':
            self.conv_before_upsample = nn.Sequential(
                nn.Conv2d(embed_dim, num_feat, 3, 1, 1), nn.LeakyReLU(inplace=True))
            self.upsample = Upsample(upscale, num_feat)
            self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        elif self.upsampler == 'pixelshuffledirect':
            self.upsample = UpsampleOneStep(upscale, embed_dim, num_out_ch)
        else:
            self.conv_last = nn.Conv2d(embed_dim, num_out_ch, 3, 1, 1)

        self.apply(self._init_weights)
        self._init_residual_zeros()

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def _init_residual_zeros(self):
        """Initialize pre-upsampling conv layers to near-zero for stable residual learning."""
        modules_to_init = []
        if hasattr(self, 'conv_after_body'):
            modules_to_init.append(self.conv_after_body)
        if hasattr(self, 'conv_before_upsample'):
            modules_to_init.append(self.conv_before_upsample)
        if self.upsampler == 'pixelshuffle':
            modules_to_init.append(self.conv_last)
        elif self.upsampler == 'pixelshuffledirect':
            for m in self.upsample.modules():
                if isinstance(m, nn.Conv2d):
                    modules_to_init.append(m)
                    break
        else:
            modules_to_init.append(self.conv_last)

        for m in modules_to_init:
            if isinstance(m, nn.Sequential):
                for sub_m in m.modules():
                    if isinstance(sub_m, nn.Conv2d):
                        nn.init.normal_(sub_m.weight, mean=0, std=0.001)
                        if sub_m.bias is not None:
                            nn.init.zeros_(sub_m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0, std=0.001)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'absolute_pos_embed'}

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'relative_position_bias_table'}

    def forward_features(self, x):
        x_size = (x.shape[2], x.shape[3])
        x = self.patch_embed(x)
        x = self.pos_drop(x)
        for layer in self.layers:
            x = layer(x, x_size)
        x = self.norm(x)
        x = self.patch_unembed(x, x_size)
        return x

    def forward(self, x):
        # Step 1: Bicubic base (in normalized domain)
        if self.upscale > 1:
            base_raw = F.interpolate(x, scale_factor=self.upscale, mode='bicubic', align_corners=False)
        else:
            base_raw = x

        self.mean = self.mean.type_as(x)
        base = (base_raw - self.mean) * self.img_range
        x_norm = (x - self.mean) * self.img_range

        # Step 2: Network body (normalized domain)
        if self.upsampler == 'pixelshuffle':
            out = self.conv_first(x_norm)
            out = self.conv_after_body(self.forward_features(out)) + out
            out = self.conv_before_upsample(out)
            out = self.conv_last(self.upsample(out))
        elif self.upsampler == 'pixelshuffledirect':
            out = self.conv_first(x_norm)
            out = self.conv_after_body(self.forward_features(out)) + out
            out = self.upsample(out)
        else:
            # Denoising / upscale == 1
            out_first = self.conv_first(x_norm)
            res = self.conv_after_body(self.forward_features(out_first)) + out_first
            out = x_norm + self.conv_last(res)

        # Step 3: Add bicubic base ONLY for SR (upscale > 1)
        if self.upscale > 1:
            out = out + base

        # Step 4: De-normalization to [0, 1]
        out = out / self.img_range + self.mean
        return out

    def flops(self):
        flops = 0
        h, w = self.patches_resolution
        flops += h * w * 3 * self.embed_dim * 9
        flops += self.patch_embed.flops()
        for layer in self.layers:
            flops += layer.flops()
        if hasattr(self, 'conv_after_body'):
            if isinstance(self.conv_after_body, nn.Sequential):
                flops += h * w * self.embed_dim * self.embed_dim * 9 * 3  # approx for 3conv
            else:
                flops += h * w * self.embed_dim * self.embed_dim * 9
        if self.upsampler == 'pixelshuffle':
            flops += h * w * self.embed_dim * 64 * 9
            flops += self.upsample.flops()
        elif self.upsampler == 'pixelshuffledirect':
            flops += h * w * self.embed_dim * 3 * 9  # approx
        return flops
