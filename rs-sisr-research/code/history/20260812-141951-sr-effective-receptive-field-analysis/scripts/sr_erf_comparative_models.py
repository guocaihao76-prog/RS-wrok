"""Exact model factories used by the comparative SR ERF experiment.

The source repositories and checkpoints remain external to this paper-staging
worktree.  Paths are supplied by the manifest so the provenance record retains
the actual assets used for each measurement.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F


def _prepend(path: str) -> None:
    value = str(Path(path).resolve())
    if value not in sys.path:
        sys.path.insert(0, value)


class StrictExternalStateWrapper(torch.nn.Module):
    """Keep an external checkpoint's unprefixed keys while enforcing strict load."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def load_state_dict(self, state_dict, strict: bool = True):
        # Bypass external projects that override load_state_dict without returning
        # PyTorch's incompatibility report (notably the original EDSR code).
        return torch.nn.Module.load_state_dict(self.model, state_dict, strict=strict)


def build_edsr(source_root: str) -> torch.nn.Module:
    _prepend(str(Path(source_root) / "src"))
    from model.edsr import EDSR

    args = SimpleNamespace(
        scale=[4], n_resblocks=16, n_feats=64, rgb_range=1,
        n_colors=3, res_scale=1,
    )
    return StrictExternalStateWrapper(EDSR(args))


def build_rdn(source_root: str) -> torch.nn.Module:
    _prepend(str(Path(source_root) / "src"))
    from model.rdn import RDN

    args = SimpleNamespace(
        scale=[4], G0=64, RDNkSize=3, RDNconfig="B", n_colors=3,
    )
    return RDN(args)


def build_swinir(source_root: str) -> torch.nn.Module:
    _prepend(source_root)
    from models.network_swinir import SwinIR

    return SwinIR(
        upscale=4, in_chans=3, img_size=64, window_size=8, img_range=1.0,
        depths=[6, 6, 6, 6, 6, 6], embed_dim=180,
        num_heads=[6, 6, 6, 6, 6, 6], mlp_ratio=2,
        upsampler="pixelshuffle", resi_connection="1conv",
    )


def build_rgt(source_root: str) -> torch.nn.Module:
    source = Path(source_root) / "basicsr" / "archs" / "rgt_arch.py"
    specification = importlib.util.spec_from_file_location("sr_erf_external_rgt_arch", source)
    if specification is None or specification.loader is None:
        raise ImportError("cannot load RGT architecture from {}".format(source))
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module.RGT(
        upscale=4, in_chans=3, img_size=64, img_range=1.0,
        depth=[6, 6, 6, 6, 6, 6, 6, 6], embed_dim=180,
        num_heads=[6, 6, 6, 6, 6, 6, 6, 6], mlp_ratio=2,
        resi_connection="1conv", split_size=[8, 32], c_ratio=0.5,
    )


class FATInferenceWrapper(StrictExternalStateWrapper):
    """Reproduce FAT's official normalization and differentiable padding."""

    def __init__(self, model: torch.nn.Module, scale: int = 4, multiple: int = 12):
        super().__init__(model)
        self.scale = scale
        self.multiple = multiple

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        height, width = x.shape[-2:]
        pad_h = (self.multiple - height % self.multiple) % self.multiple
        pad_w = (self.multiple - width % self.multiple) % self.multiple
        normalized = x.mul(2.0).sub(1.0)
        if pad_h or pad_w:
            mode = "reflect" if height > 1 and width > 1 else "replicate"
            normalized = F.pad(normalized, (0, pad_w, 0, pad_h), mode=mode)
        output = self.model(normalized)
        output = output[..., : height * self.scale, : width * self.scale]
        return output.add(1.0).mul(0.5)


def build_fat(source_root: str) -> torch.nn.Module:
    _prepend(source_root)
    from models.FAT import FAT

    return FATInferenceWrapper(FAT(input_size=64, scale=4))
