"""Lightweight heterogeneous experts and routing for pre-attention SR."""

from typing import Optional, Tuple, Union

import torch
from torch import Tensor, nn
from torch.nn import functional as F


__all__ = [
    "ContentProgressRouter",
    "DirectionalDetailExpert",
    "HeterogeneousExpertMixer",
    "LegacyGAPRouter",
    "LowRankContextExpert",
    "MultiScaleStructureExpert",
]


def _validate_dims(dim: int, hidden_dim: int, rank: Optional[int] = None) -> None:
    if dim <= 0 or hidden_dim <= 0:
        raise ValueError("dim and hidden_dim must be positive.")
    if rank is not None and (rank <= 0 or rank > hidden_dim):
        raise ValueError("rank must be positive and not exceed hidden_dim.")


class DirectionalDetailExpert(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        _validate_dims(dim, hidden_dim)
        self.input_projection = nn.Conv2d(dim, hidden_dim, 1)
        self.horizontal = nn.Conv2d(
            hidden_dim, hidden_dim, (1, 7), padding=(0, 3), groups=hidden_dim
        )
        self.vertical = nn.Conv2d(
            hidden_dim, hidden_dim, (7, 1), padding=(3, 0), groups=hidden_dim
        )
        self.mix = nn.Conv2d(2 * hidden_dim, hidden_dim, 1)
        self.output_projection = nn.Conv2d(hidden_dim, dim, 1)
        self.activation = nn.GELU()

    def forward(self, x: Tensor) -> Tensor:
        z = self.activation(self.input_projection(x))
        detail = torch.cat((self.horizontal(z), self.vertical(z)), dim=1)
        return self.output_projection(z + self.activation(self.mix(detail)))


class LowRankContextExpert(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, rank: int):
        super().__init__()
        _validate_dims(dim, hidden_dim, rank)
        self.input_projection = nn.Conv2d(dim, hidden_dim, 1)
        self.rank_down = nn.Conv2d(hidden_dim, rank, 1)
        self.rank_up = nn.Conv2d(rank, hidden_dim, 1)
        self.output_projection = nn.Conv2d(hidden_dim, dim, 1)
        self.activation = nn.GELU()

    def forward(self, x: Tensor) -> Tensor:
        z = self.activation(self.input_projection(x))
        context = F.adaptive_avg_pool2d(z, 1)
        context = self.activation(self.rank_down(context))
        gate = torch.sigmoid(self.rank_up(context))
        return self.output_projection(z * (1 + gate))


class MultiScaleStructureExpert(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        _validate_dims(dim, hidden_dim)
        self.input_projection = nn.Conv2d(dim, hidden_dim, 1)
        self.scales = nn.ModuleList([
            nn.Conv2d(
                hidden_dim, hidden_dim, 3,
                padding=dilation, dilation=dilation, groups=hidden_dim,
            )
            for dilation in (1, 2, 3)
        ])
        self.mix = nn.Conv2d(3 * hidden_dim, hidden_dim, 1)
        self.output_projection = nn.Conv2d(hidden_dim, dim, 1)
        self.activation = nn.GELU()

    def forward(self, x: Tensor) -> Tensor:
        z = self.activation(self.input_projection(x))
        structures = torch.cat([branch(z) for branch in self.scales], dim=1)
        return self.output_projection(z + self.activation(self.mix(structures)))


class LegacyGAPRouter(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        _validate_dims(dim, hidden_dim)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, hidden_dim, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, 3, 1),
            nn.Softmax(dim=1),
        )

    def forward(self, x: Tensor, group_residual: Tensor) -> Tensor:
        if x.shape != group_residual.shape:
            raise ValueError("x and group_residual must have identical shapes.")
        return self.gate(x).flatten(1)


class ContentProgressRouter(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        _validate_dims(dim, hidden_dim)
        self.dim = dim
        self.content_norm = nn.LayerNorm(dim)
        self.content_projection = nn.Linear(dim, hidden_dim)
        self.progress_norm = nn.LayerNorm(dim)
        self.progress_projection = nn.Linear(dim, hidden_dim)
        self.activation = nn.GELU()
        self.logit_head = nn.Linear(hidden_dim, 3)
        self.logit_head._h_mepa_router_output = True
        nn.init.trunc_normal_(self.logit_head.weight, std=1e-3)
        nn.init.zeros_(self.logit_head.bias)

    def forward(self, x: Tensor, group_residual: Tensor) -> Tensor:
        if x.ndim != 4 or x.shape[1] != self.dim:
            raise ValueError("x must have shape [B,{},H,W].".format(self.dim))
        if group_residual.shape != x.shape:
            raise ValueError("x and group_residual must have identical shapes.")
        content = self.content_norm(x.mean(dim=(-2, -1)))
        progress = self.progress_norm(group_residual.abs().mean(dim=(-2, -1)))
        hidden = self.content_projection(content) + self.progress_projection(progress)
        return torch.softmax(self.logit_head(self.activation(hidden)), dim=1)


class HeterogeneousExpertMixer(nn.Module):
    _router_types = frozenset({"legacy_gap", "content_progress"})

    def __init__(
        self,
        dim: int,
        expert_width: int,
        rank: int,
        router_hidden: int,
        router_type: str = "content_progress",
    ):
        super().__init__()
        _validate_dims(dim, expert_width, rank)
        if router_hidden <= 0:
            raise ValueError("router_hidden must be positive.")
        if router_type not in self._router_types:
            raise ValueError("Unknown router_type: {!r}.".format(router_type))
        router_class = (
            LegacyGAPRouter
            if router_type == "legacy_gap"
            else ContentProgressRouter
        )
        self.router_type = router_type
        self.router = router_class(dim, router_hidden)
        self.experts = nn.ModuleList([
            DirectionalDetailExpert(dim, expert_width),
            LowRankContextExpert(dim, expert_width, rank),
            MultiScaleStructureExpert(dim, expert_width),
        ])
        self.out_scale = nn.Parameter(torch.ones(1) * 0.001)

    def forward(
        self,
        x: Tensor,
        group_residual: Tensor,
        return_guidance: bool = False,
    ) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        probabilities = self.router(x, group_residual)
        expert_outputs = tuple(expert(x) for expert in self.experts)
        mixed = probabilities[:, 0, None, None, None] * expert_outputs[0]
        for index, expert_output in enumerate(expert_outputs[1:], start=1):
            mixed = mixed + probabilities[:, index, None, None, None] * expert_output
        output = x + self.out_scale * mixed
        if not return_guidance:
            return output
        energies = torch.stack(
            tuple(
                expert_output.abs().mean(dim=(1, 2, 3))
                for expert_output in expert_outputs
            ),
            dim=1,
        )
        raw = probabilities * energies
        eps = torch.finfo(raw.dtype).eps
        contributions = (
            raw + eps * probabilities
        ) / (raw.sum(1, keepdim=True) + eps)
        return output, torch.cat((probabilities, contributions), dim=1)
