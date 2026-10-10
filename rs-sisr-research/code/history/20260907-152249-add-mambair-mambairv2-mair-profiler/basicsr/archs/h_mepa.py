"""Lightweight heterogeneous experts and routing for pre-attention SR."""

from typing import Optional, Tuple, Union

import torch
from torch import Tensor, nn
from torch.nn import functional as F


__all__ = [
    "DirectionalDetailExpert",
    "GlobalContentRouter",
    "HeterogeneousExpertMixer",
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


class GlobalContentRouter(nn.Module):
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

    def forward(self, x: Tensor) -> Tensor:
        return self.gate(x).flatten(1)


class HeterogeneousExpertMixer(nn.Module):
    def __init__(
        self,
        dim: int,
        expert_width: int,
        rank: int,
        router_hidden: int,
    ):
        super().__init__()
        _validate_dims(dim, expert_width, rank)
        if router_hidden <= 0:
            raise ValueError("router_hidden must be positive.")
        self.router = GlobalContentRouter(dim, router_hidden)
        self.experts = nn.ModuleList([
            DirectionalDetailExpert(dim, expert_width),
            LowRankContextExpert(dim, expert_width, rank),
            MultiScaleStructureExpert(dim, expert_width),
        ])
        self.out_scale = nn.Parameter(torch.ones(1) * 0.001)

    def forward(
        self,
        x: Tensor,
        return_guidance: bool = False,
    ) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        probabilities = self.router(x)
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
