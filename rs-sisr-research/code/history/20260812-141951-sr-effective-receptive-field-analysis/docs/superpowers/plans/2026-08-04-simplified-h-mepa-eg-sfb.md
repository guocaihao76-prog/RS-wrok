# Simplified H-MEPA + EG-SFB Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a distinct H-MEPA + EG-SFB remote-sensing x4 super-resolution candidate that replaces only MEPA's three experts and GAP Gate while preserving the validated pre-attention backbone and EG-SFB data flow.

**Architecture:** Add a focused `h_mepa.py` primitive layer containing three dense heterogeneous experts, an exact legacy-GAP ablation Router, the formal content-progress Router, and telemetry-producing fusion. Integrate it through a distinct `HMEPAPreAttention` path and registered `HMEPAEGSFBSR` network while reusing the existing PFA, ConvFFN, group aggregation, EG-SFB, and reconstruction implementations.

**Tech Stack:** Python 3.10, PyTorch 2.5, BasicSR registry/configuration, pytest, PyYAML, existing CUDA `ops_smm`, Git worktrees.

## Global Constraints

- Work only in the isolated branch `codex/20260804-111337-simplified-h-mepa-eg-sfb`, based on `83464be21d731610e444a94fbf9c09ae2fcfd8fa`.
- Keep group depths `[4, 4, 4, 6, 6, 6]`, embedding width `180`, 30 pre-attention mixtures, six EG-SFB tails, x4 PixelShuffle, PFA, ConvFFN, and `out_scale=0.001` unchanged.
- The formal candidate uses `expert_width=22`, `rank=8`, `router_hidden=22`, and `router_type=content_progress`.
- All three experts execute once and are fused by the complete three-way softmax; do not add Top-k, masking, sparse dispatch, Haar/Sobel/DWT Router inputs, stage embeddings, shared experts, auxiliary losses, or new FFTs.
- Preserve telemetry `[p,q] -> [B,6]`, group population mean/std -> `[B,12]`, and the existing telemetry/group-residual interface to EG-SFB.
- Use `q=(p*energy + eps*p)/(sum(p*energy)+eps)` so zero-energy expert outputs remain normalized.
- Preserve legacy `EFMSR`, `MultiScaleMoEBlock`, `MoEPreAttention`, `conv`, `sfb`, and `mepa_guided_sfb` defaults and state-dict layouts.
- Add no runtime dependency and do not change the L1-only AID x4 420k protocol.
- Train every promoted candidate from iteration zero; no migrated MEPA expert/Gate checkpoint is a formal experiment.
- After implementation, update the project-root README, validate its managed version block, and generate a read-only server handoff; never upload automatically.

## File Structure

- Create `basicsr/archs/h_mepa.py`: heterogeneous experts, two Router variants, dense mixture, telemetry.
- Modify `basicsr/archs/efmsr_arch.py`: H-MEPA pre-attention adapter, group-anchor propagation, network arguments, `HMEPAEGSFBSR` registry entry, Router-head initialization protection.
- Preserve `basicsr/archs/sfb.py`: reuse `aggregate_mepa_guidance` and `MEPAGuidedSpatialFrequencyBlock` without implementation changes.
- Create `tests/test_h_mepa.py`: primitive, routing, telemetry, integration, regression, parameter, and config tests.
- Create `options/train/train_HMEPAEGSFBSR_AID_x4.yml`: formal content-progress candidate.
- Create `options/train/train_HMEPAEGSFBSR_LegacyRouter_AID_x4.yml`: heterogeneous-expert Router ablation.
- Create `options/test/test_HMEPAEGSFBSR_AID_x4.yml`: formal AID evaluation entry.
- Create `options/test/test_HMEPAEGSFBSR_LegacyRouter_AID_x4.yml`: Router-ablation evaluation entry.
- Create `planning-evidence/H-MEPA-EG-SFB/structural-verification.md`: exact commands, environment, metrics, parameter and runtime evidence.
- Modify `README.md`: complete per-version architecture, files, experiments, limitations, rollback, and server synchronization record.

---

### Task 1: Implement and verify the three heterogeneous experts

**Files:**
- Create: `basicsr/archs/h_mepa.py`
- Create: `tests/test_h_mepa.py`

**Interfaces:**
- Consumes: feature tensor `x: Tensor[B,C,H,W]`, `dim: int`, `hidden_dim: int`, and `rank: int` for the context expert.
- Produces: `DirectionalDetailExpert`, `LowRankContextExpert`, and `MultiScaleStructureExpert`; each returns `Tensor[B,C,H,W]`.

- [ ] **Step 1: Write failing expert shape, operator-role, parameter, and gradient tests**

Add the following imports and tests to `tests/test_h_mepa.py`:

```python
import pytest
import torch

from basicsr.archs.h_mepa import (
    DirectionalDetailExpert,
    LowRankContextExpert,
    MultiScaleStructureExpert,
)


def _parameter_count(module):
    return sum(parameter.numel() for parameter in module.parameters())


@pytest.mark.parametrize(
    ("factory", "expected_parameters"),
    [
        (lambda: DirectionalDetailExpert(180, 22), 9464),
        (lambda: LowRankContextExpert(180, 22, 8), 8504),
        (lambda: MultiScaleStructureExpert(180, 22), 10256),
    ],
)
def test_heterogeneous_experts_preserve_shape_parameters_and_gradients(
    factory, expected_parameters
):
    expert = factory()
    x = torch.randn(2, 180, 9, 11, requires_grad=True)
    output = expert(x)
    assert output.shape == x.shape
    assert torch.isfinite(output).all()
    assert _parameter_count(expert) == expected_parameters
    output.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_experts_have_the_declared_operator_roles():
    directional = DirectionalDetailExpert(180, 22)
    context = LowRankContextExpert(180, 22, 8)
    structure = MultiScaleStructureExpert(180, 22)
    assert directional.horizontal.kernel_size == (1, 7)
    assert directional.vertical.kernel_size == (7, 1)
    assert directional.horizontal.groups == 22
    assert context.rank_down.out_channels == 8
    assert context.rank_up.in_channels == 8
    assert [branch.dilation for branch in structure.scales] == [(1, 1), (2, 2), (3, 3)]
    assert all(branch.groups == 22 for branch in structure.scales)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: DirectionalDetailExpert(0, 22),
        lambda: LowRankContextExpert(180, 7, 8),
        lambda: MultiScaleStructureExpert(180, 0),
    ],
)
def test_experts_reject_invalid_dimensions(factory):
    with pytest.raises(ValueError):
        factory()
```

- [ ] **Step 2: Run the focused tests and verify the module is absent**

Run:

```powershell
python -m pytest tests/test_h_mepa.py -q
```

Expected: collection fails with `ModuleNotFoundError: No module named 'basicsr.archs.h_mepa'`.

- [ ] **Step 3: Implement dimension validation and the three experts**

Create `basicsr/archs/h_mepa.py` with these exact public structures:

```python
"""Lightweight heterogeneous experts and routing for pre-attention SR."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _validate_dims(dim: int, hidden_dim: int, rank: int | None = None) -> None:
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
```

Export the three class names through `__all__`. Do not add normalization,
dropout, a diversity loss, or another branch.

- [ ] **Step 4: Run the tests and verify the exact analytical counts**

Run:

```powershell
python -m pytest tests/test_h_mepa.py -q
```

Expected: all Task 1 tests pass, including parameter counts `9464`, `8504`, and `10256`.

- [ ] **Step 5: Commit the expert primitives**

```powershell
git add basicsr/archs/h_mepa.py tests/test_h_mepa.py
git commit -m "feat: add lightweight heterogeneous MEPA experts"
```

### Task 2: Implement the two Router modes, dense mixture, and telemetry

**Files:**
- Modify: `basicsr/archs/h_mepa.py`
- Modify: `tests/test_h_mepa.py`

**Interfaces:**
- Consumes: `x: Tensor[B,C,H,W]`, `group_residual: Tensor[B,C,H,W]`, and `router_type in {'legacy_gap', 'content_progress'}`.
- Produces: `LegacyGAPRouter.forward(x, group_residual) -> Tensor[B,3]`, `ContentProgressRouter.forward(x, group_residual) -> Tensor[B,3]`, and `HeterogeneousExpertMixer.forward(...) -> Tensor` or `(Tensor, Tensor[B,6])`.

- [ ] **Step 1: Append failing Router and mixture tests**

Append these imports and tests:

```python
from torch import nn

from basicsr.archs.h_mepa import (
    ContentProgressRouter,
    HeterogeneousExpertMixer,
    LegacyGAPRouter,
)


@pytest.mark.parametrize("router_type", ["legacy_gap", "content_progress"])
def test_routers_return_complete_three_way_probabilities(router_type):
    mixer = HeterogeneousExpertMixer(
        dim=12,
        expert_width=4,
        rank=2,
        router_hidden=4,
        router_type=router_type,
    )
    x = torch.randn(2, 12, 9, 11)
    residual = torch.randn_like(x)
    probabilities = mixer.router(x, residual)
    assert probabilities.shape == (2, 3)
    assert torch.isfinite(probabilities).all()
    assert torch.all(probabilities >= 0)
    assert torch.allclose(probabilities.sum(1), torch.ones(2), atol=1e-6)


def test_content_progress_router_has_exact_formal_parameter_budget():
    router = ContentProgressRouter(180, 22)
    assert _parameter_count(router) == 8753
    assert torch.count_nonzero(router.logit_head.bias) == 0
    assert router.logit_head.weight.std() < 0.005


def test_dense_mixer_preserves_shape_scale_and_normalized_telemetry():
    mixer = HeterogeneousExpertMixer(12, 4, 2, 4, "content_progress")
    assert torch.equal(mixer.out_scale.detach(), torch.tensor([0.001]))
    x = torch.randn(2, 12, 9, 11, requires_grad=True)
    residual = torch.randn_like(x)
    output, telemetry = mixer(x, residual, return_guidance=True)
    assert output.shape == x.shape
    assert telemetry.shape == (2, 6)
    assert torch.allclose(telemetry[:, :3].sum(1), torch.ones(2), atol=1e-6)
    assert torch.allclose(telemetry[:, 3:].sum(1), torch.ones(2), atol=1e-6)
    output.mean().backward()
    assert mixer.router.content_projection.weight.grad is not None
    assert all(expert.input_projection.weight.grad is not None for expert in mixer.experts)


def test_zero_energy_telemetry_falls_back_to_router_distribution():
    class ZeroExpert(nn.Module):
        def forward(self, x):
            return torch.zeros_like(x)

    mixer = HeterogeneousExpertMixer(12, 4, 2, 4, "content_progress")
    mixer.experts = nn.ModuleList([ZeroExpert(), ZeroExpert(), ZeroExpert()])
    x = torch.randn(2, 12, 8, 8)
    residual = torch.randn_like(x)
    probabilities = mixer.router(x, residual)
    output, telemetry = mixer(x, residual, return_guidance=True)
    assert torch.equal(output, x)
    assert torch.allclose(telemetry[:, 3:], probabilities, atol=1e-6)


def test_dense_mixer_evaluates_every_expert_exactly_once():
    mixer = HeterogeneousExpertMixer(12, 4, 2, 4, "content_progress")
    calls = [0, 0, 0]
    handles = [
        expert.register_forward_hook(
            lambda _m, _i, _o, index=index: calls.__setitem__(index, calls[index] + 1)
        )
        for index, expert in enumerate(mixer.experts)
    ]
    mixer(torch.randn(1, 12, 8, 8), torch.randn(1, 12, 8, 8), return_guidance=True)
    for handle in handles:
        handle.remove()
    assert calls == [1, 1, 1]


def test_formal_mixer_has_no_forbidden_routing_mechanisms():
    mixer = HeterogeneousExpertMixer(180, 22, 8, 22, "content_progress")
    names = " ".join(type(module).__name__.lower() for module in mixer.modules())
    assert "haar" not in names
    assert "topk" not in names
    assert "sharedexpert" not in names
    assert not hasattr(mixer, "temperature")
    assert _parameter_count(mixer) == 36978
```

- [ ] **Step 2: Run the new tests and verify missing Router symbols**

Run:

```powershell
python -m pytest tests/test_h_mepa.py -q
```

Expected: collection fails because `ContentProgressRouter`, `LegacyGAPRouter`, and `HeterogeneousExpertMixer` are not defined.

- [ ] **Step 3: Implement exact legacy and content-progress Routers**

Append to `basicsr/archs/h_mepa.py`:

```python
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
            raise ValueError(f"x must have shape [B,{self.dim},H,W].")
        if group_residual.shape != x.shape:
            raise ValueError("x and group_residual must have identical shapes.")
        content = self.content_norm(x.mean(dim=(-2, -1)))
        progress = self.progress_norm(group_residual.abs().mean(dim=(-2, -1)))
        hidden = self.content_projection(content) + self.progress_projection(progress)
        return torch.softmax(self.logit_head(self.activation(hidden)), dim=1)
```

The legacy Router must retain ReLU and the original four-layer Gate sequence so experiment C changes only the experts.

- [ ] **Step 4: Implement dense fusion and stable telemetry**

Append:

```python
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
            raise ValueError(f"Unknown router_type: {router_type!r}.")
        router_class = LegacyGAPRouter if router_type == "legacy_gap" else ContentProgressRouter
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
    ) -> Tensor | tuple[Tensor, Tensor]:
        probabilities = self.router(x, group_residual)
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1)
        mixed = (probabilities[:, :, None, None, None] * expert_outputs).sum(dim=1)
        output = x + self.out_scale * mixed
        if not return_guidance:
            return output
        energies = expert_outputs.abs().mean(dim=(2, 3, 4))
        raw = probabilities * energies
        eps = torch.finfo(raw.dtype).eps
        contributions = (raw + eps * probabilities) / (raw.sum(1, keepdim=True) + eps)
        return output, torch.cat((probabilities, contributions), dim=1)
```

Update `__all__` with the five new public classes. Do not implement a dispatch mode or return masked weights.

- [ ] **Step 5: Run tests and compile the primitive module**

```powershell
python -m py_compile basicsr/archs/h_mepa.py
python -m pytest tests/test_h_mepa.py -q
```

Expected: all Task 1-2 tests pass; formal mixer parameter count is exactly `36,978`, including the learned `out_scale`.

- [ ] **Step 6: Commit routing, fusion, and telemetry**

```powershell
git add basicsr/archs/h_mepa.py tests/test_h_mepa.py
git commit -m "feat: add content-progress H-MEPA routing"
```

### Task 3: Integrate H-MEPA before PFA and retain EG-SFB group guidance

**Files:**
- Modify: `basicsr/archs/efmsr_arch.py:742-861`
- Modify: `basicsr/archs/efmsr_arch.py:1064-1265`
- Modify: `basicsr/archs/efmsr_arch.py:1268-1435`
- Modify: `tests/test_h_mepa.py`

**Interfaces:**
- Consumes: `HeterogeneousExpertMixer`, group anchor `Tensor[B,N,C]`, existing PFA lists and EG-SFB tail arguments.
- Produces: `HMEPAPreAttention`, `HMEPAEGSFBSR`, and 30-block telemetry routed through the existing `[B,12]` group descriptor.

- [ ] **Step 1: Add dependency stubs and failing architecture tests**

At the top of `tests/test_h_mepa.py`, before importing `efmsr_arch`, add the
exact optional-dependency stubs used by the existing architecture tests:

```python
import sys
import types

fvcore = types.ModuleType("fvcore")
fvcore_nn = types.ModuleType("fvcore.nn")
fvcore_nn.parameter_count_table = lambda *args, **kwargs: ""
fvcore.nn = fvcore_nn
sys.modules.setdefault("fvcore", fvcore)
sys.modules.setdefault("fvcore.nn", fvcore_nn)

thop = types.ModuleType("thop")
thop.profile = lambda *args, **kwargs: (0, 0)
thop.clever_format = lambda values, *args, **kwargs: values
sys.modules.setdefault("thop", thop)
sys.modules.setdefault("smm_cuda", types.ModuleType("smm_cuda"))
```

Then import:

```python
from basicsr.archs.efmsr_arch import (
    EFMSR,
    FourierDynamicWindowAttention,
    HMEPAEGSFBSR,
    HMEPAPreAttention,
    MoEPreAttention,
)
from basicsr.archs.sfb import MEPAGuidedSpatialFrequencyBlock
```

Add this small-model helper and tests:

```python
DEPTHS = (4, 4, 4, 6, 6, 6)


def _small_h_mepa_model(router_type="content_progress", upscale=2):
    return HMEPAEGSFBSR(
        upscale=upscale,
        img_size=16,
        embed_dim=36,
        depths=DEPTHS,
        num_feat=8,
        window_size=16,
        num_heads=(3, 3, 3, 3, 3, 3),
        num_topk=(256,) * 15,
        conv_ffn_kernel_size=3,
        h_mepa_expert_width=6,
        h_mepa_rank=3,
        h_mepa_router_hidden=6,
        h_mepa_router_type=router_type,
        mepa_sfb_num_channel_groups=6,
        mepa_sfb_guidance_mode="full",
        mepa_sfb_detach_guidance=False,
    )


def test_h_mepa_network_has_exact_macro_structure_and_x4_shape():
    model = _small_h_mepa_model(upscale=4).eval()
    assert sum(isinstance(module, HMEPAPreAttention) for module in model.modules()) == 30
    assert sum(isinstance(module, MEPAGuidedSpatialFrequencyBlock) for module in model.modules()) == 6
    assert sum(isinstance(module, FourierDynamicWindowAttention) for module in model.modules()) == 0
    with torch.no_grad():
        output = model(torch.randn(1, 3, 16, 16))
    assert output.shape == (1, 3, 64, 64)


def test_h_mepa_executes_before_pfa_attention():
    model = _small_h_mepa_model().eval()
    block = model.groups[0].blocks[0].mepa_block
    events = []
    h1 = block.moe.register_forward_hook(lambda *_: events.append("h_mepa"))
    h2 = block.attn_win.register_forward_hook(lambda *_: events.append("pfa"))
    with torch.no_grad():
        model(torch.randn(1, 3, 16, 16))
    h1.remove()
    h2.remove()
    assert events[:2] == ["h_mepa", "pfa"]


def test_group_anchor_produces_zero_first_block_progress():
    model = _small_h_mepa_model().eval()
    residuals = []
    router = model.groups[0].blocks[0].mepa_block.moe.router
    original_forward = router.forward

    def capture(x, group_residual):
        residuals.append(group_residual.detach().clone())
        return original_forward(x, group_residual)

    router.forward = capture
    with torch.no_grad():
        model(torch.randn(1, 3, 16, 16))
    assert residuals and torch.count_nonzero(residuals[0]) == 0


def test_registered_candidate_rejects_architecture_drift():
    with pytest.raises(ValueError, match="all_mepa"):
        HMEPAEGSFBSR(all_mepa=False)
    with pytest.raises(ValueError, match="mepa_guided_sfb"):
        HMEPAEGSFBSR(all_mepa_group_tail="sfb")


def test_default_efmsr_still_uses_legacy_mepa():
    legacy = EFMSR(
        img_size=16,
        embed_dim=36,
        depths=DEPTHS,
        num_feat=8,
        window_size=16,
        num_heads=(3,) * 6,
        num_topk=(256,) * 15,
        all_mepa=True,
    )
    assert sum(isinstance(module, HMEPAPreAttention) for module in legacy.modules()) == 0
    assert sum(isinstance(module, MoEPreAttention) for module in legacy.modules()) == 30
```

- [ ] **Step 2: Run the architecture tests and verify missing registered classes**

```powershell
python -m pytest tests/test_h_mepa.py -q
```

Expected: collection fails because `HMEPAPreAttention` and `HMEPAEGSFBSR` are absent.

- [ ] **Step 3: Add the H-MEPA import and a narrow MoE application seam**

In `basicsr/archs/efmsr_arch.py`, import `HeterogeneousExpertMixer`. Refactor only the existing MEPA invocation inside `MoEPreAttention`:

```python
from basicsr.archs.h_mepa import HeterogeneousExpertMixer
```

Add to `MoEPreAttention`:

```python
def _apply_moe(self, moe_input, group_residual, return_moe_guidance):
    if return_moe_guidance:
        return self.moe(moe_input, return_guidance=True)
    return self.moe(moe_input), None
```

Extend its forward signature without changing existing argument order:

```python
def forward(
    self,
    x,
    pfa_list,
    x_size,
    params,
    return_moe_guidance: bool = False,
    group_anchor: Tensor | None = None,
):
```

Immediately after `shortcut = x`, compute an optional raw-token progress map:

```python
group_residual = None
if group_anchor is not None:
    if group_anchor.shape != shortcut.shape:
        raise ValueError("group_anchor and x must have identical shapes.")
    group_residual = (shortcut - group_anchor).view(b, h, w, c)
    group_residual = group_residual.permute(0, 3, 1, 2).contiguous()
```

Replace the original direct `self.moe(...)` branch with:

```python
x, moe_guidance = self._apply_moe(
    moe_input, group_residual, return_moe_guidance
)
```

Leave QKV, LePE, PFA W/SW attention, residual addition, Norm2, and ConvFFN lines byte-for-byte unchanged except for line movement required by this replacement.

- [ ] **Step 4: Add the distinct H-MEPA pre-attention adapter**

Place after `MoEPreAttention`:

```python
class HMEPAPreAttention(MoEPreAttention):
    def __init__(
        self,
        *args,
        expert_width: int,
        expert_rank: int,
        router_hidden: int,
        router_type: str,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.moe = HeterogeneousExpertMixer(
            self.dim,
            expert_width,
            expert_rank,
            router_hidden,
            router_type,
        )

    def _apply_moe(self, moe_input, group_residual, return_moe_guidance):
        if group_residual is None:
            raise ValueError("H-MEPA requires a group_anchor progress reference.")
        if return_moe_guidance:
            return self.moe(moe_input, group_residual, return_guidance=True)
        return self.moe(moe_input, group_residual), None
```

- [ ] **Step 5: Thread the variant and group anchor through existing wrappers**

Extend `MEPAOnlyBlock.__init__` and `AllMEPAGroup.__init__` with:

```python
mepa_variant: str = "legacy",
h_mepa_expert_width: int = 22,
h_mepa_rank: int = 8,
h_mepa_router_hidden: int = 22,
h_mepa_router_type: str = "content_progress",
```

Validate `mepa_variant in {'legacy', 'heterogeneous'}`. In `MEPAOnlyBlock`,
construct the common attention arguments once and select the class explicitly:

```python
if mepa_variant not in {"legacy", "heterogeneous"}:
    raise ValueError(f"Unknown mepa_variant: {mepa_variant!r}.")
block_class = HMEPAPreAttention if mepa_variant == "heterogeneous" else MoEPreAttention
block_kwargs = dict(
    dim=dim,
    block_id=block_id,
    layer_id=layer_id,
    input_resolution=input_resolution,
    num_heads=num_heads,
    num_topk=num_topk,
    window_size=window_size,
    shift_size=shift_size,
    convffn_kernel_size=conv_ffn_kernel_size,
    mlp_ratio=mlp_ratio,
    qkv_bias=qkv_bias,
    norm_layer=norm_layer,
)
if mepa_variant == "heterogeneous":
    block_kwargs.update(
        expert_width=h_mepa_expert_width,
        expert_rank=h_mepa_rank,
        router_hidden=h_mepa_router_hidden,
        router_type=h_mepa_router_type,
    )
self.mepa_block = block_class(**block_kwargs)
```

Extend `MEPAOnlyBlock.forward` with `group_anchor: Tensor | None = None` and pass it by keyword to `self.mepa_block`. In `AllMEPAGroup.forward`, retain `res = x` as the immutable group anchor and pass `group_anchor=res` on every block call, including W-MSA and SW-MSA paths. Keep telemetry requested only when `group_tail == 'mepa_guided_sfb'`.

- [ ] **Step 6: Add network parameters, protected Router initialization, and registry entry**

Extend `EFMSR.__init__` with the same five arguments and pass them into each `AllMEPAGroup`. Update `_init_weights` so marked Router heads retain the specified near-uniform initialization after `self.apply`:

```python
if isinstance(m, nn.Linear):
    if getattr(m, '_mepa_guidance_identity_output', False):
        nn.init.zeros_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif getattr(m, '_h_mepa_router_output', False):
        trunc_normal_(m.weight, std=1e-3)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    else:
        trunc_normal_(m.weight, std=.02)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
```

Add after `EFMSR`:

```python
@ARCH_REGISTRY.register()
class HMEPAEGSFBSR(EFMSR):
    def __init__(
        self,
        all_mepa: bool = True,
        all_mepa_group_tail: str = "mepa_guided_sfb",
        **kwargs,
    ):
        if not all_mepa:
            raise ValueError("HMEPAEGSFBSR requires all_mepa=True.")
        if all_mepa_group_tail != "mepa_guided_sfb":
            raise ValueError(
                "HMEPAEGSFBSR requires all_mepa_group_tail='mepa_guided_sfb'."
            )
        if "mepa_variant" in kwargs:
            raise ValueError("HMEPAEGSFBSR fixes mepa_variant='heterogeneous'.")
        super().__init__(
            all_mepa=True,
            all_mepa_group_tail="mepa_guided_sfb",
            mepa_variant="heterogeneous",
            **kwargs,
        )
```

- [ ] **Step 7: Run focused integration and legacy regression tests**

```powershell
python -m py_compile basicsr/archs/h_mepa.py basicsr/archs/efmsr_arch.py basicsr/archs/sfb.py
python -m pytest tests/test_h_mepa.py tests/test_efmsrv2_mepa_guided_sfb.py tests/test_efmsrv2_sfb.py tests/test_efmsr_all_mepa.py -q
```

Expected: H-MEPA tests pass; existing MG-SFB, SFB, and All-MEPA behavior remains unchanged. If the known historical All-MEPA YAML parity assertion remains the sole failure, record it with its unchanged-file proof rather than modifying unrelated mother configs.

- [ ] **Step 8: Commit pre-attention and group integration**

```powershell
git add basicsr/archs/efmsr_arch.py tests/test_h_mepa.py
git commit -m "feat: integrate H-MEPA with EG-SFB groups"
```

### Task 4: Add the formal and Router-ablation AID x4 configurations

**Files:**
- Create: `options/train/train_HMEPAEGSFBSR_AID_x4.yml`
- Create: `options/train/train_HMEPAEGSFBSR_LegacyRouter_AID_x4.yml`
- Create: `options/test/test_HMEPAEGSFBSR_AID_x4.yml`
- Create: `options/test/test_HMEPAEGSFBSR_LegacyRouter_AID_x4.yml`
- Modify: `tests/test_h_mepa.py`

**Interfaces:**
- Consumes: registered `HMEPAEGSFBSR` and the validated MG-SFB AID x4 data/training protocol.
- Produces: experiment D (`content_progress`) and experiment C (`legacy_gap`) with unique names and checkpoint paths.

- [ ] **Step 1: Write failing train/test configuration parity tests**

Append:

```python
import copy
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG_CASES = (
    (
        "HMEPAEGSFBSR",
        "content_progress",
        "Train_HMEPAEGSFBSR_AID_x4_n1b6",
        "Test_HMEPAEGSFBSR_AID_x4",
        "HMEPAEGSFBSR_AID_x4.pth",
    ),
    (
        "HMEPAEGSFBSR_LegacyRouter",
        "legacy_gap",
        "Train_HMEPAEGSFBSR_LegacyRouter_AID_x4_n1b6",
        "Test_HMEPAEGSFBSR_LegacyRouter_AID_x4",
        "HMEPAEGSFBSR_LegacyRouter_AID_x4.pth",
    ),
)


def _load_yaml(path):
    with (ROOT / path).open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def _normalize_h_mepa(candidate, baseline, normalize_checkpoint=False):
    normalized = copy.deepcopy(candidate)
    normalized["name"] = baseline["name"]
    network = normalized["network_g"]
    network["type"] = baseline["network_g"]["type"]
    network["all_mepa_group_tail"] = baseline["network_g"]["all_mepa_group_tail"]
    for key in (
        "h_mepa_expert_width",
        "h_mepa_rank",
        "h_mepa_router_hidden",
        "h_mepa_router_type",
    ):
        del network[key]
    if normalize_checkpoint:
        normalized["path"]["pretrain_network_g"] = baseline["path"]["pretrain_network_g"]
    return normalized


@pytest.mark.parametrize(
    ("stem", "router_type", "train_name", "_test_name", "_checkpoint"),
    CONFIG_CASES,
)
def test_h_mepa_train_configs_match_the_420k_l1_protocol(
    stem, router_type, train_name, _test_name, _checkpoint
):
    baseline = _load_yaml("options/train/train_EFMSRv2_MGSFB_AID_x4.yml")
    candidate = _load_yaml(f"options/train/train_{stem}_AID_x4.yml")
    network = candidate["network_g"]
    assert candidate["name"] == train_name
    assert candidate["scale"] == 4 and candidate["manual_seed"] == 10
    assert candidate["datasets"]["train"]["gt_size"] == 192
    assert candidate["datasets"]["train"]["batch_size_per_gpu"] == 6
    assert candidate["train"]["total_iter"] == 420000
    assert candidate["train"]["pixel_opt"] == {
        "type": "L1Loss", "loss_weight": 1.0, "reduction": "mean"
    }
    assert "perceptual_opt" not in candidate["train"]
    assert network["type"] == "HMEPAEGSFBSR"
    assert network["depths"] == list(DEPTHS)
    assert network["all_mepa_group_tail"] == "mepa_guided_sfb"
    assert network["h_mepa_expert_width"] == 22
    assert network["h_mepa_rank"] == 8
    assert network["h_mepa_router_hidden"] == 22
    assert network["h_mepa_router_type"] == router_type
    assert _normalize_h_mepa(candidate, baseline) == baseline


@pytest.mark.parametrize(
    ("stem", "router_type", "_train_name", "test_name", "checkpoint"),
    CONFIG_CASES,
)
def test_h_mepa_test_configs_match_evaluation_and_checkpoint_contract(
    stem, router_type, _train_name, test_name, checkpoint
):
    baseline = _load_yaml("options/test/test_EFMSRv2_MGSFB_AID_x4.yml")
    candidate = _load_yaml(f"options/test/test_{stem}_AID_x4.yml")
    assert candidate["name"] == test_name
    assert candidate["network_g"]["h_mepa_router_type"] == router_type
    assert candidate["path"]["pretrain_network_g"] == (
        f"experiments/pretrained_models/{checkpoint}"
    )
    for metric in ("psnr", "ssim"):
        assert candidate["val"]["metrics"][metric]["crop_border"] == 4
        assert candidate["val"]["metrics"][metric]["test_y_channel"] is True
    assert _normalize_h_mepa(candidate, baseline, True) == baseline
```

- [ ] **Step 2: Run only the configuration tests and verify missing files**

```powershell
python -m pytest tests/test_h_mepa.py -k "config" -q
```

Expected: failures report the four absent YAML paths.

- [ ] **Step 3: Create the formal train and test configs**

Copy the validated MG-SFB train/test YAMLs, then make exactly these network and naming changes:

```yaml
network_g:
  type: HMEPAEGSFBSR
  upscale: 4
  img_size: 64
  img_range: 1.0
  in_chans: 3
  embed_dim: 180
  depths: [4, 4, 4, 6, 6, 6]
  all_mepa: true
  all_mepa_group_tail: mepa_guided_sfb
  h_mepa_expert_width: 22
  h_mepa_rank: 8
  h_mepa_router_hidden: 22
  h_mepa_router_type: content_progress
  mepa_sfb_num_channel_groups: 6
  mepa_sfb_guidance_mode: full
  mepa_sfb_detach_guidance: false
```

Retain every other network field and all dataset, optimizer, scheduler, validation, logger, and distributed fields from the MG-SFB counterpart. Use the exact formal names and checkpoint from `CONFIG_CASES`.

- [ ] **Step 4: Create the Legacy-GAP Router ablation configs**

Duplicate the new formal H-MEPA train/test configs and change only:

```yaml
name: Train_HMEPAEGSFBSR_LegacyRouter_AID_x4_n1b6
network_g:
  h_mepa_router_type: legacy_gap
```

For test configuration use:

```yaml
name: Test_HMEPAEGSFBSR_LegacyRouter_AID_x4
path:
  pretrain_network_g: experiments/pretrained_models/HMEPAEGSFBSR_LegacyRouter_AID_x4.pth
```

- [ ] **Step 5: Run configuration parity and registry construction**

```powershell
python -m pytest tests/test_h_mepa.py -k "config" -q
python -m pytest tests/test_h_mepa.py -k "network or registered or structure" -q
```

Expected: all selected tests pass; only `h_mepa_router_type` and experiment/checkpoint naming distinguish C from D.

- [ ] **Step 6: Commit the matched experiment entries**

```powershell
git add options/train/train_HMEPAEGSFBSR_AID_x4.yml options/train/train_HMEPAEGSFBSR_LegacyRouter_AID_x4.yml options/test/test_HMEPAEGSFBSR_AID_x4.yml options/test/test_HMEPAEGSFBSR_LegacyRouter_AID_x4.yml tests/test_h_mepa.py
git commit -m "config: add matched H-MEPA AID experiments"
```

### Task 5: Prove graph constraints, cost, regression safety, and runtime behavior

**Files:**
- Modify: `tests/test_h_mepa.py`
- Create: `planning-evidence/H-MEPA-EG-SFB/structural-verification.md`

**Interfaces:**
- Consumes: formal and legacy-Router YAMLs, baseline MG-SFB YAML, registry models, local CUDA environment when available.
- Produces: reproducible structural acceptance record and the implementation commit that README will identify.

- [ ] **Step 1: Add exact formal-model parameter and initialization tests**

Append:

```python
from basicsr.archs.h_mepa import ContentProgressRouter, HeterogeneousExpertMixer


def _build_from_train_config(path):
    network = copy.deepcopy(_load_yaml(path)["network_g"])
    network.pop("type")
    return HMEPAEGSFBSR(**network)


def test_formal_model_has_expected_parameters_and_initialized_router_heads():
    model = _build_from_train_config("options/train/train_HMEPAEGSFBSR_AID_x4.yml")
    assert _parameter_count(model) == 14941563
    mixers = [module for module in model.modules() if isinstance(module, HeterogeneousExpertMixer)]
    routers = [module for module in model.modules() if isinstance(module, ContentProgressRouter)]
    assert len(mixers) == 30 and len(routers) == 30
    assert all(mixer.router_type == "content_progress" for mixer in mixers)
    assert all(torch.count_nonzero(router.logit_head.bias) == 0 for router in routers)
    assert all(router.logit_head.weight.std() < 0.005 for router in routers)


def test_formal_parameter_delta_is_exactly_the_30_block_replacement():
    baseline_network = copy.deepcopy(
        _load_yaml("options/train/train_EFMSRv2_MGSFB_AID_x4.yml")["network_g"]
    )
    baseline_network.pop("type")
    baseline = EFMSR(**baseline_network)
    candidate = _build_from_train_config("options/train/train_HMEPAEGSFBSR_AID_x4.yml")
    assert _parameter_count(baseline) == 14785083
    assert _parameter_count(candidate) - _parameter_count(baseline) == 156480
```

- [ ] **Step 2: Run syntax and complete focused test gates**

```powershell
python -m py_compile basicsr/archs/h_mepa.py basicsr/archs/efmsr_arch.py basicsr/archs/sfb.py
python -m pytest tests/test_h_mepa.py tests/test_efmsrv2_mepa_guided_sfb.py tests/test_efmsrv2_sfb.py -q
```

Expected: exit 0, exact parameter assertions pass, and no focused regression fails.

- [ ] **Step 3: Run the complete repository suite and classify only evidence-backed pre-existing failures**

```powershell
python -m pytest -q
```

If collection fails only because the local `smm_cuda` extension is unavailable, record that fact and run the focused suite with the established test stub. If the extension is available and the old `tests/test_efmsr_all_mepa.py` YAML parity assertion remains the only failure, prove independence with:

```powershell
git diff --name-status 83464be21d731610e444a94fbf9c09ae2fcfd8fa..HEAD -- tests/test_efmsr_all_mepa.py options/train/train_EFMSR_x4.yml options/train/train_EFMSR_AllMEPA_x4.yml
```

Expected for independence proof: no output. Do not edit those unrelated files to manufacture a green suite.

- [ ] **Step 4: Measure formal parameter count and FP32 CUDA cost against MG-SFB**

Construct both models directly from:

```text
options/train/train_EFMSRv2_MGSFB_AID_x4.yml
options/train/train_HMEPAEGSFBSR_AID_x4.yml
```

Use seed 10, evaluation mode, batch 1 LR input `[1,3,64,64]`, 20 warmups, 100 synchronized measured forwards, and the same GPU/process. Record for each model:

- total trainable parameters;
- median and nearest-rank p95 latency;
- image/s from total synchronized measured time;
- `torch.cuda.max_memory_allocated()` after resetting peak statistics post-warmup;
- finite output and OOM status.

Do not claim sparse acceleration. Compare both absolute values and candidate-minus-baseline percentages.

- [ ] **Step 5: Attempt the matched CUDA AMP gate without weakening it**

Run the same two formal models under `torch.autocast('cuda', dtype=torch.float16)`. Use the same warmup and measurement counts. If both stop with the known `RuntimeError: B must be float32` from `ops_smm`, record AMP as failed/unavailable for both and report no invented timing values. Do not change H-MEPA to hide a shared baseline PFA limitation.

- [ ] **Step 6: Write the structural verification record from actual outputs**

Create `planning-evidence/H-MEPA-EG-SFB/structural-verification.md` containing:

- branch, baseline, tested commit, date/timezone, Python/PyTorch/CUDA/cuDNN/GPU/driver;
- literal commands and exit statuses;
- focused and repository test counts;
- exact model and per-mixer parameter counts;
- module counts and forbidden-mechanism checks;
- FP32 timing/memory protocol and measured table;
- AMP PASS or explicit shared failure evidence;
- statement that no training-quality claim is made.

Every number in the record must come from the current run. Omit a measurement if unavailable and state why; do not substitute an estimate.

- [ ] **Step 7: Commit acceptance tests and structural evidence**

```powershell
git add tests/test_h_mepa.py planning-evidence/H-MEPA-EG-SFB/structural-verification.md
git commit -m "test: verify H-MEPA structure and cost"
```

Record the full commit with `git rev-parse HEAD`; this is the implementation commit referenced by the README.

### Task 6: Document the version and generate the server-training handoff

**Files:**
- Modify: `README.md`
- Read only: `.codex-isolation.json`

**Interfaces:**
- Consumes: final implementation commit, validation evidence, configs, and Git diff from baseline.
- Produces: validated version README plus a read-only upload/delete/training checklist.

- [ ] **Step 1: Compute the definitive changed-file and status inputs**

```powershell
git rev-parse HEAD
git diff --name-status 83464be21d731610e444a94fbf9c09ae2fcfd8fa..HEAD
git status --short
```

Expected before README editing: only `.codex-isolation.json` is untracked. Stop if another uncommitted path appears and preserve it intentionally before continuing.

- [ ] **Step 2: Replace the README managed version block**

Keep the markers at the very top:

```markdown
<!-- CODEX_VERSION_README:START -->
...
<!-- CODEX_VERSION_README:END -->
```

Within them, include exactly these headings:

```markdown
## 版本概览
## 原有结构
## 本次修改
## 当前结构
## 关键文件
## 训练与测试
## 验证结果
## 服务器交接
## 已知限制与回退
```

Under `版本概览`, record the exact branch, full 40-character isolation baseline, and full Task 5 implementation commit. Explain the original MEPA+EG-SFB structure, the three expert equations, content-progress Router, telemetry flow, exclusions, exact parameter delta, formal/Legacy-GAP configs, validation results, training commands, known AMP limitation, and rollback commit. List every changed code/config path in backticks under the correct server category. Preserve upstream README content below the managed block.

- [ ] **Step 3: Validate README provenance and changed-path coverage**

```powershell
python C:\Users\64867\.codex\skills\isolate-major-changes\scripts\validate_version_readme.py --project "." --baseline 83464be21d731610e444a94fbf9c09ae2fcfd8fa
```

Expected: JSON reports `"status": "VALID"`, branch matches, baseline matches, implementation commit is an ancestor of current HEAD, and every required upload/delete path is covered.

- [ ] **Step 4: Commit the version README**

```powershell
git add README.md
git commit -m "docs: document H-MEPA EG-SFB version"
```

- [ ] **Step 5: Re-run final syntax, focused tests, README validation, and cleanliness checks**

```powershell
python -m py_compile basicsr/archs/h_mepa.py basicsr/archs/efmsr_arch.py basicsr/archs/sfb.py
python -m pytest tests/test_h_mepa.py tests/test_efmsrv2_mepa_guided_sfb.py tests/test_efmsrv2_sfb.py -q
python C:\Users\64867\.codex\skills\isolate-major-changes\scripts\validate_version_readme.py --project "." --baseline 83464be21d731610e444a94fbf9c09ae2fcfd8fa
git status --short
```

Expected: compilation and focused tests pass, README remains `VALID`, and only `.codex-isolation.json` is untracked.

- [ ] **Step 6: Generate the read-only server handoff**

```powershell
python C:\Users\64867\.codex\skills\isolate-major-changes\scripts\create_server_handoff.py --project "." --baseline 83464be21d731610e444a94fbf9c09ae2fcfd8fa
```

Expected: status `READY`; the output contains the exact current commit, required uploads, recommended uploads, local-only files, server deletions if any, dependency changes, both training configs, generated launch commands, and only `.codex-isolation.json` under uncommitted files. Deliver this checklist to the user without uploading or deleting anything on the server.

### Task 7: Final implementation review and training boundary

**Files:**
- Inspect: every path changed from `83464be21d731610e444a94fbf9c09ae2fcfd8fa` to `HEAD`

**Interfaces:**
- Consumes: committed implementation, tests, evidence, README, and server handoff.
- Produces: a final go/no-go decision for server training; no additional architecture feature.

- [ ] **Step 1: Review the final diff against the approved specification**

```powershell
git diff --stat 83464be21d731610e444a94fbf9c09ae2fcfd8fa..HEAD
git diff --check 83464be21d731610e444a94fbf9c09ae2fcfd8fa..HEAD
git diff 83464be21d731610e444a94fbf9c09ae2fcfd8fa..HEAD -- basicsr/archs/h_mepa.py basicsr/archs/efmsr_arch.py basicsr/archs/sfb.py
```

Confirm from the diff that `sfb.py` is unchanged, the formal graph contains no excluded mechanism, H-MEPA remains before PFA, all three experts are dense, and old defaults remain legacy.

- [ ] **Step 2: Audit configuration causal isolation**

```powershell
git diff --no-index options/train/train_HMEPAEGSFBSR_AID_x4.yml options/train/train_HMEPAEGSFBSR_LegacyRouter_AID_x4.yml
git diff --no-index options/test/test_HMEPAEGSFBSR_AID_x4.yml options/test/test_HMEPAEGSFBSR_LegacyRouter_AID_x4.yml
```

Expected: only experiment/checkpoint naming and `h_mepa_router_type` differ. `git diff --no-index` returns exit code 1 when differences exist; inspect content rather than treating that code as a test failure.

- [ ] **Step 3: Issue the training go/no-go**

Training is `GO` only if focused tests pass, parameter/module counts match, README validation is valid, server handoff is ready, and no uncommitted blocker exists. A shared baseline AMP failure may be accepted only for FP32 server training and must be disclosed. If any H-MEPA-specific finite/gradient/shape/config test fails, training is `NO-GO` until fixed and reverified.

- [ ] **Step 4: Hand off exact server commands without executing them locally**

Formal candidate:

```bash
torchrun --nproc-per-node=1 --master-port=4321 basicsr/train.py -opt options/train/train_HMEPAEGSFBSR_AID_x4.yml --launcher pytorch
```

Heterogeneous-expert plus legacy-GAP Router ablation:

```bash
torchrun --nproc-per-node=1 --master-port=4322 basicsr/train.py -opt options/train/train_HMEPAEGSFBSR_LegacyRouter_AID_x4.yml --launcher pytorch
```

Do not start training, upload files, or remove server paths without a separate user instruction.
