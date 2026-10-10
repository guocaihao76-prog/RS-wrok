# EFMSRv2 SFB + DF-CGAF Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在已验证的SFB-only EFMSRv2上实现3+3两阶段DF-CGAF，同时提供uniform、channel、dwt三种Gate，默认正式候选为dwt。

**Architecture:** 六个 `AllMEPAGroup` 保持30 MEPA和6 SFB不变。`forward_features()`记录每个group的 `Ri=Xi-X(i-1)`，在Group 3与Group 6后分别调用独立聚合器；固定Haar只生成路由描述，不执行IDWT或修改L1-only训练目标。

**Tech Stack:** Python 3.12、PyTorch 2.8、BasicSR、pytest、PyYAML；不增加第三方wavelet依赖。

## Global Constraints

- 隔离基线固定为 `9c1fa616bf2b33d50f3426e17f3e90865f2aa7f5`。
- 保持30个MEPA、6个 `SpatialFrequencyBlock`、原global MoE与PixelShuffle重建头。
- 不创建或接入 `SpatialMoERouter`、`spatial_moe.py`、`spatial_moe_groups`。
- 保持AID x4、GT crop 192、batch 6、seed 10、L1-only、420k iterations、EMA 0.999。
- `cross_group_aggregation="none"` 必须保持SFB-only state dict和forward兼容。
- DWT统计使用float32；主特征dtype与device保持不变。
- 正式DWT两个聚合器参数增量必须为78,726并低于基线1%。
- 所有实现编辑仅发生在当前隔离worktree。

---

### Task 1: Fixed Haar Directional-Energy Descriptor

**Files:**

- Create: `basicsr/archs/cross_group_aggregation.py`
- Create: `tests/test_efmsrv2_cross_group_aggregation.py`

**Interfaces:**

- Consumes: `torch.Tensor` with shape `[B,C,H,W]`, `H>=1`, `W>=1`.
- Produces: `FixedHaarDirectionalEnergy(eps=1e-6).forward(x) -> Tensor[B,5,C]` with float32 finite values ordered as LL, LH, HL, HH, HF/LL ratio.

- [ ] **Step 1: Write the failing Haar tests**

Add dependency stubs matching `tests/test_efmsrv2_sfb.py`, then add:

```python
@pytest.mark.parametrize("shape", [(2, 8, 8, 10), (1, 8, 7, 9), (1, 8, 1, 1)])
def test_haar_descriptor_shape_dtype_and_finiteness(shape):
    descriptor = FixedHaarDirectionalEnergy()
    output = descriptor(torch.randn(*shape, dtype=torch.float16))
    assert output.shape == (shape[0], 5, shape[1])
    assert output.dtype == torch.float32
    assert torch.isfinite(output).all()


def test_constant_feature_has_zero_high_frequency_energy():
    descriptor = FixedHaarDirectionalEnergy()
    output = descriptor(torch.ones(1, 4, 7, 9))
    torch.testing.assert_close(output[:, 1:4], torch.zeros_like(output[:, 1:4]), atol=1e-7, rtol=0)
    torch.testing.assert_close(output[:, 4], torch.zeros_like(output[:, 4]), atol=1e-7, rtol=0)


def test_horizontal_and_vertical_patterns_separate_lh_hl_energy():
    descriptor = FixedHaarDirectionalEnergy()
    horizontal = torch.tensor([[0.0, 1.0], [0.0, 1.0]]).view(1, 1, 2, 2)
    vertical = torch.tensor([[0.0, 0.0], [1.0, 1.0]]).view(1, 1, 2, 2)
    horizontal_stats = descriptor(horizontal)
    vertical_stats = descriptor(vertical)
    assert horizontal_stats[0, 1, 0] > horizontal_stats[0, 2, 0]
    assert vertical_stats[0, 2, 0] > vertical_stats[0, 1, 0]
```

- [ ] **Step 2: Run the focused tests and verify the import failure**

Run:

```powershell
python -m pytest tests/test_efmsrv2_cross_group_aggregation.py -k haar -v
```

Expected: FAIL because `basicsr.archs.cross_group_aggregation` or `FixedHaarDirectionalEnergy` does not exist.

- [ ] **Step 3: Implement the descriptor**

Create `basicsr/archs/cross_group_aggregation.py` with:

```python
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class FixedHaarDirectionalEnergy(nn.Module):
    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        if eps <= 0:
            raise ValueError(f"eps must be positive, but got {eps}.")
        self.eps = float(eps)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4:
            raise ValueError(f"x must have shape [B,C,H,W], but got rank {x.ndim}.")
        if x.shape[-2] < 1 or x.shape[-1] < 1:
            raise ValueError(f"H and W must be positive, but got {tuple(x.shape[-2:])}.")

        with torch.autocast(device_type=x.device.type, enabled=False):
            feature = x.float()
            pad_h = feature.shape[-2] % 2
            pad_w = feature.shape[-1] % 2
            if pad_h or pad_w:
                feature = F.pad(feature, (0, pad_w, 0, pad_h), mode="replicate")
            a = feature[..., 0::2, 0::2]
            b = feature[..., 0::2, 1::2]
            c = feature[..., 1::2, 0::2]
            d = feature[..., 1::2, 1::2]
            ll = (a + b + c + d) * 0.5
            lh = (-a + b - c + d) * 0.5
            hl = (-a - b + c + d) * 0.5
            hh = (a - b - c + d) * 0.5
            energies = torch.stack(
                [band.square().mean(dim=(-2, -1)) for band in (ll, lh, hl, hh)], dim=1
            )
            ratio = energies[:, 1:].sum(dim=1) / (energies[:, 0] + self.eps)
            return torch.cat((torch.log1p(energies), torch.log1p(ratio).unsqueeze(1)), dim=1)
```

- [ ] **Step 4: Run the Haar tests**

Run the Step 2 command.

Expected: all Haar tests PASS.

- [ ] **Step 5: Commit the descriptor**

```powershell
git add basicsr/archs/cross_group_aggregation.py tests/test_efmsrv2_cross_group_aggregation.py
git commit -m "feat: add fixed Haar routing descriptor"
```

---

### Task 2: Uniform, Channel, and DWT CGAF Gates

**Files:**

- Modify: `basicsr/archs/cross_group_aggregation.py`
- Modify: `tests/test_efmsrv2_cross_group_aggregation.py`

**Interfaces:**

- Consumes: `stage_output: Tensor[B,HW,C]`, exactly three residual tensors with identical shape/dtype/device, and `x_size=(H,W)`.
- Produces: `routing_weights(...) -> Tensor[B,3,gate_groups]` and `forward(...) -> Tensor[B,HW,C]`.

- [ ] **Step 1: Write failing Gate and aggregation tests**

Add:

```python
@pytest.mark.parametrize("gate_type", ["uniform", "channel", "dwt"])
def test_routing_weights_are_normalized(gate_type):
    module = DirectionalFrequencyCrossGroupAggregation(dim=12, gate_type=gate_type, reduction=3, gate_groups=3)
    residuals = [torch.randn(2, 35, 12) for _ in range(3)]
    weights = module.routing_weights(residuals, (5, 7))
    assert weights.shape == (2, 3, 3)
    assert torch.isfinite(weights).all()
    assert (weights >= 0).all()
    torch.testing.assert_close(weights.sum(dim=1), torch.ones(2, 3), atol=1e-6, rtol=1e-6)


def test_uniform_weights_are_exact_thirds():
    module = DirectionalFrequencyCrossGroupAggregation(dim=12, gate_type="uniform", gate_groups=3)
    residuals = [torch.randn(1, 16, 12) for _ in range(3)]
    weights = module.routing_weights(residuals, (4, 4))
    torch.testing.assert_close(weights, torch.full_like(weights, 1 / 3), atol=0, rtol=0)


@pytest.mark.parametrize("gate_type", ["channel", "dwt"])
def test_adaptive_gate_starts_uniform_and_receives_gradients(gate_type):
    module = DirectionalFrequencyCrossGroupAggregation(dim=12, gate_type=gate_type, reduction=3, gate_groups=3)
    stage = torch.randn(2, 35, 12, requires_grad=True)
    residuals = [torch.randn(2, 35, 12, requires_grad=True) for _ in range(3)]
    weights = module.routing_weights(residuals, (5, 7))
    torch.testing.assert_close(weights, torch.full_like(weights, 1 / 3), atol=1e-7, rtol=0)
    output = module(stage, residuals, (5, 7))
    output.square().mean().backward()
    assert output.shape == stage.shape
    assert module.gamma.grad is not None and torch.isfinite(module.gamma.grad).all()
    assert all(parameter.grad is not None for parameter in module.parameters())


@pytest.mark.parametrize("gate_type", ["invalid", "DWT", ""])
def test_invalid_gate_type_is_rejected(gate_type):
    with pytest.raises(ValueError, match="gate_type"):
        DirectionalFrequencyCrossGroupAggregation(dim=12, gate_type=gate_type, gate_groups=3)
```

Also add tests for non-three residuals, token-count mismatch, channel mismatch, device/dtype mismatch, `dim % gate_groups != 0`, `gamma==1e-3`, and a CUDA AMP test guarded by `torch.cuda.is_available()`.

- [ ] **Step 2: Run the focused tests**

```powershell
python -m pytest tests/test_efmsrv2_cross_group_aggregation.py -k "gate or routing or aggregation" -v
```

Expected: FAIL because `DirectionalFrequencyCrossGroupAggregation` is absent.

- [ ] **Step 3: Implement the aggregation module**

Append the following structure, preserving the Task 1 descriptor:

```python
from collections.abc import Sequence


class DirectionalFrequencyCrossGroupAggregation(nn.Module):
    VALID_GATES = {"uniform", "channel", "dwt"}

    def __init__(self, dim, gate_type="dwt", reduction=8, gate_groups=6, residual_scale_init=1e-3):
        super().__init__()
        if gate_type not in self.VALID_GATES:
            raise ValueError(f"gate_type must be one of {sorted(self.VALID_GATES)}, but got {gate_type!r}.")
        if dim <= 0 or reduction <= 0 or gate_groups <= 0:
            raise ValueError(
                f"dim, reduction, and gate_groups must be positive, got {dim}, {reduction}, {gate_groups}."
            )
        if dim % gate_groups != 0:
            raise ValueError(f"dim={dim} must be divisible by gate_groups={gate_groups}.")
        self.dim = dim
        self.gate_type = gate_type
        self.gate_groups = gate_groups
        self.hidden_dim = max(dim // reduction, 1)
        self.group_width = dim // gate_groups
        self.output_projection = nn.Conv2d(dim, dim, 1)
        self.gamma = nn.Parameter(torch.tensor(float(residual_scale_init)))

        if gate_type == "uniform":
            self.descriptor_projection = None
            self.descriptor_norm = None
            self.gate_mlp = None
            self.haar = None
        else:
            descriptor_dim = 5 * self.hidden_dim
            self.descriptor_projection = nn.Conv2d(dim, self.hidden_dim, 1)
            self.descriptor_norm = nn.LayerNorm(descriptor_dim)
            self.gate_mlp = nn.Sequential(
                nn.Linear(descriptor_dim, self.hidden_dim),
                nn.GELU(),
                nn.Linear(self.hidden_dim, gate_groups),
            )
            nn.init.zeros_(self.gate_mlp[-1].weight)
            nn.init.zeros_(self.gate_mlp[-1].bias)
            self.haar = FixedHaarDirectionalEnergy() if gate_type == "dwt" else None

    def _validate_residuals(self, residuals, x_size):
        if len(residuals) != 3:
            raise ValueError(f"residuals must contain exactly 3 tensors, but got {len(residuals)}.")
        h, w = x_size
        reference = residuals[0]
        expected = (reference.shape[0], h * w, self.dim)
        if tuple(reference.shape) != expected:
            raise ValueError(f"residuals[0] must have shape {expected}, but got {tuple(reference.shape)}.")
        for index, residual in enumerate(residuals):
            if residual.shape != reference.shape or residual.dtype != reference.dtype or residual.device != reference.device:
                raise ValueError(f"residuals[{index}] must match residuals[0] shape, dtype, and device.")

    def _validate_forward(self, stage_output, residuals, x_size):
        self._validate_residuals(residuals, x_size)
        reference = residuals[0]
        if stage_output.shape != reference.shape or stage_output.dtype != reference.dtype or stage_output.device != reference.device:
            raise ValueError("stage_output must match residuals[0] shape, dtype, and device.")

    @staticmethod
    def _tokens_to_map(x, x_size):
        h, w = x_size
        return x.transpose(1, 2).reshape(x.shape[0], x.shape[2], h, w).contiguous()

    @staticmethod
    def _map_to_tokens(x):
        return x.flatten(2).transpose(1, 2).contiguous()

    @staticmethod
    def _channel_statistics(x):
        value = x.float()
        mean = value.mean(dim=(-2, -1))
        std = value.var(dim=(-2, -1), unbiased=False).clamp_min(0).sqrt()
        absolute = value.abs()
        absolute_mean = absolute.mean(dim=(-2, -1))
        rms = value.square().mean(dim=(-2, -1)).sqrt()
        maximum = absolute.amax(dim=(-2, -1))
        return torch.stack((mean, std, absolute_mean, rms, maximum), dim=1)

    def routing_weights(self, residuals, x_size):
        self._validate_residuals(residuals, x_size)
        batch = residuals[0].shape[0]
        if self.gate_type == "uniform":
            return residuals[0].new_full((batch, 3, self.gate_groups), 1 / 3)
        logits = []
        for residual in residuals:
            projected = self.descriptor_projection(self._tokens_to_map(residual, x_size))
            descriptor = self.haar(projected) if self.gate_type == "dwt" else self._channel_statistics(projected)
            normalized = self.descriptor_norm(descriptor.flatten(1))
            logits.append(self.gate_mlp(normalized))
        return torch.stack(logits, dim=1).softmax(dim=1)

    def forward(self, stage_output, residuals, x_size):
        self._validate_forward(stage_output, residuals, x_size)
        weights = self.routing_weights(residuals, x_size)
        weights = weights.repeat_interleave(self.group_width, dim=2).unsqueeze(-1).unsqueeze(-1)
        maps = torch.stack([self._tokens_to_map(residual, x_size) for residual in residuals], dim=1)
        fused = (maps * weights.to(dtype=maps.dtype)).sum(dim=1)
        correction = self._map_to_tokens(self.output_projection(fused))
        return stage_output + self.gamma.to(dtype=stage_output.dtype) * correction


__all__ = ["DirectionalFrequencyCrossGroupAggregation", "FixedHaarDirectionalEnergy"]
```

- [ ] **Step 4: Run Gate tests and the complete new test file**

```powershell
python -m pytest tests/test_efmsrv2_cross_group_aggregation.py -v
```

Expected: Gate/descriptor tests PASS; later EFMSR/config tests are not present yet.

- [ ] **Step 5: Commit the aggregation module**

```powershell
git add basicsr/archs/cross_group_aggregation.py tests/test_efmsrv2_cross_group_aggregation.py
git commit -m "feat: add cross-group adaptive aggregation gates"
```

---

### Task 3: Integrate Two Independent 3+3 Aggregators into EFMSR

**Files:**

- Modify: `basicsr/archs/efmsr_arch.py`
- Modify: `tests/test_efmsrv2_cross_group_aggregation.py`

**Interfaces:**

- Consumes: existing `ARCH_REGISTRY['EFMSR']`, six `AllMEPAGroup` instances, `fdwa_list`, `mepa_list`, and four new constructor keys.
- Produces: unchanged `EFMSR.forward(x) -> Tensor[B,3,4H,4W]`; `none` compatibility path; two `DirectionalFrequencyCrossGroupAggregation` instances for `df_cgaf`.

- [ ] **Step 1: Write failing EFMSR integration tests**

Add a `_small_model()` helper with the SFB-only settings and four CGAF constructor arguments. Add:

```python
def test_default_none_preserves_sfb_only_state_dict():
    torch.manual_seed(10)
    implicit = _small_model()
    torch.manual_seed(10)
    explicit = _small_model(cross_group_aggregation="none")
    assert list(implicit.state_dict()) == list(explicit.state_dict())
    for key, value in implicit.state_dict().items():
        torch.testing.assert_close(value, explicit.state_dict()[key])


def test_df_cgaf_creates_two_independent_aggregators_without_changing_sfb_structure():
    model = _small_model(cross_group_aggregation="df_cgaf", cross_group_gate_type="dwt")
    aggregators = [m for m in model.modules() if isinstance(m, DirectionalFrequencyCrossGroupAggregation)]
    assert len(aggregators) == 2
    assert aggregators[0] is not aggregators[1]
    assert sum(isinstance(m, SpatialFrequencyBlock) for m in model.modules()) == 6
    assert sum(isinstance(m, MoEPreAttention) for m in model.modules()) == 30


def test_df_cgaf_x4_forward_shape_and_finite_output():
    model = _small_model(upscale=4, cross_group_aggregation="df_cgaf").eval()
    with torch.no_grad():
        output = model(torch.randn(1, 3, 16, 16))
    assert output.shape == (1, 3, 64, 64)
    assert torch.isfinite(output).all()


def test_group4_consumes_group3_corrected_output():
    model = _small_model(cross_group_aggregation="df_cgaf", cross_group_gate_type="uniform")
    captured = {}
    model.cross_group_aggregators[0].register_forward_hook(
        lambda module, args, output: captured.__setitem__("stage1_output", output.detach().clone())
    )
    model.groups[3].register_forward_pre_hook(
        lambda module, args: captured.__setitem__("group4_input", args[0].detach().clone())
    )
    with torch.no_grad():
        model(torch.randn(1, 3, 16, 16))
    torch.testing.assert_close(captured["group4_input"], captured["stage1_output"])
```

Also test invalid aggregation mode, `df_cgaf` with `all_mepa=False`, group count not six, illegalGate, and baseline checkpoint `strict=False` missing/unexpected keys.

- [ ] **Step 2: Run the integration tests**

```powershell
python -m pytest tests/test_efmsrv2_cross_group_aggregation.py -k "efmsr or topology or checkpoint or group4" -v
```

Expected: FAIL because `EFMSR` does not accept CGAF keys.

- [ ] **Step 3: Modify `EFMSR.__init__()`**

Import the new class and add constructor arguments:

```python
from basicsr.archs.cross_group_aggregation import DirectionalFrequencyCrossGroupAggregation

# EFMSR.__init__ arguments
cross_group_aggregation: str = "none",
cross_group_gate_type: str = "dwt",
cross_group_reduction: int = 8,
cross_group_gate_groups: int = 6,
```

After constructing `self.groups`, add:

```python
self.cross_group_aggregation = cross_group_aggregation
if cross_group_aggregation not in {"none", "df_cgaf"}:
    raise ValueError(f"cross_group_aggregation must be 'none' or 'df_cgaf', got {cross_group_aggregation!r}.")
if cross_group_gate_type not in DirectionalFrequencyCrossGroupAggregation.VALID_GATES:
    raise ValueError(f"cross_group_gate_type is invalid: {cross_group_gate_type!r}.")
if cross_group_aggregation == "df_cgaf":
    if not self.all_mepa:
        raise ValueError('cross_group_aggregation="df_cgaf" requires all_mepa=True.')
    if len(self.groups) != 6:
        raise ValueError(f"df_cgaf requires exactly 6 groups, but got {len(self.groups)}.")
    self.cross_group_aggregators = nn.ModuleList([
        DirectionalFrequencyCrossGroupAggregation(
            dim=embed_dim,
            gate_type=cross_group_gate_type,
            reduction=cross_group_reduction,
            gate_groups=cross_group_gate_groups,
        )
        for _ in range(2)
    ])
else:
    self.cross_group_aggregators = None
```

- [ ] **Step 4: Modify `forward_features()`**

Replace only the group loop:

```python
stage_residuals = []
aggregator_index = 0
for group_index, group in enumerate(self.groups):
    group_input = x
    x, fdwa_list, mepa_list = group(x, x_size, params, fdwa_list, mepa_list)
    stage_residuals.append(x - group_input)
    if self.cross_group_aggregation == "df_cgaf" and group_index in (2, 5):
        x = self.cross_group_aggregators[aggregator_index](x, stage_residuals, x_size)
        stage_residuals = []
        aggregator_index += 1
```

Do not alter `fdwa_list`, `mepa_list`, `self.norm`, `PatchUnEmbed`, SFB groups, reconstruction, loss, or padding.

- [ ] **Step 5: Run integration and SFB regression tests**

```powershell
python -m pytest tests/test_efmsrv2_cross_group_aggregation.py -v
python -m pytest tests/test_efmsrv2_sfb.py tests/test_efmsrv2_cross_group_aggregation.py -v
```

Expected: all CPU tests PASS; CUDA tests PASS when CUDA exists or show an explicit skip.

- [ ] **Step 6: Commit the EFMSR integration**

```powershell
git add basicsr/archs/efmsr_arch.py tests/test_efmsrv2_cross_group_aggregation.py
git commit -m "feat: aggregate SFB group residuals in two stages"
```

---

### Task 4: Add Uniform, Channel, and DWT AID Configurations

**Files:**

- Create: `options/train/train_EFMSRv2_SFB_DFCGAF_Uniform_AID_x4.yml`
- Create: `options/train/train_EFMSRv2_SFB_DFCGAF_Channel_AID_x4.yml`
- Create: `options/train/train_EFMSRv2_SFB_DFCGAF_DWT_AID_x4.yml`
- Create: `options/test/test_EFMSRv2_SFB_DFCGAF_Uniform_AID_x4.yml`
- Create: `options/test/test_EFMSRv2_SFB_DFCGAF_Channel_AID_x4.yml`
- Create: `options/test/test_EFMSRv2_SFB_DFCGAF_DWT_AID_x4.yml`
- Modify: `tests/test_efmsrv2_cross_group_aggregation.py`

**Interfaces:**

- Consumes: `options/train/train_EFMSRv2_SFB_AID_x4.yml` and `options/test/test_EFMSRv2_SFB_AID_x4.yml`.
- Produces: six BasicSR YAMLs differing only in name, checkpoint path, and four CGAF network keys.

- [ ] **Step 1: Write failing configuration tests**

```python
@pytest.mark.parametrize("gate", ["Uniform", "Channel", "DWT"])
def test_cgaf_train_config_preserves_sfb_protocol(gate):
    baseline = _load_yaml("options/train/train_EFMSRv2_SFB_AID_x4.yml")
    candidate = _load_yaml(f"options/train/train_EFMSRv2_SFB_DFCGAF_{gate}_AID_x4.yml")
    assert candidate["network_g"]["cross_group_aggregation"] == "df_cgaf"
    assert candidate["network_g"]["cross_group_gate_type"] == gate.lower()
    assert candidate["network_g"]["cross_group_reduction"] == 8
    assert candidate["network_g"]["cross_group_gate_groups"] == 6
    assert "spatial_moe_groups" not in candidate["network_g"]
    assert candidate["train"]["total_iter"] == 420000
    assert candidate["train"]["pixel_opt"] == {"type": "L1Loss", "loss_weight": 1.0, "reduction": "mean"}
    assert "perceptual_opt" not in candidate["train"]

    normalized = copy.deepcopy(candidate)
    normalized["name"] = baseline["name"]
    for key in ("cross_group_aggregation", "cross_group_gate_type", "cross_group_reduction", "cross_group_gate_groups"):
        normalized["network_g"].pop(key)
    assert normalized == baseline
```

Add the corresponding test-config normalization and exact checkpoint names.

- [ ] **Step 2: Run config tests**

```powershell
python -m pytest tests/test_efmsrv2_cross_group_aggregation.py -k config -v
```

Expected: FAIL with missing YAML files.

- [ ] **Step 3: Create the six YAML files**

For each train file, copy every field from `train_EFMSRv2_SFB_AID_x4.yml`, change `name`, and add exactly:

```yaml
  cross_group_aggregation: df_cgaf
  cross_group_gate_type: uniform  # channel or dwt in the matched variant
  cross_group_reduction: 8
  cross_group_gate_groups: 6
```

For each test file, copy every field from `test_EFMSRv2_SFB_AID_x4.yml`, add the identical four keys, and set checkpoint paths to:

```text
experiments/pretrained_models/EFMSRv2_SFB_DFCGAF_Uniform_AID_x4.pth
experiments/pretrained_models/EFMSRv2_SFB_DFCGAF_Channel_AID_x4.pth
experiments/pretrained_models/EFMSRv2_SFB_DFCGAF_DWT_AID_x4.pth
```

- [ ] **Step 4: Run config tests and full CPU tests**

```powershell
python -m pytest tests/test_efmsrv2_cross_group_aggregation.py -k config -v
python -m pytest tests/test_efmsrv2_sfb.py tests/test_efmsrv2_cross_group_aggregation.py -v
```

Expected: all tests PASS except an explicit CUDA skip on CPU-only machines.

- [ ] **Step 5: Commit configs**

```powershell
git add options/train/train_EFMSRv2_SFB_DFCGAF_*_AID_x4.yml options/test/test_EFMSRv2_SFB_DFCGAF_*_AID_x4.yml tests/test_efmsrv2_cross_group_aggregation.py
git commit -m "config: add SFB DF-CGAF AID ablations"
```

---

### Task 5: Verify Compatibility, Complexity, and Absence of Spatial-MoE

**Files:**

- Modify: `tests/test_efmsrv2_cross_group_aggregation.py`
- Create during server verification only: `planning-evidence/C01/` logs and profile outputs; do not commit checkpoints.

**Interfaces:**

- Consumes: formal dim180 configuration, LR48×48 input, batch1, float32, one fixed GPU.
- Produces: reproducible Params/FLOPs/VRAM/throughput/median/p95 measurements and structural proof.

- [ ] **Step 1: Add exact parameter and forbidden-symbol tests**

```python
def test_two_dwt_aggregators_match_parameter_budget():
    module = DirectionalFrequencyCrossGroupAggregation(dim=180, gate_type="dwt", reduction=8, gate_groups=6)
    assert 2 * sum(parameter.numel() for parameter in module.parameters()) == 78_726


def test_runtime_and_configs_do_not_reintroduce_spatial_moe():
    searched = [ROOT / "basicsr", ROOT / "options", ROOT / "tests" / "test_efmsrv2_cross_group_aggregation.py"]
    forbidden = "spatial" + "_moe"
    forbidden_class = "Spatial" + "MoERouter"
    for root in searched:
        paths = [root] if root.is_file() else list(root.rglob("*.py")) + list(root.rglob("*.yml"))
        for path in paths:
            if path.name == "test_efmsrv2_cross_group_aggregation.py":
                continue
            text = path.read_text(encoding="utf-8")
            assert forbidden not in text
            assert forbidden_class not in text
```

- [ ] **Step 2: Run all local tests**

```powershell
python -m pytest tests/test_efmsrv2_sfb.py tests/test_efmsrv2_cross_group_aggregation.py -v
```

Expected: all CPU tests PASS; CUDA test status is PASS or SKIPPED with reason.

- [ ] **Step 3: Run source scans**

```powershell
rg -n "SpatialMoERouter|spatial_moe_groups" basicsr options tests
git diff --check
git status --short
```

Expected: the source scan returns no runtime/config matches; Git diff check returns no errors; only expected project changes and `.codex-isolation.json` appear before commits.

- [ ] **Step 4: Profile on the server with one protocol**

Use the project profiling entry point or a small committed test helper to instantiate the SFB baseline and DWT model. Record:

```text
device model and CUDA version
PyTorch version and dtype
batch=1, LR=48x48, scale=4
30 warm-up iterations
100 timed iterations
Params, FLOPs, peak VRAM, throughput, median latency, p95 latency
```

Expected: parameter delta 78,726 and below1%; any Params/FLOPs/VRAM/latency increase above15% creates a blocking budget warning.

- [ ] **Step 5: Commit verification tests**

```powershell
git add tests/test_efmsrv2_cross_group_aggregation.py
git commit -m "test: verify SFB DF-CGAF compatibility and cost"
```

---

### Task 6: Update Version README and Generate Server Handoff

**Files:**

- Modify: `README.md`
- Read: `.codex-isolation.json`
- Read: all implementation, config, and test files changed since `9c1fa616bf2b33d50f3426e17f3e90865f2aa7f5`.

**Interfaces:**

- Consumes: verified implementation commit and isolation baseline.
- Produces: validated root README, separate README commit, and read-only server upload checklist.

- [ ] **Step 1: Record the stable implementation commit**

```powershell
git rev-parse HEAD
git status --short
```

Expected: HEAD is the verified code/config/test commit; only `.codex-isolation.json` is untracked.

- [ ] **Step 2: Replace the single managed README block**

Use these exact headings at the top while preserving upstream documentation below the markers:

```markdown
<!-- CODEX_VERSION_README:START -->
# 当前版本说明
## 版本概览
## 原有结构
## 本次修改
## 当前结构
## 关键文件
## 训练与测试
## 验证结果
## 服务器交接
## 已知限制与回退
<!-- CODEX_VERSION_README:END -->
```

Record full branch, baseline and implementation hashes; describe30 MEPA,6 SFB,3+3 residual flow, threeGate modes, formalDWT config, actual test statuses, unmeasured quality, and server paths.

- [ ] **Step 3: Validate README before commit**

```powershell
python C:\Users\64867\.codex\skills\isolate-major-changes\scripts\validate_version_readme.py --project .
```

Expected: `status: "VALID"`.

- [ ] **Step 4: Commit README separately and validate again**

```powershell
git add README.md
git commit -m "docs: document SFB DF-CGAF version"
python C:\Users\64867\.codex\skills\isolate-major-changes\scripts\validate_version_readme.py --project .
```

Expected: commit succeeds and validator remains `VALID`.

- [ ] **Step 5: Generate the read-only server handoff**

```powershell
python C:\Users\64867\.codex\skills\isolate-major-changes\scripts\create_server_handoff.py --project .
```

Expected: `READY`; report branch, baseline, HEAD, required uploads, recommended uploads, local-only paths, server deletions, dependencies, configs, commands and uncommitted paths. Do not upload or delete remote files.

---

## Execution Order

Execute Tasks1–6 sequentially. Each task must finish its focused tests and commit before the next task begins. Stop immediately on invalid output shape, NaN/Inf, non-finite gradients, checkpoint unexpected keys, parameter delta other than78,726, reintroducedSpatial-MoE runtime symbols, or a non-manifest uncommitted path at server handoff.
