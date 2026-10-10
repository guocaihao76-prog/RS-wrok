# EFMSRv2 MEPA-Guided SFB Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 `9c1fa61` 的 30-MEPA、六 SFB EFMSRv2 上实现可零初始化回退、可消融且允许指导梯度回传的 MG-SFB。

**Architecture:** 每个 MEPA 在不改变输出方程的前提下返回 Gate 概率与归一化专家实际贡献；每组汇总其均值和总体标准差，并与 `Z-X` 残差描述符共同生成六组空间/频率分支增益。新的 `mepa_guided_sfb` tail 显式启用该路径，现有 `conv` 与 `sfb` 路径保持兼容。

**Tech Stack:** Python、PyTorch、BasicSR registry/config、PyYAML、pytest、torch.fft。

## Global Constraints

- 基线必须是 `9c1fa616bf2b33d50f3426e17f3e90865f2aa7f5`。
- 保持 `[4,4,4,6,6,6]`、30 个 MEPA、六个 group tail、零 FDWA。
- 保持 MEPA Gate、专家、softmax、加权和、`out_scale`、注意力和 FFN 方程不变。
- 正式候选使用 `embed_dim=180`、`G=6`、controller reduction 8、`detach_guidance=false`。
- 不新增专家卷积、FFT 或模型运行时依赖。
- `conv` 与 `sfb` 的构造、返回合同和 state-dict key 不得改变。
- MG-SFB 最后一层零初始化；加载共享 SFB 权重后，初始化输出必须数值等价于 SFB-only。
- 训练协议保持 AID x4、seed 10、GT 192、batch 6、L1-only、420k、EMA 0.999。
- 质量和效率提升在完整实验前均为假设，不得写成结果。
- LPIPS 使用同一外部官方评估环境比较全部 checkpoint；本实现不把 LPIPS 包加入模型运行时依赖。

---

## File Structure

- Modify: `basicsr/archs/efmsr_arch.py` — MEPA telemetry、返回传播、group 聚合和 EFMSR 配置校验。
- Modify: `basicsr/archs/sfb.py` — `aggregate_mepa_guidance`、`MEPAGuidanceController` 和 `MEPAGuidedSpatialFrequencyBlock`。
- Create: `tests/test_efmsrv2_mepa_guided_sfb.py` — MG-SFB 独立单测、集成、梯度、checkpoint 和协议测试。
- Preserve: `tests/test_efmsrv2_sfb.py` — 原 SFB-only 回归合同，不重写。
- Create: `options/train/train_EFMSRv2_MGSFB_AID_x4.yml` — Full MG-SFB 正式训练。
- Create: `options/train/train_EFMSRv2_MGSFB_Detach_AID_x4.yml` — detach 消融。
- Create: `options/train/train_EFMSRv2_MGSFB_GateOnly_AID_x4.yml` — Gate-only 消融。
- Create: `options/train/train_EFMSRv2_MGSFB_ContributionOnly_AID_x4.yml` — contribution-only 消融。
- Create matching four files under `options/test/` — 独立 checkpoint 评估入口。
- Modify: `README.md` — 实现提交完成后写入唯一的版本托管区块。

### Task 1: Add MEPA expert telemetry without changing MEPA output

**Files:**
- Create: `tests/test_efmsrv2_mepa_guided_sfb.py`
- Modify: `basicsr/archs/efmsr_arch.py:520-582`

**Interfaces:**
- Consumes: `MultiScaleMoEBlock.forward(x: Tensor)` returning `Tensor`.
- Produces: `MultiScaleMoEBlock.forward(x: Tensor, return_guidance: bool = False) -> Tensor | tuple[Tensor, Tensor]`.
- Guidance tensor contract: `[B,6] = [p1,p2,p3,q1,q2,q3]`, finite, differentiable, with `sum(p)=1` and random non-degenerate inputs giving `sum(q)` numerically equal to one.

- [ ] **Step 1: Write failing telemetry and single-evaluation tests**

```python
def test_moe_guidance_preserves_output_and_normalizes_statistics():
    torch.manual_seed(10)
    module = MultiScaleMoEBlock(dim=12, reduction=3)
    x = torch.randn(2, 12, 9, 11, requires_grad=True)
    plain = module(x)
    guided, stats = module(x, return_guidance=True)
    assert torch.allclose(guided, plain, atol=0, rtol=0)
    assert stats.shape == (2, 6)
    assert torch.isfinite(stats).all()
    assert torch.allclose(stats[:, :3].sum(1), torch.ones(2), atol=1e-6)
    assert torch.allclose(stats[:, 3:].sum(1), torch.ones(2), atol=1e-5)
    guided.mean().backward()
    assert module.gate[1].weight.grad is not None
    assert module.exp1[0].weight.grad is not None


def test_moe_guidance_does_not_recompute_experts():
    module = MultiScaleMoEBlock(dim=12, reduction=3)
    counts = [0, 0, 0]
    handles = []
    for index, expert in enumerate((module.exp1, module.exp2, module.exp3)):
        handles.append(expert.register_forward_hook(
            lambda _m, _i, _o, index=index: counts.__setitem__(index, counts[index] + 1)
        ))
    module(torch.randn(1, 12, 8, 8), return_guidance=True)
    for handle in handles:
        handle.remove()
    assert counts == [1, 1, 1]
```

- [ ] **Step 2: Run the focused tests and verify the interface is absent**

Run: `python -m pytest tests/test_efmsrv2_mepa_guided_sfb.py -k "moe_guidance" -q`

Expected: FAIL because `MultiScaleMoEBlock.forward` does not accept `return_guidance`.

- [ ] **Step 3: Implement telemetry from already-computed expert outputs**

```python
def forward(self, x: Tensor, return_guidance: bool = False):
    weights = self.gate(x)
    expert_outputs = (self.exp1(x), self.exp2(x), self.exp3(x))
    weighted = sum(weights[:, i:i + 1] * value for i, value in enumerate(expert_outputs))
    output = x + weighted * self.out_scale
    if not return_guidance:
        return output
    probabilities = weights.flatten(1)
    energies = torch.stack(
        [value.abs().mean(dim=(1, 2, 3)) for value in expert_outputs], dim=1
    )
    raw = probabilities * energies
    denominator = raw.sum(dim=1, keepdim=True)
    eps = torch.finfo(raw.dtype).eps
    contributions = (raw + eps * probabilities) / (denominator + eps)
    return output, torch.cat((probabilities, contributions), dim=1)
```

The epsilon-weighted fallback makes `q=p` only when all expert energies are zero and keeps `sum(q)=1` without changing the MEPA output.

- [ ] **Step 4: Run telemetry tests**

Run: `python -m pytest tests/test_efmsrv2_mepa_guided_sfb.py -k "moe_guidance" -q`

Expected: 2 passed; output equality is exact and all three expert hooks fire once.

- [ ] **Step 5: Commit telemetry**

```bash
git add basicsr/archs/efmsr_arch.py tests/test_efmsrv2_mepa_guided_sfb.py
git commit -m "feat: expose MEPA expert guidance"
```

Rollback scope: the two listed files. Stop if plain and guided outputs differ or any expert is evaluated twice.

### Task 2: Implement the identity-initialized MG-SFB controller

**Files:**
- Modify: `basicsr/archs/sfb.py`
- Modify: `tests/test_efmsrv2_mepa_guided_sfb.py`

**Interfaces:**
- Produces: `aggregate_mepa_guidance(stats: Tensor, eps: float = 1e-8) -> Tensor`, mapping `[B,D,6]` to `[B,12]`.
- Produces: `MEPAGuidanceController(dim: int, num_channel_groups: int = 6, reduction: int = 8, guidance_mode: str = "full", detach_guidance: bool = False)`.
- Produces: `MEPAGuidedSpatialFrequencyBlock.forward(x: Tensor, group_residual: Tensor, expert_descriptor: Tensor) -> Tensor`.
- `guidance_mode` accepts `gate`, `contribution`, `full`; masked modes retain the same parameter shape but zero unavailable descriptors.

- [ ] **Step 1: Write failing aggregation, shape, identity and validation tests**

```python
def test_group_guidance_aggregation_has_fixed_shape_for_both_depths():
    for depth in (4, 6):
        stats = torch.randn(2, depth, 6)
        descriptor = aggregate_mepa_guidance(stats)
        assert descriptor.shape == (2, 12)
        assert torch.isfinite(descriptor).all()


@pytest.mark.parametrize("shape", [(2, 12, 16, 16), (1, 12, 15, 17)])
def test_mg_sfb_preserves_shape_and_starts_as_sfb(shape):
    torch.manual_seed(10)
    baseline = SpatialFrequencyBlock(shape[1]).eval()
    candidate = MEPAGuidedSpatialFrequencyBlock(
        shape[1], num_channel_groups=3, reduction=3
    ).eval()
    candidate.load_state_dict(baseline.state_dict(), strict=False)
    x = torch.randn(*shape)
    residual = torch.randn_like(x)
    descriptor = torch.randn(shape[0], 12)
    assert torch.equal(candidate(x, residual, descriptor), baseline(x))


def test_mg_sfb_rejects_invalid_channel_groups_and_mode():
    with pytest.raises(ValueError, match="num_channel_groups"):
        MEPAGuidedSpatialFrequencyBlock(12, num_channel_groups=5)
    with pytest.raises(ValueError, match="guidance_mode"):
        MEPAGuidedSpatialFrequencyBlock(12, guidance_mode="spatial")
```

- [ ] **Step 2: Run the focused tests and verify symbols are absent**

Run: `python -m pytest tests/test_efmsrv2_mepa_guided_sfb.py -k "aggregation or mg_sfb" -q`

Expected: collection or import FAIL because the new SFB symbols do not exist.

- [ ] **Step 3: Implement aggregation and controller**

```python
def aggregate_mepa_guidance(stats: Tensor, eps: float = 1e-8) -> Tensor:
    if stats.ndim != 3 or stats.shape[-1] != 6:
        raise ValueError(f"stats must have shape [B,D,6], but got {tuple(stats.shape)}.")
    mean = stats.mean(dim=1)
    variance = (stats - mean[:, None]).square().mean(dim=1)
    return torch.cat((mean, torch.sqrt(variance + eps)), dim=1)


class MEPAGuidanceController(nn.Module):
    def __init__(self, dim, num_channel_groups=6, reduction=8,
                 guidance_mode="full", detach_guidance=False):
        super().__init__()
        if dim <= 0 or num_channel_groups <= 0 or dim % num_channel_groups:
            raise ValueError("num_channel_groups must be positive and divide dim.")
        if guidance_mode not in {"gate", "contribution", "full"}:
            raise ValueError(f"Unknown guidance_mode: {guidance_mode!r}.")
        hidden = max(dim // reduction, 1)
        self.dim = dim
        self.num_channel_groups = num_channel_groups
        self.guidance_mode = guidance_mode
        self.detach_guidance = detach_guidance
        self.residual_projection = nn.Linear(dim, hidden)
        self.expert_projection = nn.Linear(12, hidden)
        self.activation = nn.GELU()
        self.output = nn.Linear(hidden, 2 * num_channel_groups)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
```

In `forward`, compute `d = group_residual.abs().mean((-2,-1))`; detach both `d` and `expert_descriptor` only when configured. For `gate`, retain descriptor columns `[0:3,6:9]`; for `contribution`, retain `[3:6,9:12]`; zero all other expert columns and `d`. For `full`, retain every input. Add projected descriptors, apply GELU, map to `[B,2G]`, use `1+tanh`, and `repeat_interleave(dim//G)` to return two `[B,C,1,1]` gains.

- [ ] **Step 4: Implement MG-SFB by subclassing the existing SFB**

```python
class MEPAGuidedSpatialFrequencyBlock(SpatialFrequencyBlock):
    def __init__(self, dim, num_channel_groups=6, reduction=8,
                 guidance_mode="full", detach_guidance=False):
        super().__init__(dim)
        self.guidance = MEPAGuidanceController(
            dim, num_channel_groups, reduction, guidance_mode, detach_guidance
        )

    def forward(self, x, group_residual, expert_descriptor):
        spatial_gain, spectral_gain = self.guidance(group_residual, expert_descriptor)
        spatial = spatial_gain * self.spatial(x)
        spectral = spectral_gain * self.spectral(x)
        return self.fusion(torch.cat((spatial, spectral), dim=1))
```

Export the three new symbols from `sfb.py.__all__` while preserving every existing name.

- [ ] **Step 5: Run focused and original SFB tests**

Run: `python -m pytest tests/test_efmsrv2_mepa_guided_sfb.py -k "aggregation or mg_sfb" tests/test_efmsrv2_sfb.py -q`

Expected: all selected MG-SFB tests and all original SFB tests pass.

- [ ] **Step 6: Commit the MG-SFB unit**

```bash
git add basicsr/archs/sfb.py tests/test_efmsrv2_mepa_guided_sfb.py
git commit -m "feat: add identity-initialized MG-SFB"
```

Rollback scope: the two listed files. Stop if initialized MG-SFB is not exactly equal to the copied SFB in CPU float32.

### Task 3: Propagate telemetry through MEPA and integrate the new group tail

**Files:**
- Modify: `basicsr/archs/efmsr_arch.py:729-820,1009-1190,1200-1335`
- Modify: `tests/test_efmsrv2_mepa_guided_sfb.py`

**Interfaces:**
- `MoEPreAttention.forward(..., return_moe_guidance: bool = False)` returns the old two-item tuple by default and a three-item tuple only when requested.
- `MEPAOnlyBlock.forward(..., return_moe_guidance: bool = False)` preserves the same conditional return contract.
- `AllMEPAGroup(group_tail="mepa_guided_sfb", mepa_sfb_num_channel_groups=6, mepa_sfb_guidance_mode="full", mepa_sfb_detach_guidance=False)` collects `[B,D,6]` telemetry.
- `EFMSR` exposes the same three MG-SFB arguments and passes them only to `AllMEPAGroup`.

- [ ] **Step 1: Write failing integration and backward-path tests**

```python
def test_mg_sfb_tail_has_expected_module_counts_and_x4_shape():
    model = _small_model(tail="mepa_guided_sfb", upscale=4).eval()
    assert sum(isinstance(m, MEPAGuidedSpatialFrequencyBlock) for m in model.modules()) == 6
    assert sum(isinstance(m, MoEPreAttention) for m in model.modules()) == 30
    assert sum(isinstance(m, FourierDynamicWindowAttention) for m in model.modules()) == 0
    with torch.no_grad():
        output = model(torch.randn(1, 3, 16, 16))
    assert output.shape == (1, 3, 64, 64)


def _guidance_only_gate_gradient(detach_guidance):
    moe = MultiScaleMoEBlock(dim=12, reduction=3)
    _, stats = moe(torch.randn(1, 12, 8, 8), return_guidance=True)
    descriptor = aggregate_mepa_guidance(torch.stack((stats, stats), dim=1))
    controller = MEPAGuidanceController(
        dim=12,
        num_channel_groups=3,
        reduction=3,
        guidance_mode="full",
        detach_guidance=detach_guidance,
    )
    nn.init.constant_(controller.output.weight, 0.1)
    spatial_gain, spectral_gain = controller(
        torch.randn(1, 12, 8, 8), descriptor
    )
    loss = spatial_gain.mean() + spectral_gain.mean()
    return torch.autograd.grad(
        loss, moe.gate[1].weight, allow_unused=True
    )[0]


def test_detach_switch_removes_only_guidance_controller_gradient():
    attached = _guidance_only_gate_gradient(False)
    detached = _guidance_only_gate_gradient(True)
    assert attached is not None and attached.abs().sum() > 0
    assert detached is None or torch.equal(detached, torch.zeros_like(detached))
```

The gradient isolation test constructs a loss depending only on controller gains; normal model losses also reach MEPA through the unchanged feature path and cannot prove detach semantics by themselves. The test deliberately replaces the zero-initialized final weight with a nonzero constant so guidance inputs have a measurable derivative.

- [ ] **Step 2: Run integration tests and verify the tail is rejected**

Run: `python -m pytest tests/test_efmsrv2_mepa_guided_sfb.py -k "tail or detach_switch" -q`

Expected: FAIL because `mepa_guided_sfb` and MG-SFB constructor arguments are not accepted.

- [ ] **Step 3: Add conditional telemetry returns**

In `MoEPreAttention`, call `self.moe(..., return_guidance=return_moe_guidance)` and unpack only in the enabled path. Return `(x, pfa_list)` by default or `(x, pfa_list, guidance)` when requested. Mirror this behavior in `MEPAOnlyBlock`; do not change `FMBlock`, `EFMGroup`, or existing callers.

- [ ] **Step 4: Aggregate group telemetry and residual**

Store `self.group_tail`. In an MG-SFB group, request guidance from every block, stack it on depth dimension, compute `expert_descriptor = aggregate_mepa_guidance(torch.stack(guidance, dim=1))`, and compute `group_residual = patch_unembed(x - res, x_size)` before the tail. Call the new tail as `self.conv(features, group_residual, expert_descriptor)`. Keep the current call `self.conv(features)` byte-for-byte for `conv` and `sfb`.

- [ ] **Step 5: Add EFMSR arguments and validation**

```python
mepa_sfb_num_channel_groups: int = 6,
mepa_sfb_guidance_mode: str = 'full',
mepa_sfb_detach_guidance: bool = False,
```

Accept tail values `conv`, `sfb`, `mepa_guided_sfb`. Require All-MEPA and `resi_connection='1conv'` for both SFB tail types. Pass the three arguments to each `AllMEPAGroup`. The `guidance_mode` key is the explicit implementation control needed for the approved Gate-only and contribution-only ablations; it defaults to `full` and does not affect existing modes.

- [ ] **Step 6: Add checkpoint and default-path regression tests**

Copy the six `spatial`, `spectral`, and `fusion` state-dict subtrees from an SFB model into an MG-SFB model with `strict=False`; assert missing keys are exclusively `.guidance.` keys and no unexpected keys exist. Keep and run `test_default_conv_tail_preserves_state_dict_keys` and all existing SFB tests.

- [ ] **Step 7: Run integration and regression tests**

Run: `python -m pytest tests/test_efmsrv2_mepa_guided_sfb.py tests/test_efmsrv2_sfb.py -q`

Expected: all tests pass; module counts are 30 MEPA, six MG-SFB, zero FDWA; existing `conv/sfb` tests remain green.

- [ ] **Step 8: Commit integration**

```bash
git add basicsr/archs/efmsr_arch.py tests/test_efmsrv2_mepa_guided_sfb.py
git commit -m "feat: integrate MEPA-guided group tails"
```

Rollback scope: the two listed files. Stop on any default state-dict key change, invalid output shape, non-finite gradient, or telemetry request from non-MG-SFB groups.

### Task 4: Add matched AID x4 training and evaluation configurations

**Files:**
- Create: `options/train/train_EFMSRv2_MGSFB_AID_x4.yml`
- Create: `options/train/train_EFMSRv2_MGSFB_Detach_AID_x4.yml`
- Create: `options/train/train_EFMSRv2_MGSFB_GateOnly_AID_x4.yml`
- Create: `options/train/train_EFMSRv2_MGSFB_ContributionOnly_AID_x4.yml`
- Create: `options/test/test_EFMSRv2_MGSFB_AID_x4.yml`
- Create: `options/test/test_EFMSRv2_MGSFB_Detach_AID_x4.yml`
- Create: `options/test/test_EFMSRv2_MGSFB_GateOnly_AID_x4.yml`
- Create: `options/test/test_EFMSRv2_MGSFB_ContributionOnly_AID_x4.yml`
- Modify: `tests/test_efmsrv2_mepa_guided_sfb.py`

**Interfaces:**
- Full: tail `mepa_guided_sfb`, groups 6, mode `full`, detach `false`.
- Detach: only name, checkpoint and detach differ from Full.
- Gate-only: only name, checkpoint and mode `gate` differ from Full.
- Contribution-only: only name, checkpoint and mode `contribution` differ from Full.

- [ ] **Step 1: Write failing config-parity tests**

Load the four new train configs and assert AID paths, x4, seed 10, batch 6, GT 192, depths, 420k, milestones, L1-only and EMA match `train_EFMSRv2_SFB_AID_x4.yml`. Normalize only experiment name and the four MG-SFB ablation keys before equality comparison. Repeat for test configs, normalizing name and checkpoint path; require PSNR/SSIM crop border 4 and Y-channel evaluation.

- [ ] **Step 2: Run config tests and verify files are absent**

Run: `python -m pytest tests/test_efmsrv2_mepa_guided_sfb.py -k "config or protocol" -q`

Expected: FAIL with `FileNotFoundError` for the first MG-SFB YAML.

- [ ] **Step 3: Derive all train configs from the SFB-only mother config**

Use these exact experiment names:

```text
Train_EFMSRv2_MGSFB_AID_x4_n1b6
Train_EFMSRv2_MGSFB_Detach_AID_x4_n1b6
Train_EFMSRv2_MGSFB_GateOnly_AID_x4_n1b6
Train_EFMSRv2_MGSFB_ContributionOnly_AID_x4_n1b6
```

Add the three MG-SFB network keys and change no optimizer, scheduler, dataset, loss, validation, seed, batch or iteration field.

- [ ] **Step 4: Create matching test configs**

Use checkpoint names `EFMSRv2_MGSFB_AID_x4.pth`, `EFMSRv2_MGSFB_Detach_AID_x4.pth`, `EFMSRv2_MGSFB_GateOnly_AID_x4.pth`, and `EFMSRv2_MGSFB_ContributionOnly_AID_x4.pth` under `experiments/pretrained_models/`.

- [ ] **Step 5: Run config tests**

Run: `python -m pytest tests/test_efmsrv2_mepa_guided_sfb.py -k "config or protocol" -q`

Expected: all config tests pass and normalized dictionaries equal the SFB-only mother config except the declared structural factor.

- [ ] **Step 6: Commit configs**

```bash
git add options/train/train_EFMSRv2_MGSFB_AID_x4.yml options/train/train_EFMSRv2_MGSFB_Detach_AID_x4.yml options/train/train_EFMSRv2_MGSFB_GateOnly_AID_x4.yml options/train/train_EFMSRv2_MGSFB_ContributionOnly_AID_x4.yml options/test/test_EFMSRv2_MGSFB_AID_x4.yml options/test/test_EFMSRv2_MGSFB_Detach_AID_x4.yml options/test/test_EFMSRv2_MGSFB_GateOnly_AID_x4.yml options/test/test_EFMSRv2_MGSFB_ContributionOnly_AID_x4.yml tests/test_efmsrv2_mepa_guided_sfb.py
git commit -m "config: add matched MG-SFB AID experiments"
```

Rollback scope: the nine listed files. Stop if any normalized non-ablation field differs.

### Task 5: Verify correctness, compatibility and measured structural cost

**Files:**
- Modify only if a test exposes a defect: `basicsr/archs/efmsr_arch.py`, `basicsr/archs/sfb.py`, `tests/test_efmsrv2_mepa_guided_sfb.py`
- Create: `planning-evidence/MG-SFB-FULL/structural-verification.md`

**Interfaces:**
- Consumes the Full MG-SFB registry/config and the SFB-only baseline.
- Produces commands, environment fingerprint, parameter counts and pass/fail evidence; no training-quality claims.

- [ ] **Step 1: Run syntax and full focused tests**

```bash
python -m py_compile basicsr/archs/efmsr_arch.py basicsr/archs/sfb.py
python -m pytest tests/test_efmsrv2_mepa_guided_sfb.py tests/test_efmsrv2_sfb.py -q
```

Expected: both commands exit 0.

- [ ] **Step 2: Run the repository test suite**

Run: `python -m pytest -q`

Expected: exit 0, with CUDA-only tests skipped when CUDA is unavailable.

- [ ] **Step 3: Measure parameter delta under one construction protocol**

Construct the SFB-only and Full MG-SFB models with the exact AID network dictionaries, calculate `sum(p.numel() for p in model.parameters())`, and record absolute and percentage delta. Acceptance: MG-SFB parameter increase is at most 1% of SFB-only and each controller final layer remains zero before training.

- [ ] **Step 4: Run CUDA AMP and timing checks when CUDA is available**

Use batch 1, LR input `3x64x64`, float32 and AMP separately, 20 warm-up iterations and 100 measured iterations on the same GPU. Synchronize CUDA before and after every timed interval; record median, p95, throughput and peak allocated memory. Acceptance: no NaN/Inf or OOM; latency and peak-VRAM increases are each at most 15%. On a CPU-only workstation, record `CUDA unavailable` rather than inventing measurements.

- [ ] **Step 5: Record structural evidence**

Write exact commit, Python/PyTorch/CUDA/GPU versions, commands, exit status, input shape, dtype, batch, parameter counts, timings or the CUDA-unavailable statement, start/end time and stop reason to `planning-evidence/MG-SFB-FULL/structural-verification.md`.

- [ ] **Step 6: Commit verified implementation evidence**

```bash
git add basicsr/archs/efmsr_arch.py basicsr/archs/sfb.py tests/test_efmsrv2_mepa_guided_sfb.py planning-evidence/MG-SFB-FULL/structural-verification.md
git commit -m "test: verify MG-SFB compatibility and cost"
```

Do not stage unchanged files. This commit is the stable implementation commit referenced by the version README.

### Task 6: Document the completed version in the root README

**Files:**
- Modify: `README.md`

**Interfaces:**
- Consumes: the verified implementation commit from Task 5.
- Produces: one Chinese `CODEX_VERSION_README` managed block at the top of the existing README.

- [ ] **Step 1: Generate the read-only handoff data for README coverage**

Run: `python C:\Users\64867\.codex\skills\isolate-major-changes\scripts\create_server_handoff.py --project .`

Expected: report uses baseline `9c1fa616bf2b33d50f3426e17f3e90865f2aa7f5`; only `.codex-isolation.json` is uncommitted and local-only.

- [ ] **Step 2: Insert exactly one managed block**

Place `<!-- CODEX_VERSION_README:START -->` at byte zero and preserve the entire upstream README after `<!-- CODEX_VERSION_README:END -->`. Include all nine headings required by `isolate-major-changes`, full branch/baseline/implementation hashes, original architecture, MG-SFB changes, configuration keys, verification evidence, limitations, training commands, rollback and all handoff file categories.

- [ ] **Step 3: Validate the README before committing**

Run: `python C:\Users\64867\.codex\skills\isolate-major-changes\scripts\validate_version_readme.py --project .`

Expected: JSON contains `"status": "VALID"`.

- [ ] **Step 4: Commit README separately**

```bash
git add README.md
git commit -m "docs: document MG-SFB version"
```

- [ ] **Step 5: Validate the committed README again**

Run the validator from Step 3 again. Expected: `VALID`, with the documented implementation commit remaining an ancestor of HEAD.

Rollback scope: the single README managed block; preserve upstream README content.

### Task 7: Generate the server-training handoff without uploading

**Files:**
- No project file mutation.

**Interfaces:**
- Consumes: isolation manifest, baseline commit, current HEAD and validated README.
- Produces: read-only upload/delete/training checklist.

- [ ] **Step 1: Confirm worktree state**

Run: `git status --short`

Expected: only `?? .codex-isolation.json`.

- [ ] **Step 2: Generate final handoff**

Run: `python C:\Users\64867\.codex\skills\isolate-major-changes\scripts\create_server_handoff.py --project .`

Expected: `READY`; categories include required upload, recommended upload, local-only and server deletion; dependency/build changes and deletions explicitly show `无` when empty.

- [ ] **Step 3: Deliver exact server commands**

Formal Full MG-SFB launch command:

```bash
torchrun --nproc-per-node=1 --master-port=4321 basicsr/train.py -opt options/train/train_EFMSRv2_MGSFB_AID_x4.yml --launcher pytorch
```

Also list commands for Detach, Gate-only and Contribution-only configs. Report full branch, baseline, HEAD, project path, all uncommitted paths and dependency changes. Do not connect, copy, synchronize, delete or upload server files.

## Execution order and gates

Execute Tasks 1-4 with TDD and their individual commits. Task 5 is the implementation acceptance gate. Do not start full AID training during implementation. Task 6 may start only after Task 5 has a stable verified commit. Task 7 may start only after the README commit validates successfully.
