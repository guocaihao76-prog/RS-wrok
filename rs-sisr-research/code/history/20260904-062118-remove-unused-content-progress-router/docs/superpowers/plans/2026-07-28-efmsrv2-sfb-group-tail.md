# EFMSRv2 SFB Group Tail Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add six configurable spatial-frequency group tails to the 30-MEPA EFMSRv2 and provide matched AID x4 420k baseline/SFB experiment entry points.

**Architecture:** Put the reusable spatial-frequency tensor transform in `basicsr/archs/sfb.py`, then select it only inside `AllMEPAGroup` through `EFMSR(all_mepa_group_tail="sfb")`. Preserve the default convolution path and every MEPA/PFA/SMM/reconstruction behavior, and isolate the experiment with paired AID configurations.

**Tech Stack:** Python 3.10, PyTorch 2.1.1/2.1.2 cu118, BasicSR registry/configuration, PyYAML, pytest, CUDA AMP.

## Global Constraints

- Work only in branch `codex/20260728-142736-sfb-group-tail-aid-x4` and its isolated worktree.
- Preserve `main@c611652` as the rollback baseline.
- Keep exactly 30 MEPA and zero FDWA modules in EFMSRv2.
- Replace only six `AllMEPAGroup.conv` tails; do not modify `conv_after_body`.
- Use AID x4, 420k iterations, L1-only, seed 10, batch 6, GT patch 192, and the approved scheduler.
- Do not modify PFA, SMM CUDA, experts, top-k, layer scale, loss, or reconstruction.
- Do not claim unmeasured PSNR, SSIM, or LPIPS gains.

---

### Task 1: Add failing SFB and integration tests

**Files:**
- Create: `tests/test_efmsrv2_sfb.py`
- Inspect: `tests/test_efmsr_all_mepa.py`

**Interfaces:**
- Consumes: future `SpatialFrequencyBlock`, existing `EFMSR`, `MoEPreAttention`, and `FourierDynamicWindowAttention`.
- Produces: shape, gradient, AMP, module-count, validation, state-key, config-parity, and forward regression checks.

- [ ] **Step 1: Stub optional profiling and SMM imports exactly as existing architecture tests do.**

```python
sys.modules.setdefault("smm_cuda", types.ModuleType("smm_cuda"))
```

- [ ] **Step 2: Add CPU shape and finite-gradient tests.**

```python
@pytest.mark.parametrize("shape", [(2, 12, 16, 16), (1, 12, 15, 17)])
def test_sfb_preserves_shape_and_finite_gradients(shape):
    module = SpatialFrequencyBlock(shape[1])
    x = torch.randn(*shape, requires_grad=True)
    output = module(x)
    output.square().mean().backward()
    assert output.shape == x.shape
    assert torch.isfinite(output).all()
    assert torch.isfinite(x.grad).all()
```

- [ ] **Step 3: Add a CUDA-only AMP forward/backward test.**

Use float32 master parameters inside `torch.autocast(device_type="cuda", dtype=torch.float16)` and assert finite output, input gradient, and parameter gradients. Mark it skipped when CUDA is unavailable.

- [ ] **Step 4: Add architecture and constructor-validation tests.**

Assert six `SpatialFrequencyBlock`, 30 `MoEPreAttention`, zero `FourierDynamicWindowAttention`, unchanged MEPA shifts/layer IDs, and clear `ValueError` for an unknown tail or SFB on `all_mepa=False`.

- [ ] **Step 5: Add default-state and x4 forward regression tests.**

Construct two default All-MEPA models and assert identical state-dict key sequences. Run a 16x16 x4 smoke input and assert `1x3x64x64`.

- [ ] **Step 6: Add YAML assertions and parity normalization.**

Load all four AID files, assert the approved protocol, then normalize experiment name, checkpoint path, and `all_mepa_group_tail`; require baseline and SFB dictionaries to be equal.

- [ ] **Step 7: Run the focused test and verify it fails because SFB is absent.**

```powershell
C:\Users\64867\.conda\envs\basicsr-lab\python.exe -m pytest tests/test_efmsrv2_sfb.py -q
```

Expected: collection fails on the missing `basicsr.archs.sfb` module.

### Task 2: Implement the standalone spatial-frequency block

**Files:**
- Create: `basicsr/archs/sfb.py`
- Test: `tests/test_efmsrv2_sfb.py`

**Interfaces:**
- Produces: `SpatialResidualBranch(dim)`, `FourierUnit(dim, fft_norm="ortho")`, `SpectralTransform(dim)`, and `SpatialFrequencyBlock(dim)`; every forward maps `[B,C,H,W]` to the same shape.

- [ ] **Step 1: Implement the two-convolution spatial residual.**

```python
return self.body(x) + x
```

- [ ] **Step 2: Implement real/imaginary packing in `FourierUnit.forward`.**

Use `torch.fft.rfft2`, stack real and imaginary parts, reshape to `2C`, apply the 1x1 mixer and LeakyReLU, reconstruct a complex tensor, and call `torch.fft.irfft2(..., s=x.shape[-2:])`.

- [ ] **Step 3: Make the Fourier path AMP-safe.**

When input dtype is float16 or bfloat16, enter `torch.autocast(device_type=x.device.type, enabled=False)`, convert the input to float32, execute FFT and the float32 mixer, then cast the reconstructed result back to the original dtype.

- [ ] **Step 4: Implement channel reduction/restoration and spatial-frequency fusion.**

Require an even positive channel count. Reduce to `C/2`, add the Fourier residual at reduced width, restore to `C`, concatenate with the spatial result, and fuse `2C -> C`.

- [ ] **Step 5: Run only standalone SFB tests.**

```powershell
C:\Users\64867\.conda\envs\basicsr-lab\python.exe -m pytest tests/test_efmsrv2_sfb.py -q -k "sfb_preserves or amp"
```

Expected: CPU tests PASS; CUDA test PASS when available or SKIP otherwise.

### Task 3: Integrate SFB without changing the default path

**Files:**
- Modify: `basicsr/archs/efmsr_arch.py`
- Test: `tests/test_efmsrv2_sfb.py`
- Test: `tests/test_efmsr_all_mepa.py`

**Interfaces:**
- Consumes: `SpatialFrequencyBlock`.
- Produces: `EFMSR(..., all_mepa_group_tail: str = "conv")` and `AllMEPAGroup(..., group_tail: str = "conv")`.

- [ ] **Step 1: Import `SpatialFrequencyBlock` and add the two constructor parameters with default `"conv"`.**

- [ ] **Step 2: Validate the model-level combination.**

```python
if all_mepa_group_tail not in {"conv", "sfb"}:
    raise ValueError(...)
if not all_mepa and all_mepa_group_tail != "conv":
    raise ValueError(...)
```

- [ ] **Step 3: Preserve `self.conv` for the default path and select SFB only for All-MEPA.**

Require `resi_connection == "1conv"` for SFB. Leave the existing 1conv/3conv construction byte-for-byte equivalent for `group_tail="conv"`.

- [ ] **Step 4: Pass `all_mepa_group_tail` only when constructing `AllMEPAGroup`.**

Do not pass the argument to `EFMGroup`; retain the existing Fourier baseline constructor surface.

- [ ] **Step 5: Run architecture regressions.**

```powershell
C:\Users\64867\.conda\envs\basicsr-lab\python.exe -m pytest tests/test_efmsrv2_sfb.py tests/test_efmsr_all_mepa.py -q
```

Expected: architecture tests PASS; YAML tests fail only until Task 4 creates configs.

### Task 4: Add matched AID x4 experiment configurations

**Files:**
- Create: `options/train/train_EFMSRv2_AID_x4.yml`
- Create: `options/train/train_EFMSRv2_SFB_AID_x4.yml`
- Create: `options/test/test_EFMSRv2_AID_x4.yml`
- Create: `options/test/test_EFMSRv2_SFB_AID_x4.yml`
- Test: `tests/test_efmsrv2_sfb.py`

**Interfaces:**
- Consumes: `EFMSR(all_mepa=True, depths=[4,4,4,6,6,6], all_mepa_group_tail=...)`.
- Produces: from-scratch baseline/SFB training and checkpoint-isolated evaluation commands.

- [ ] **Step 1: Create the baseline training YAML from the approved AID protocol.**

Set `name: Train_EFMSRv2_AID_x4_n1b6`, `num_gpu: 1`, AID paths, `gt_size: 192`, `batch_size_per_gpu: 6`, `depths: [4,4,4,6,6,6]`, `all_mepa: true`, `all_mepa_group_tail: conv`, total 420k, and L1-only.

- [ ] **Step 2: Create the SFB training YAML by changing only name and tail.**

Set `name: Train_EFMSRv2_SFB_AID_x4_n1b6` and `all_mepa_group_tail: sfb`; leave every other field identical.

- [ ] **Step 3: Create paired AID test YAML files.**

Use the AID validation split, PSNR/SSIM crop border 4 on Y, and checkpoint paths `experiments/pretrained_models/EFMSRv2_AID_x4.pth` and `experiments/pretrained_models/EFMSRv2_SFB_AID_x4.pth`.

- [ ] **Step 4: Run YAML parity and full focused tests.**

```powershell
C:\Users\64867\.conda\envs\basicsr-lab\python.exe -m pytest tests/test_efmsrv2_sfb.py tests/test_efmsr_all_mepa.py -q
```

Expected: PASS, with only the CUDA AMP test optionally skipped.

### Task 5: Verify and commit the isolated implementation

**Files:**
- Verify all files listed above.

**Interfaces:**
- Produces: reproducible local verification evidence and a commit on the isolated SFB branch.

- [ ] **Step 1: Compile changed Python files.**

```powershell
C:\Users\64867\.conda\envs\basicsr-lab\python.exe -m py_compile basicsr/archs/sfb.py basicsr/archs/efmsr_arch.py tests/test_efmsrv2_sfb.py
```

- [ ] **Step 2: Run all repository tests.**

```powershell
C:\Users\64867\.conda\envs\basicsr-lab\python.exe -m pytest tests -q
```

- [ ] **Step 3: Record branch status and source-baseline cleanliness.**

Require the original `main` worktree to remain clean at `c611652`. Exclude the local `.codex-isolation.json` from staging.

- [ ] **Step 4: Commit only design, plan, code, configs, and tests.**

```powershell
git add docs/superpowers/specs/2026-07-28-efmsrv2-sfb-group-tail-design.md docs/superpowers/plans/2026-07-28-efmsrv2-sfb-group-tail.md basicsr/archs/sfb.py basicsr/archs/efmsr_arch.py tests/test_efmsrv2_sfb.py options/train/train_EFMSRv2_AID_x4.yml options/train/train_EFMSRv2_SFB_AID_x4.yml options/test/test_EFMSRv2_AID_x4.yml options/test/test_EFMSRv2_SFB_AID_x4.yml
git commit -m "feat: add EFMSRv2 SFB group tail"
```

- [ ] **Step 5: Report exact training entry points and evidence limits.**

State that no training or metric gain was produced locally. Provide the two training commands, the test commands, branch, worktree, baseline commit, and rollback source.
