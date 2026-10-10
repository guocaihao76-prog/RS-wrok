# EFMSR All-MEPA Ablation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an isolated classical x4 EFMSR ablation variant containing 30 MEPA modules, split evenly between W-MSA and SW-MSA positions, while preserving all non-FDWA architecture and experiment details.

**Architecture:** Keep the original `EFMSR` path unchanged and add an `all_mepa` construction path. In that path, each explicit depth entry counts individual MEPA modules; adjacent W-MSA/SW-MSA MEPA pairs share the original PFA `layer_id/topk`, use independent PFA state streams, and retain one layer-scale residual per attention position.

**Tech Stack:** Python 3.10+, PyTorch, BasicSR registry/configuration, PyYAML, pytest.

## Global Constraints

- All-MEPA depths are exactly `(4, 4, 4, 6, 6, 6)`.
- The model contains exactly 30 `MoEPreAttention` and zero `FourierDynamicWindowAttention` instances in its deep body.
- Shift sizes alternate `0, window_size // 2`; with `window_size=16`, counts are 15 W-MSA and 15 SW-MSA.
- Adjacent MEPA pairs share one of the original 15 `layer_id/topk` stages.
- Original EFMSR behavior and existing YAML files remain unchanged.
- No unmeasured performance claim is allowed.

---

### Task 1: Add structural regression tests

**Files:**
- Create: `tests/test_efmsr_all_mepa.py`

**Interfaces:**
- Consumes: `EFMSR`, `MoEPreAttention`, and `FourierDynamicWindowAttention` from `basicsr.archs.efmsr_arch`.
- Produces: pytest checks for module counts, shift alternation, PFA layer mapping, original-model preservation, YAML configuration, and output shape.

- [ ] **Step 1: Write tests that construct `EFMSR(all_mepa=True, depths=(4,4,4,6,6,6))` and assert group lengths `[4,4,4,6,6,6]`.**

- [ ] **Step 2: Assert 30 `MoEPreAttention`, zero `FourierDynamicWindowAttention`, shifts `[0,8] * 15`, and layer IDs `[0,0,1,1,...,14,14]`.**

- [ ] **Step 3: Construct the original default path and assert 15 FDWA plus 15 MEPA, proving the control model was not changed.**

- [ ] **Step 4: Parse the two new YAML files and assert the model flag, depths, unchanged classical hyperparameters, and checkpoint isolation.**

- [ ] **Step 5: Run the focused test and confirm it initially fails because the all-MEPA path and YAML files do not exist.**

Run: `C:\Users\64867\.conda\envs\basicsr-lab\python.exe -m pytest tests/test_efmsr_all_mepa.py -q`

Expected: FAIL on the missing `all_mepa` constructor argument or missing configuration files.

### Task 2: Implement the all-MEPA architecture path

**Files:**
- Modify: `basicsr/archs/efmsr_arch.py`
- Test: `tests/test_efmsr_all_mepa.py`

**Interfaces:**
- Consumes: existing `MoEPreAttention`, `PatchEmbed`, `PatchUnEmbed`, and group/model arguments.
- Produces: `MEPAOnlyBlock`, `AllMEPAGroup`, and optional `EFMSR(..., all_mepa: bool = False)` behavior.

- [ ] **Step 1: Add `MEPAOnlyBlock` with one unchanged `MoEPreAttention` and one `1e-4` learnable layer scale.**

Its forward operation is exactly:

```python
res = x
x, pfa_list = self.mepa_block(x, pfa_list, x_size, params)
x = x + res * self.scale
return x, pfa_list
```

- [ ] **Step 2: Add `AllMEPAGroup`, reject odd depths, construct alternating shifts, and map `layer_id + i // 2`.**

```python
shift_size = 0 if i % 2 == 0 else window_size // 2
pair_layer_id = layer_id + i // 2
```

- [ ] **Step 3: In the group forward pass, route even blocks through the W-MSA PFA stream and odd blocks through the SW-MSA PFA stream, then reuse the unchanged group convolution and residual path.**

- [ ] **Step 4: Add `all_mepa=False` to `EFMSR`; select `AllMEPAGroup` only when true and increment the global PFA layer counter by `depth // 2` instead of `depth`.**

- [ ] **Step 5: Keep `forward_features`' two independent state objects and pass them through either group implementation without changing tensor flow.**

- [ ] **Step 6: Run structural tests.**

Run: `C:\Users\64867\.conda\envs\basicsr-lab\python.exe -m pytest tests/test_efmsr_all_mepa.py -q`

Expected: architecture assertions PASS; configuration assertions still FAIL until Task 3.

### Task 3: Add isolated x4 experiment configurations

**Files:**
- Create: `options/train/train_EFMSR_AllMEPA_x4.yml`
- Create: `options/test/test_EFMSR_AllMEPA_x4.yml`
- Test: `tests/test_efmsr_all_mepa.py`

**Interfaces:**
- Consumes: existing classical x4 training/test settings and `EFMSR(all_mepa=True)`.
- Produces: independent train/test entry points for the ablation.

- [ ] **Step 1: Copy the classical x4 training protocol, change only the experiment name, add `all_mepa: true`, set depths to `[4,4,4,6,6,6]`, and set `pretrain_network_g: ~`.**

- [ ] **Step 2: Copy the classical x4 test protocol, change only the experiment name, add the flag/depths, and point `pretrain_network_g` to `experiments/pretrained_models/EFMSR_AllMEPA_x4.pth`.**

- [ ] **Step 3: Run the full focused test.**

Run: `C:\Users\64867\.conda\envs\basicsr-lab\python.exe -m pytest tests/test_efmsr_all_mepa.py -q`

Expected: PASS.

### Task 4: Perform syntax, configuration, and forward validation

**Files:**
- Verify: `basicsr/archs/efmsr_arch.py`
- Verify: `options/train/train_EFMSR_AllMEPA_x4.yml`
- Verify: `options/test/test_EFMSR_AllMEPA_x4.yml`
- Verify: `tests/test_efmsr_all_mepa.py`

**Interfaces:**
- Consumes: completed implementation and configs.
- Produces: reproducible verification evidence and an exact modified-file list.

- [ ] **Step 1: Compile the changed Python files.**

Run: `C:\Users\64867\.conda\envs\basicsr-lab\python.exe -m py_compile basicsr/archs/efmsr_arch.py tests/test_efmsr_all_mepa.py`

Expected: exit code 0.

- [ ] **Step 2: Run the focused tests with a fixed seed.**

Run: `C:\Users\64867\.conda\envs\basicsr-lab\python.exe -m pytest tests/test_efmsr_all_mepa.py -q`

Expected: PASS.

- [ ] **Step 3: Run a small non-sparse forward smoke test using `num_topk=(256,) * 15` so that missing compiled `smm_cuda` kernels do not invalidate tensor-flow verification.**

Expected output shape for a `1x3x16x16` x4 input: `1x3x64x64`.

- [ ] **Step 4: Inspect the final diff/status and report every modified or created file.**
