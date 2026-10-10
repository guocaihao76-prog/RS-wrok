# EFMSRv2 SFB + Spatial-MoE Last-3 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a lightweight four-scale spatial correction to the existing global MoE gate in the last three EFMSRv2 groups while retaining all six SFB tails and the approved AID x4 protocol.

**Architecture:** A standalone `SpatialMoERouter` projects `C` channels to `C/8`, extracts native, half, quarter, and eighth-scale depthwise features, and emits three spatial expert logits. `MultiScaleMoEBlock` adds these logits to its existing global logits through a zero-initialized scalar, and `EFMSR` controls placement with `spatial_moe_groups=none|last3|all`.

**Tech Stack:** Python 3.10, PyTorch, BasicSR registry/configuration, pytest, YAML, Git worktree.

## Global Constraints

- Work only in `C:\Users\64867\Documents\GitHub\RS-wrok\research\EFMSR-codeandpaper\EFMSR-main (1)\EFMSR-main-worktrees\20260729-030016-sfb-spatial-moe-last3-aid-x4`.
- Preserve the completed SFB commit `9c1fa616bf2b33d50f3426e17f3e90865f2aa7f5` and all six `SpatialFrequencyBlock` group tails.
- Keep 30 MEPA modules, W-MSA/SW-MSA shifts, PFA state, top-k schedule, ConvFFN, SMM, reconstruction, and L1-only training unchanged.
- Enable spatial routing only for groups 3, 4, and 5 in the formal configuration, totaling 18 MEPA modules.
- Keep the default `spatial_moe_groups="none"` path state-dict compatible with the completed SFB implementation.
- Add no external dependency and no automatic server action.
- Treat all quality gains as hypotheses until matched training and evaluation generate evidence.

---

### Task 1: Add failing standalone router and integration tests

**Files:**
- Create: `tests/test_efmsrv2_spatial_moe.py`
- Inspect: `basicsr/archs/efmsr_arch.py`
- Inspect: `tests/test_efmsrv2_sfb.py`

**Interfaces:**
- Consumes: future `basicsr.archs.spatial_moe.SpatialMoERouter` and future `EFMSR(spatial_moe_groups=...)`.
- Produces: executable contracts for router shape, normalization, gradients, initialization, model placement, compatibility, parameter budget, and configuration equivalence.

- [ ] **Step 1: Add optional-import stubs and a small-model factory.**

Use the same `fvcore`, `thop`, and `smm_cuda` stubs as `tests/test_efmsrv2_sfb.py`. Define:

```python
def _small_model(*, spatial_moe_groups="none", all_mepa=True, tail="sfb", upscale=2):
    return EFMSR(
        upscale=upscale,
        img_size=16,
        embed_dim=36,
        depths=(4, 4, 4, 6, 6, 6),
        num_feat=8,
        window_size=16,
        num_heads=(3, 3, 3, 3, 3, 3),
        num_topk=(256,) * 15,
        conv_ffn_kernel_size=3,
        all_mepa=all_mepa,
        all_mepa_group_tail=tail,
        spatial_moe_groups=spatial_moe_groups,
    )
```

- [ ] **Step 2: Test router logits and normalized routing on regular, irregular, and small inputs.**

For `(2,16,16)`, `(15,17)`, and `(5,7)`, require logits and weights shaped `[B,3,H,W]`, finite values, non-negative weights, and `weights.sum(dim=1) == 1` within `1e-6`.

- [ ] **Step 3: Test zero initialization and finite gradients.**

Require every spatial block's scalar `spatial_alpha` to equal zero initially. Test a separate router with a nonzero scalar path so the input and every router parameter receive finite gradients.

- [ ] **Step 4: Test exact fallback equivalence.**

Construct global-only and spatial-enabled `MultiScaleMoEBlock` instances, copy all shared parameters, keep `spatial_alpha=0`, and require identical routing weights and outputs within `rtol=1e-6, atol=1e-7`.

- [ ] **Step 5: Test model scope and module counts.**

Require modes `none`, `last3`, and `all` to create 0, 18, and 30 `SpatialMoERouter` instances. For `last3`, require per-group counts `[0,0,0,6,6,6]`, 30 `MoEPreAttention`, six `SpatialFrequencyBlock`, and zero `FourierDynamicWindowAttention`.

- [ ] **Step 6: Test invalid modes, original-path rejection, and compatibility.**

Require `ValueError` for unknown modes and for non-`none` modes with `all_mepa=False`. Require omitted mode and explicit `none` to have identical state-dict keys and tensor values under the same seed.

- [ ] **Step 7: Test the formal parameter ceiling.**

Instantiate 18 routers at `dim=180` and require their total parameters, including one scalar per routed block, to be less than `120_000`.

- [ ] **Step 8: Run the focused test and verify it fails before implementation.**

Run:

```powershell
C:\Users\64867\.conda\envs\basicsr-lab\python.exe -m pytest tests/test_efmsrv2_spatial_moe.py -q
```

Expected: collection fails because `basicsr.archs.spatial_moe` does not exist.

- [ ] **Step 9: Commit the failing test.**

```powershell
git add tests/test_efmsrv2_spatial_moe.py
git commit -m "test: define EFMSRv2 spatial MoE contracts"
```

### Task 2: Implement the standalone four-scale router

**Files:**
- Create: `basicsr/archs/spatial_moe.py`
- Test: `tests/test_efmsrv2_spatial_moe.py`

**Interfaces:**
- Consumes: `Tensor [B,C,H,W]`, `dim: int`, `num_experts: int = 3`, `reduction: int = 8`.
- Produces: `SpatialMoERouter.forward(x) -> Tensor [B,3,H,W]` containing unnormalized spatial logits.

- [ ] **Step 1: Add constructor validation and projection.**

Reject non-positive dimensions, `dim < reduction`, non-positive reduction, and `num_experts != 3`. Set `hidden_dim = dim // reduction` and create `Conv2d(dim, hidden_dim, 1)` followed by `GELU`.

- [ ] **Step 2: Add four depthwise branches.**

Create native/half/quarter/eighth `Conv2d(hidden_dim, hidden_dim, kernel, padding=kernel//2, groups=hidden_dim)` layers with kernels `3,7,5,3`, each followed by GELU.

- [ ] **Step 3: Add safe pooling and resizing.**

Implement a private helper that computes `(max(1,H//scale), max(1,W//scale))`, applies `adaptive_max_pool2d`, runs the branch, and resizes with `bilinear, align_corners=False`.

- [ ] **Step 4: Fuse to three logits.**

Concatenate the four branch outputs into `4 * hidden_dim` channels and apply `Conv2d(4 * hidden_dim, 3, 1)`. Do not apply sigmoid or softmax.

- [ ] **Step 5: Run standalone shape and gradient tests.**

```powershell
C:\Users\64867\.conda\envs\basicsr-lab\python.exe -m pytest tests/test_efmsrv2_spatial_moe.py -q -k "router and not model"
```

Expected: standalone router tests pass; integration tests remain failing.

- [ ] **Step 6: Commit the router.**

```powershell
git add basicsr/archs/spatial_moe.py tests/test_efmsrv2_spatial_moe.py
git commit -m "feat: add lightweight spatial MoE router"
```

### Task 3: Integrate spatial correction into the last three groups

**Files:**
- Modify: `basicsr/archs/efmsr_arch.py:520-578`
- Modify: `basicsr/archs/efmsr_arch.py:729-836`
- Modify: `basicsr/archs/efmsr_arch.py:1038-1200`
- Modify: `basicsr/archs/efmsr_arch.py:1220-1360`
- Test: `tests/test_efmsrv2_spatial_moe.py`

**Interfaces:**
- Consumes: `SpatialMoERouter`, `spatial_moe: bool`, and `spatial_moe_groups: str`.
- Produces: `MultiScaleMoEBlock.routing_weights(x)`, `EFMSR(spatial_moe_groups="none|last3|all")`, and exact last-three placement.

- [ ] **Step 1: Extend `MultiScaleMoEBlock` without renaming shared parameters.**

Add `spatial_moe: bool = False`. Keep `self.gate` and its convolution indices, remove only the final parameter-free `nn.Softmax`, and add `self.softmax = nn.Softmax(dim=1)`. When enabled, create `self.spatial_router = SpatialMoERouter(dim, 3, reduction)` and `self.spatial_alpha = nn.Parameter(torch.zeros(1))`; otherwise keep both absent.

- [ ] **Step 2: Add side-effect-free routing and use it in forward.**

```python
def routing_weights(self, x):
    logits = self.gate(x)
    if self.spatial_router is not None:
        logits = logits + self.spatial_alpha * self.spatial_router(x)
    return self.softmax(logits)
```

Use these weights with the unchanged 3x3, 5x5, and 7x7 experts and unchanged `out_scale` residual.

- [ ] **Step 3: Thread one boolean through MEPA constructors.**

Add `spatial_moe=False` to `MoEPreAttention`, `MEPAOnlyBlock`, and `AllMEPAGroup`; pass it unchanged until `MultiScaleMoEBlock(dim, spatial_moe=spatial_moe)`.

- [ ] **Step 4: Add validated model-level placement.**

Add `spatial_moe_groups: str = "none"` to `EFMSR`. Accept only `none`, `last3`, and `all`; require `all_mepa=True` for non-`none`. For group index `i`, pass spatial routing when mode is `all`, or when mode is `last3` and `i >= len(depths) - 3`.

- [ ] **Step 5: Run focused integration and existing regressions.**

```powershell
C:\Users\64867\.conda\envs\basicsr-lab\python.exe -m pytest tests/test_efmsrv2_spatial_moe.py tests/test_efmsrv2_sfb.py tests/test_efmsr_all_mepa.py -q
```

Expected: all tests pass, with CUDA-only tests skipped when CUDA is unavailable.

- [ ] **Step 6: Commit integration.**

```powershell
git add basicsr/archs/efmsr_arch.py tests/test_efmsrv2_spatial_moe.py
git commit -m "feat: route last EFMSRv2 groups spatially"
```

### Task 4: Add matched AID x4 combined-model entry points

**Files:**
- Create: `options/train/train_EFMSRv2_SFB_SpatialMoE_Last3_AID_x4.yml`
- Create: `options/test/test_EFMSRv2_SFB_SpatialMoE_Last3_AID_x4.yml`
- Modify: `tests/test_efmsrv2_spatial_moe.py`

**Interfaces:**
- Consumes: completed SFB AID configurations and `spatial_moe_groups=last3`.
- Produces: from-scratch combined training and isolated checkpoint evaluation commands.

- [ ] **Step 1: Add config tests before the files exist.**

Load SFB and combined YAML files. Normalize experiment name, `spatial_moe_groups`, and test checkpoint path, then require complete dictionary equality. Require `all_mepa_group_tail == "sfb"`, `spatial_moe_groups == "last3"`, L1-only, 420k iterations, seed 10, and AID paths.

- [ ] **Step 2: Run config tests and verify missing-file failure.**

```powershell
C:\Users\64867\.conda\envs\basicsr-lab\python.exe -m pytest tests/test_efmsrv2_spatial_moe.py -q -k config
```

Expected: failure because the combined YAML files do not exist.

- [ ] **Step 3: Create the training configuration.**

Copy `train_EFMSRv2_SFB_AID_x4.yml`, set `name: Train_EFMSRv2_SFB_SpatialMoE_Last3_AID_x4_n1b6`, and add `spatial_moe_groups: last3` under `network_g`. Change no other field.

- [ ] **Step 4: Create the test configuration.**

Copy `test_EFMSRv2_SFB_AID_x4.yml`, set `name: Test_EFMSRv2_SFB_SpatialMoE_Last3_AID_x4`, add `spatial_moe_groups: last3`, and set `pretrain_network_g: experiments/pretrained_models/EFMSRv2_SFB_SpatialMoE_Last3_AID_x4.pth`.

- [ ] **Step 5: Run config and full focused tests.**

```powershell
C:\Users\64867\.conda\envs\basicsr-lab\python.exe -m pytest tests/test_efmsrv2_spatial_moe.py tests/test_efmsrv2_sfb.py tests/test_efmsr_all_mepa.py -q
```

- [ ] **Step 6: Commit configurations.**

```powershell
git add options/train/train_EFMSRv2_SFB_SpatialMoE_Last3_AID_x4.yml options/test/test_EFMSRv2_SFB_SpatialMoE_Last3_AID_x4.yml tests/test_efmsrv2_spatial_moe.py
git commit -m "config: add SFB spatial MoE AID experiment"
```

### Task 5: Final verification and server handoff

**Files:**
- Verify all files changed since `c61165251f25aa64094eaf291e93f54f3988e67b`.

**Interfaces:**
- Produces: reproducible local verification, one implementation commit set, and a read-only server upload/delete checklist.

- [ ] **Step 1: Compile implementation and tests.**

```powershell
C:\Users\64867\.conda\envs\basicsr-lab\python.exe -m py_compile basicsr/archs/spatial_moe.py basicsr/archs/efmsr_arch.py tests/test_efmsrv2_spatial_moe.py
```

- [ ] **Step 2: Run all relevant regressions.**

```powershell
C:\Users\64867\.conda\envs\basicsr-lab\python.exe -m pytest tests/test_efmsrv2_spatial_moe.py tests/test_efmsrv2_sfb.py tests/test_efmsr_all_mepa.py -q
```

- [ ] **Step 3: Inspect exact diff and worktree state.**

```powershell
git diff --check
git status --short
git log --oneline -8
```

Only `.codex-isolation.json` may remain untracked.

- [ ] **Step 4: Generate the mandatory read-only server handoff.**

```powershell
C:\Users\64867\.conda\envs\basicsr-lab\python.exe C:\Users\64867\.codex\skills\isolate-major-changes\scripts\create_server_handoff.py --project "C:\Users\64867\Documents\GitHub\RS-wrok\research\EFMSR-codeandpaper\EFMSR-main (1)\EFMSR-main-worktrees\20260729-030016-sfb-spatial-moe-last3-aid-x4"
```

Require `READY`, full baseline/current commits, all four file categories, no omitted uncommitted runtime files, dependency status, combined training config, and launch command. Do not connect to or upload to a server.
