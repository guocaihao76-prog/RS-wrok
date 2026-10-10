# Remove Unused Content-Progress Router Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: execute this plan task-by-task and verify each checkpoint before continuing.

**Goal:** Make the 14,800,503-parameter heterogeneous-expert model the single canonical EBSFFormer implementation by retaining only its GAP-based global-content router and removing the rejected content-progress path.

**Architecture:** `HeterogeneousExpertMixer` will always construct one `GlobalContentRouter` with the existing `AdaptiveAvgPool2d -> Conv2d(180,22) -> ReLU -> Conv2d(22,3) -> Softmax` state-dict layout. Because routing no longer consumes a group-relative feature change, the H-MEPA call chain will no longer prepare or pass per-block group anchors. Group-end residual guidance to `MEPAGuidedSpatialFrequencyBlock` remains unchanged.

**Tech Stack:** Python, PyTorch, BasicSR, pytest, YAML, Git worktrees.

## Global Constraints

- Preserve the final model's trainable parameter count at exactly `14_800_503` for the formal AID x4 configuration.
- Preserve existing GAP-router checkpoint keys under `.router.gate.*`.
- Do not change the three heterogeneous experts, expert telemetry, GEBD aggregation, EBGC, SFB branches, PFA, ConvFFN, or reconstruction head.
- Remove the rejected content-progress router and its train/test configuration from the formal runtime surface.
- Keep the original source directory untouched; all edits occur in the isolated worktree.

---

### Task 1: Lock the canonical router contract in tests

**Files:**
- Modify: `tests/test_h_mepa.py`

**Interfaces:**
- Consumes: `GlobalContentRouter.forward(x: Tensor) -> Tensor[B,3]`.
- Produces: regression coverage for normalized routing, checkpoint key compatibility, absence of progress parameters, absence of group-anchor propagation, canonical configuration, and exact parameter count.

- [ ] Replace imports and fixtures for the two-router implementation with the single `GlobalContentRouter` interface.
- [ ] Assert that the formal model contains 30 global-content routers and no parameter name containing `progress`, `content_projection`, or `logit_head`.
- [ ] Assert that the router state-dict suffixes remain `gate.1.weight`, `gate.1.bias`, `gate.3.weight`, and `gate.3.bias`.
- [ ] Assert that the formal model has exactly `14_800_503` trainable parameters.
- [ ] Assert that H-MEPA blocks do not receive or prepare a group anchor.
- [ ] Run the focused tests and require failures before runtime implementation.

### Task 2: Remove the rejected routing path

**Files:**
- Modify: `basicsr/archs/h_mepa.py`
- Modify: `basicsr/archs/efmsr_arch.py`

**Interfaces:**
- Consumes: normalized H-MEPA spatial features `x: Tensor[B,C,H,W]`.
- Produces: dense three-expert probabilities and `[pi,rho]` telemetry without a cumulative-change router input.

- [ ] Rename `LegacyGAPRouter` to `GlobalContentRouter` without changing its internal `gate` module names.
- [ ] Delete `ContentProgressRouter` and the `router_type` selector.
- [ ] Change `HeterogeneousExpertMixer.forward` to consume only `x` plus `return_guidance`.
- [ ] Remove `requires_group_anchor`, group-residual preparation, and group-anchor forwarding from the H-MEPA path.
- [ ] Remove `h_mepa_router_type` from constructors and model assembly.
- [ ] Run the focused tests and require all of them to pass.

### Task 3: Make the 14.8005 M configuration canonical

**Files:**
- Modify: `options/train/train_HMEPAEGSFBSR_AID_x4.yml`
- Modify: `options/test/test_HMEPAEGSFBSR_AID_x4.yml`
- Delete: `options/train/train_HMEPAEGSFBSR_LegacyRouter_AID_x4.yml`
- Delete: `options/test/test_HMEPAEGSFBSR_LegacyRouter_AID_x4.yml`

**Interfaces:**
- Consumes: registered architecture `HMEPAEGSFBSR` with no router selector.
- Produces: one formal train entry and one formal test entry, with checkpoint `experiments/pretrained_models/HMEPAEGSFBSR_AID_x4.pth`.

- [ ] Remove `h_mepa_router_type` from the formal train and test YAML files.
- [ ] Delete duplicate LegacyRouter YAML files.
- [ ] Update configuration tests to compare the canonical pair with the MG-SFB protocol while accounting only for heterogeneous-expert keys.
- [ ] Verify YAML loading and model construction.

### Task 4: Verify behavior, parameters, and compatibility

**Files:**
- Test: `tests/test_h_mepa.py`
- Test: `tests/test_efmsrv2_mepa_guided_sfb.py`
- Test: `tests/test_efmsrv2_sfb.py`

**Interfaces:**
- Consumes: the canonical model and existing GAP-router state-dict contract.
- Produces: reproducible structural evidence for the cleaned implementation.

- [ ] Run the focused pytest suite.
- [ ] Instantiate the formal YAML model and print its trainable parameter count.
- [ ] Run an x4 forward-shape smoke test.
- [ ] Confirm that all trainable parameters receive gradients in the focused mixer test.
- [ ] Search runtime code and formal configs to confirm that `ContentProgressRouter`, `content_progress`, `h_mepa_router_type`, and `group_anchor` no longer occur in the H-MEPA path.

### Task 5: Commit and document the isolated version

**Files:**
- Modify: `README.md`

**Interfaces:**
- Consumes: verified implementation commit and `.codex-isolation.json` baseline.
- Produces: validated version documentation and a read-only server handoff report.

- [ ] Commit runtime, configuration, and test changes.
- [ ] Replace the managed README block with the exact branch, baseline, implementation commit, architecture, files, commands, results, limitations, and rollback provenance.
- [ ] Validate the README, commit it separately, and validate again.
- [ ] Generate the server handoff report and record all required uploads and server deletions.

### Task 6: Remove the superseded dirty worktree

**Files:**
- Delete after verification: `C:/Users/64867/Documents/GitHub/RS-wrok/research/EFMSR-codeandpaper/EFMSR-main (1)/EFMSR-main-worktrees/20260804-191306-simplified-h-mepa-base-staging-worktrees/20260804-111337-simplified-h-mepa-eg-sfb`

**Interfaces:**
- Consumes: explicit user authorization and a completed isolated replacement.
- Produces: removal of the superseded worktree registration and directory while leaving the new isolated branch intact.

- [ ] Resolve the exact old path and verify it is the registered worktree previously inspected.
- [ ] Record its dirty status before deletion.
- [ ] Remove that exact worktree with Git's worktree command after the replacement validates.
- [ ] Run `git worktree list` and verify that the old path is absent and the new isolated path remains present.
