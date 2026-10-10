# Comparative SR LAM Analysis Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (- [ ]) syntax for tracking.

**Goal:** Build and run a reproducible CVPR 2021 Local Attribution Map comparison for SwinIR, RGT, FAT, and the current SFB-only model on three fixed AID x4 regions.

**Architecture:** Put the paper formula in a pure numerical core. Put manifest parsing, model loading, evidence, plotting, and audit in a separate CLI. Reuse the strict model factories already verified by the ERF workflow. Each model runs in its own process and plotting reads only completed evidence.

**Tech Stack:** Python 3.10, PyTorch 2.5.1+cu121, NumPy 1.25.2, Pillow 10.4.0, OpenCV, SciPy, Matplotlib, PyYAML, pytest.

## Global Constraints

- Follow Gu and Dong, CVPR 2021 and X-Lowlevel-Vision/LAM_Demo for the scientific definition.
- Formal settings: x4, fold 50, sigma 1.2, Gaussian kernel 5x5, local HR high-frequency target, FP32, seed 10.
- Fixed ROIs: airport_102 (360,180,32,32), parking_104 (108,328,32,32), playground_104 (216,200,32,32).
- All models use the same HR-derived Pillow Bicubic LR and the same ROI.
- Checkpoints load strictly; missing or unexpected keys are fatal.
- Compute DI from abs(sum_channels(raw_attribution)) before display normalization or KDE.
- Use the existing resshift environment. Do not reinstall the environment.
- Do not modify model architectures, checkpoints, training options, or existing ERF results.
- Do not stage unrelated dirty files. One focused verification pass per task is sufficient.

## File Structure

- Create scripts/sr_lam_core.py for LAM mathematics.
- Create scripts/sr_lam.py for preparation, strict model construction, evidence, plotting, audit, and CLI.
- Create options/analysis/sr_lam_models.yml for the formal experiment.
- Create tests/test_sr_lam.py for focused tests.
- Create docs/paper-preparation/sr-lam-figure-spec.md for figure specification.
- Create docs/paper-preparation/sr-lam-results-2026-08-14.md for verified evidence.
- Generate raw results outside Git at C:/Users/64867/Desktop/results/sr_lam_aid_x4.

---

### Task 1: Implement the paper-faithful LAM numerical core

**Files:**
- Create: scripts/sr_lam_core.py
- Create: tests/test_sr_lam.py

**Interfaces:**
- isotropic_gaussian_kernel(size, sigma) returns a normalized NumPy kernel.
- gaussian_blur_path(image_hwc, fold, sigma, kernel_size) returns path and tangent arrays shaped fold x C x H x W.
- local_gradient_objective(sr, roi_xywh) returns the scalar high-frequency target.
- path_gradient(model, path_chw, derivative_chw, roi_xywh, device) returns raw attribution and final SR.
- attribution_abs, gini_coefficient, diffusion_index, and kde_density provide postprocessing.

- [ ] **Step 1: Write failing mathematical tests**

Add tests equivalent to:

    kernel = lam.isotropic_gaussian_kernel(5, 1.2)
    assert kernel.shape == (5, 5)
    assert np.isclose(kernel.sum(), 1.0)
    path, tangent = lam.gaussian_blur_path(test_image, 50, 1.2, 5)
    assert path.shape == tangent.shape == (50, 3, H, W)
    assert np.isfinite(path).all() and np.isfinite(tangent).all()

For the local target, construct a 1x3x12x12 tensor, manually compute squared horizontal and vertical differences, combine them with square root, crop ROI (4,3,4,4), sum, and require exact equality.

For DI, compare the sorted implementation against:

    direct = abs(v[:, None] - v[None, :]).sum() / (2 * n**2 * v.mean())
    assert np.isclose(lam.diffusion_index(v), (1 - direct) * 100)
    assert np.isclose(lam.diffusion_index(np.ones(16)), 100)

Require ValueError for zero, negative, NaN, or Inf attribution input.

- [ ] **Step 2: Run the tests and confirm import failure**

Run: C:/ProgramData/anaconda3/envs/resshift/python.exe -m pytest tests/test_sr_lam.py -q

Expected: collection fails because sr_lam_core.py does not exist.

- [ ] **Step 3: Implement the numerical core**

Use sigmas = linspace(1.2, 0, fold+1). For each step use cv2.filter2D with the next Gaussian kernel for the path point and fold times the difference of adjacent kernels for the path tangent, matching the official Demo.

Process one path point at a time. Create a leaf FP32 input tensor, run the model, compute the local target, call torch.autograd.grad, multiply the input gradient by the matching path tangent, sum in float64, and divide by fold. Validate B=1, output geometry, ROI bounds, and finite outputs, objectives, gradients, and attribution.

Implement the O(n log n) sorted Gini formula and verify against the direct test. KDE uses scipy.stats.gaussian_kde. Only the stored KDE display density is normalized to unit maximum.

- [ ] **Step 4: Run Task 1 tests once**

Expected: Task 1 tests pass.

- [ ] **Step 5: Commit Task 1**

Stage only scripts/sr_lam_core.py and tests/test_sr_lam.py. Commit message: feat: add paper-faithful SR LAM core

---

### Task 2: Add manifest-driven preparation and strict measurement

**Files:**
- Create: scripts/sr_lam.py
- Create: options/analysis/sr_lam_models.yml
- Modify: tests/test_sr_lam.py

**Interfaces:**
- Reuse sr_erf.build_model, sha256_file, environment capture, and Git provenance helpers where signatures fit.
- Add prepare_hr_lr(path, scale), validate_roi(roi, hr_shape, scale), and measure_entry.

- [ ] **Step 1: Write failing preparation and manifest tests**

Create a 17x19 RGB fixture. Require top-left cropping to 16x16 and exactly one Pillow Bicubic resize to 4x4. Test ROI positivity, divisibility by four, and bounds.

Parse the formal YAML and assert exact model order SwinIR, RGT, FAT, Ours; exact three HR paths and ROIs; fold 50; sigma 1.2; kernel 5; scale 4; seed 10; unique slugs; and strict flags.

- [ ] **Step 2: Confirm the new tests fail**

Run the preparation, ROI, and manifest subset once.

- [ ] **Step 3: Create the formal YAML**

Runtime output is C:/Users/64867/Desktop/results/sr_lam_aid_x4 on CUDA. Add the three approved cases. Copy the four model entries exactly from sr_erf_models.yml, including factories, source roots, checkpoints, parameter keys, strict flags, and the Ours SMM extension.

- [ ] **Step 4: Implement measurement and atomic evidence**

For every model and case, save NPZ keys attribution_chw, attribution_abs, kde_density, lr_rgb, sr_rgb, path_first, and path_last.

JSON must record schema version, model construction, checkpoint SHA-256, strict load result, resolved protocol, ROI, HR path/hash, LR array hash and shape, Pillow Bicubic setting, Gini, DI, NPZ hash, environment, script and manifest hashes, Git state, and exact command.

Write temporary NPZ/JSON files and replace atomically. Refuse to overwrite completed evidence unless --overwrite is explicit. Any failed case makes the model command exit nonzero.

- [ ] **Step 5: Run Task 2 tests once**

Expected: all preparation, ROI, manifest, and evidence-schema tests pass.

- [ ] **Step 6: Commit Task 2**

Stage only scripts/sr_lam.py, options/analysis/sr_lam_models.yml, and tests/test_sr_lam.py. Commit message: feat: add manifest-driven SR LAM measurement

---

### Task 3: Smoke-test the four real models

**Files:**
- Modify implementation/tests only if a demonstrated defect needs a regression fix.
- Never change the formal YAML to make smoke testing pass.

- [ ] **Step 1: Check current imports without installing**

Run the resshift interpreter and import torch, cv2, scipy, matplotlib, and yaml. Confirm PyTorch 2.5.1+cu121 and CUDA available.

- [ ] **Step 2: Run one five-point airport smoke per model**

For each of SwinIR, RGT, FAT, and Ours, launch a separate process with --case-label airport_102, --fold 5, the smoke output directory, CUDA, and --overwrite.

Expected per model: zero strict-load incompatibilities, SR shape 1x3x512x512, attribution shape 3x128x128, finite DI in [0,100], and an NPZ/JSON pair. Smoke evidence is never included in the paper.

- [ ] **Step 3: Fix only reproduced compatibility defects**

Before a fix, add one regression test. Do not weaken strict loading, alter the ROI, remove MeanShift, detach paths, or substitute ordinary gradients. FAT's existing differentiable normalization and padding wrapper remains its only special treatment.

- [ ] **Step 4: Run tests/test_sr_lam.py and tests/test_sr_erf.py once**

Expected: all pass.

- [ ] **Step 5: Commit only if Task 3 changed files**

Commit message: fix: harden comparative SR LAM compatibility

---

### Task 4: Implement paper-ready plotting and evidence audit

**Files:**
- Modify: scripts/sr_lam.py
- Modify: tests/test_sr_lam.py
- Create: docs/paper-preparation/sr-lam-figure-spec.md

**Interfaces:**
- plot_results produces lam_comparison.pdf, SVG, PNG, di_summary.csv, di_summary.json, and lam_run_manifest.json.
- audit_results independently validates all raw evidence and returns VALID or a nonzero exit.

- [ ] **Step 1: Write failing plot/audit tests**

Build tiny synthetic NPZ/JSON fixtures. Require rejection of mismatched HR hashes, LR hashes, ROI, protocol, missing models, non-finite arrays, and NPZ hashes. Require valid fixtures to export all formats without invoking a model.

- [ ] **Step 2: Confirm the plot/audit tests fail**

Run the plot, mismatch, summary, and audit subset once.

- [ ] **Step 3: Implement the renderer**

Use three image groups. Each group contains HR locator, LR, and KDE panels in order SwinIR, RGT, FAT, Ours (SFB-only). Put DI to two decimals beneath each model panel. Use one shared KDE color scale across all twelve matrices; never renormalize each panel during plotting. Use Matplotlib Agg, Times New Roman fallback, at least 8 pt, and 300 dpi PNG.

- [ ] **Step 4: Implement audit_results**

Verify twelve expected records; model order; exact formal settings; strict loads; per-case identical HR/LR hashes and ROI across models; finite arrays; NPZ hashes; DI recomputed from attribution_abs; and all summary artifacts. Print machine-readable status VALID on success.

- [ ] **Step 5: Write the figure specification**

Record the scientific claim, panel map, source paths, red-box and color meanings, seed, exports, approved caption, and QA. State that panels are attribution densities, not attention maps, and DI is not direct reconstruction quality.

- [ ] **Step 6: Run Task 4 tests once and commit**

Commit only the CLI, tests, and figure spec. Commit message: feat: render paper-ready comparative LAM figures

---

### Task 5: Run the formal 4x3 experiment and document evidence

**Files:**
- Create: docs/paper-preparation/sr-lam-results-2026-08-14.md
- Generate outside Git: C:/Users/64867/Desktop/results/sr_lam_aid_x4

- [ ] **Step 1: Run formal measurements**

Launch one separate process for each model with only the formal manifest, model label, output directory, and CUDA. Do not pass fold, case-label, or overwrite overrides.

- [ ] **Step 2: Generate the comparison once**

Run sr_lam.py plot with the formal manifest and output directory.

- [ ] **Step 3: Run one formal audit**

Run sr_lam.py audit. Expected: JSON status VALID and exit zero.

- [ ] **Step 4: Inspect the final PNG once**

Check red-box placement, row/column order, shared scale, DI readability, clipping, and LR/KDE alignment. Visual plausibility does not replace audit.

- [ ] **Step 5: Write the evidence document**

Record exact commands, environment, model parameter counts, checkpoint and HR hashes, all twelve DI values, output paths, FAT padding disclosure, audit status, and narrow interpretation. Mark Ours as SFB-only and require rerun when the final checkpoint changes.

- [ ] **Step 6: Run final focused verification once and commit documentation**

Run tests/test_sr_lam.py plus tests/test_sr_erf.py and git diff --check once. Stage only the results evidence document. Do not stage Desktop raw results or unrelated dirty files. Commit message: docs: record comparative AID LAM evidence

## Plan Self-Review

- All approved requirements map to a task: original formula, fixed ROIs, strict models, raw evidence, DI, KDE, independent processes, figure, audit, and final-checkpoint warning.
- Formal and five-point smoke evidence are separated.
- Function names and array shapes are consistent across tasks.
- No dependency reinstall, model mutation, unsupported causal claim, or repeated verification loop is authorized.

