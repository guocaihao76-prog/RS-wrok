# SR Effective Receptive Field Analysis Implementation Plan

**Goal:** Build a reproducible, model-agnostic PyTorch tool that measures and plots effective receptive fields for x4 super-resolution models.

**Architecture:** A single CLI has `measure`, `plot`, and `run` modes. Measurement builds each model from a BasicSR YAML config or a user-supplied Python factory, strictly loads its checkpoint, computes input gradients from a phase-neutral center SR block, normalizes each sample before aggregation, and saves raw evidence. Plotting consumes only raw evidence and exports shared-scale PDF/SVG/PNG plus JSON/CSV metrics.

**Tech Stack:** Python 3.8+, PyTorch, NumPy, Pillow, PyYAML, Matplotlib, pytest.

## Global Constraints

- Fixed default seed: 10.
- Default target: the complete center `scale x scale` SR block, averaged across RGB and spatial positions.
- Default gradient score: sum of absolute input gradients across channels.
- Normalize every valid sample to unit L1 energy before averaging.
- Never silently skip checkpoint mismatches, NaN gradients, zero-energy gradients, missing images, or model failures.
- Save the exact file list, hashes, config/checkpoint paths, software versions, command, target definition, and normalization in JSON.
- Do not add a runtime dependency beyond packages already declared by the repository.

---

### Task 1: ERF math and evidence schema

**Files:**
- Create: `scripts/sr_erf.py`
- Create: `tests/test_sr_erf.py`

**Interfaces:**
- Produces: `select_sr_target(output, scale, mode)`, `gradient_energy(input_grad, mode)`, `normalize_energy(map)`, `compute_erf_metrics(map, levels)`.

- [x] Write tests for x4 center-block coordinates, absolute/positive gradient aggregation, zero-energy rejection, cumulative radial metrics and center-square metrics.
- [x] Run the focused tests and verify missing symbols fail.
- [x] Implement pure NumPy/PyTorch functions with validated shapes and deterministic tie handling.
- [x] Run the focused tests and require pass.

### Task 2: Model/data adapters and measurement

**Files:**
- Modify: `scripts/sr_erf.py`
- Modify: `tests/test_sr_erf.py`
- Create: `options/analysis/sr_erf_models.example.yml`

**Interfaces:**
- Consumes: model entries `{label, config, checkpoint, param_key, strict}` or `{label, factory, factory_kwargs, checkpoint, ...}`.
- Produces: one `.npz` matrix and one `.json` provenance record per model.

- [x] Test BasicSR config construction, nested checkpoint key selection, `module.` prefix removal, strict mismatch failure, common image list construction and per-image normalization.
- [x] Implement import stubs needed by this repository, optional `smm_cuda` path loading, YAML/factory construction, deterministic resize/crop, backward accumulation and atomic evidence writes.
- [x] Require that all compared models have identical scale, input size, target mode, image list and sample count.
- [x] Run focused tests and a toy-model CPU smoke measurement.

### Task 3: Metrics and paper exports

**Files:**
- Modify: `scripts/sr_erf.py`
- Modify: `tests/test_sr_erf.py`

**Interfaces:**
- Consumes: one or more measurement `.npz/.json` pairs.
- Produces: `summary.json`, `summary.csv`, `erf_comparison.pdf`, `.svg`, `.png`.

- [x] Test shared color normalization, deterministic model order, JSON/CSV fields and all three figure formats.
- [x] Implement robust shared display scaling, common colormap, ERF90 contour, optional log compression and vector/raster exports.
- [x] Include metric definitions and narrow interpretation in metadata.
- [x] Run focused tests and plot a two-toy-model comparison.

### Task 4: Documentation and release handoff

**Files:**
- Create: `docs/paper-preparation/sr-erf-usage.md`
- Modify: `README.md`

**Interfaces:**
- Documents exact commands for EFMSR-family and external comparison models.

- [x] Document preparation, manifest fields, measure/plot/run commands, recommended dataset size, failure handling, result interpretation and caption.
- [x] Run `py_compile`, focused pytest, CLI `--help`, and CPU toy smoke.
- [ ] Commit implementation, update the managed README with the implementation commit, validate it, commit README, and generate the read-only server handoff.
