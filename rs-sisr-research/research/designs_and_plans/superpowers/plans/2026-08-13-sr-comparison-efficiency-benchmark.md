# SR Comparison Efficiency Benchmark Implementation Plan

> **For agentic workers:** Execute the tasks inline in this session. Preserve one raw JSON artifact per model and do not place an untraceable number in the paper table.

**Goal:** Measure Params, MACs, FLOPs, latency, peak allocated memory, and throughput for EDSR, RDN, SwinIR, RGT, FAT, MambaIR, MambaIRv2, and MaIR under the same ×4 super-resolution protocol used for EBSFFormer.

**Architecture:** Inventory the local implementations and lock one paper-relevant ×4 variant per method before profiling. Use isolated model construction in a fresh Python process to avoid BasicSR module-name collisions, then aggregate the generated JSON records into a Chinese audit report and paper-ready table.

**Tech Stack:** Python 3.10, PyTorch 2.5.1+cu121, fvcore, ultralytics-thop, CUDA, PowerShell.

## Global Constraints

- Research root: `C:\Users\64867\Documents\GitHub\RS-wrok\research`.
- Protocol: batch size 1, FP32, LR input `1×3×64×64`, ×4 SR output `1×3×256×256`, seed 10.
- Runtime: 20 warmups and 100 synchronized measurements, one formal run per model.
- Params must come from fvcore; MACs must come from ultralytics-thop; FLOPs use the declared `1 MAC = 2 FLOPs` convention.
- Retain native profiler diagnostics and flag unsupported custom operators instead of silently reporting undercounts.
- Checkpoints are optional for structural costs; every result must state whether trained weights were loaded.
- Do not clone or substitute an implementation until local inventory proves it is absent and the user authorizes the source choice.
- If a model has repeated construction errors, unresolved specialized dependencies, or an uncertain paper variant, skip it and preserve the reason instead of prolonging or fabricating the test.

---

### Task 1: Local implementation and variant inventory

**Files:**
- Create: `C:\Users\64867\Documents\rs_work\sr-comparison-model-inventory-20260813.md`

**Interfaces:**
- Consumes: repositories, YAML/JSON configurations, checkpoints, and registered architecture classes below the research root.
- Produces: one verified implementation path and constructor configuration per requested model, plus an explicit unavailable status when no truthful local implementation exists.

- [ ] Locate source, ×4 configuration, and checkpoint candidates for all eight names using filename and source-code searches.
- [ ] Record architecture width, depth, scale, upsampler, and named size variant from the configuration.
- [ ] Reject pycache-only or documentation-only matches as reproducible implementations.
- [ ] Compare the selected variants with the configurations used in the user's existing AID/DIOR/DOTA comparison experiments.

### Task 2: Unified per-process profiling adapter

**Files:**
- Create: `C:\Users\64867\Documents\rs_work\scripts\profile_sr_comparators.py`
- Create: `C:\Users\64867\Documents\rs_work\sr-comparison-models-20260813.json`

**Interfaces:**
- Consumes: a single JSON model specification containing repository path, adapter, constructor arguments, optional configuration, and optional checkpoint.
- Produces: a JSON record containing environment, provenance, input/output shapes, Params, native THOP MACs/FLOPs, timing samples, peak memory, throughput, and diagnostics.

- [ ] Reuse the established deterministic FP32 timing and memory protocol from `scripts/model_complexity.py`.
- [ ] Add explicit adapters only for locally verified model constructors; run every model in a fresh process to prevent conflicting `basicsr` imports.
- [ ] Assert input shape `1×3×64×64`, output shape `1×3×256×256`, finite output, and matching fvcore/THOP parameter totals before accepting a result.
- [ ] Save the exact constructor specification and SHA-256 of every consumed configuration in each raw result.

### Task 3: Dependency and forward smoke tests

**Files:**
- Create: `C:\Users\64867\Documents\rs_work\sr-comparison-smoke-20260813.json`

**Interfaces:**
- Consumes: verified model specifications from Task 2.
- Produces: pass/fail records identifying missing packages, unavailable CUDA kernels, constructor errors, and output-shape failures.

- [ ] Import and construct each model in the `resshift` environment.
- [ ] Run one no-gradient FP32 CUDA forward pass with the formal input shape.
- [ ] Resolve in-scope dependency issues without changing the mathematical architecture.
- [ ] Keep unavailable models marked as unavailable; do not invent proxy architectures under their names.

### Task 4: One formal run per available model

**Files:**
- Create: `C:\Users\64867\Documents\rs_work\sr-efficiency-EDSR-256.json`
- Create: `C:\Users\64867\Documents\rs_work\sr-efficiency-RDN-256.json`
- Create: `C:\Users\64867\Documents\rs_work\sr-efficiency-SwinIR-256.json`
- Create: `C:\Users\64867\Documents\rs_work\sr-efficiency-RGT-256.json`
- Create: `C:\Users\64867\Documents\rs_work\sr-efficiency-FAT-256.json`
- Create: `C:\Users\64867\Documents\rs_work\sr-efficiency-MambaIR-256.json`
- Create: `C:\Users\64867\Documents\rs_work\sr-efficiency-MambaIRv2-256.json`
- Create: `C:\Users\64867\Documents\rs_work\sr-efficiency-MaIR-256.json`

**Interfaces:**
- Consumes: smoke-tested model specifications.
- Produces: one raw formal measurement record per available model.

- [ ] Reset peak CUDA memory, execute 20 warmups, and synchronize CUDA.
- [ ] Measure 100 individually synchronized forwards and retain every interval.
- [ ] Compute mean, median, nearest-rank P95, range, and total-time throughput.
- [ ] Record any visibly contaminated single run as a limitation; do not silently replace it with an unrecorded rerun.

### Task 5: Audit report and paper-ready table

**Files:**
- Create: `C:\Users\64867\Documents\rs_work\SR-comparator-efficiency-report-20260813.md`
- Create: `C:\Users\64867\Documents\rs_work\SR-comparator-efficiency-table-20260813.csv`

**Interfaces:**
- Consumes: raw JSON records from Task 4 and the existing EBSFFormer/MG-SFB evidence.
- Produces: a Chinese report and machine-readable comparison table with provenance and limitations.

- [ ] Regenerate every displayed number directly from the raw JSON files.
- [ ] Separate native THOP values from any architecture-specific adjusted estimates.
- [ ] Mark missing implementations, missing checkpoints, and unsupported operators in the table notes.
- [ ] Verify that every reported method uses the same output resolution, batch size, precision, GPU, and timing protocol.
