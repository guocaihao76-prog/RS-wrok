# Model Complexity Profiler Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a reproducible server-side profiler that reports native THOP MACs, explicitly counted PFA/SMM attention work, estimated EG-SFB FFT work, parameters, latency, and complete provenance for the final EBSFFormer model.

**Architecture:** Load the generator directly from a BasicSR YAML file and use runtime forward hooks to derive custom-operation dimensions instead of hard-coded layer totals. Keep literal MACs excluding FFT separate from MAC-equivalent and estimated FLOPs, and serialize the complete calculation breakdown to an atomic JSON artifact.

**Tech Stack:** Python 3.8+, PyTorch, PyYAML, fvcore, ultralytics-thop, BasicSR.

## Global Constraints

- Do not modify the model architecture, training configuration, or checkpoint.
- The formal input is `1 x 3 x 64 x 64` LR and the expected x4 output is `1 x 3 x 256 x 256`.
- Use the convention `1 MAC = 2 FLOPs` only for multiply-accumulate operations.
- Count PFA/SMM `QK^T` and `attention x V` from runtime tensor shapes.
- Report FFT/IFFT using the disclosed estimate `2.5 N log2(N)` FLOPs per real transform.
- Do not silently include uncounted element-wise operations.
- Preserve the command, Git state, configuration hash, script hash, dependency versions, custom-event counts, and raw THOP diagnostics.

---

### Task 1: Pure counting rules

**Files:**
- Create: `scripts/model_complexity.py`
- Create: `tests/test_model_complexity.py`

**Interfaces:**
- Consumes: runtime `WindowAttention` input shapes and `FourierUnit` input shapes.
- Produces: `attention_macs_from_shapes(...)`, `real_fft_pair_flops(...)`, and `combine_operation_counts(...)`.

- [x] Add tests with analytically known dense-attention, sparse-attention, FFT, and total values.
- [x] Run the focused tests and confirm failure because the profiler module is absent.
- [x] Implement the pure counting functions with input validation.
- [x] Run the focused tests and confirm they pass.

### Task 2: BasicSR model loading and profiling

**Files:**
- Modify: `scripts/model_complexity.py`
- Modify: `tests/test_model_complexity.py`

**Interfaces:**
- Consumes: BasicSR YAML, optional checkpoint, device, and input shape.
- Produces: a JSON-safe result containing parameters, native THOP MACs, custom attention MACs, FFT estimates, output shape, and optional latency.

- [x] Add tests for YAML network extraction, checkpoint state-dict extraction, and JSON schema invariants.
- [x] Implement strict YAML construction, optional strict checkpoint loading, forward hooks, fvcore/THOP integration, and CUDA-synchronized latency.
- [x] Capture unsupported THOP module types and retain raw diagnostics.
- [x] Run focused tests and syntax compilation.

### Task 3: Provenance and server handoff

**Files:**
- Modify: `scripts/model_complexity.py`
- Modify: `tests/test_model_complexity.py`

**Interfaces:**
- Consumes: profiler output path and the current Git repository.
- Produces: an atomically written JSON artifact with command, hashes, Git status, environment versions, counting policy, and reproducible totals.

- [x] Add tests for deterministic hashing and atomic JSON output.
- [x] Implement CLI validation and provenance collection.
- [x] Run `--help`, focused tests, `py_compile`, and a configuration-only smoke check.
- [x] Record the exact server command and required dependencies in the handoff response.
