# SMM CUDA Stability Fix Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Correct SMM CUDA gradients and make device, stream, shape, dtype, and launch failures report at their source.

**Architecture:** Keep the four public CUDA extension functions and their forward mathematics unchanged. Add shared validation at each C++ entry point, launch on PyTorch's current CUDA stream, atomically accumulate shared gradients, and make independent Python reference tests fail automatically on any numerical mismatch.

**Tech Stack:** Python 3.10, PyTorch 2.1.1, CUDA 11.8, C++17, RTX 4090 `sm_89`.

## Global Constraints

- Do not modify EFMSR or All-MEPA architecture and YAML files.
- Preserve float32 inputs and gradients and int32 sparse indices.
- Preserve Python extension names `SMM_QmK_forward_cuda`, `SMM_QmK_backward_cuda`, `SMM_AmV_forward_cuda`, and `SMM_AmV_backward_cuda`.
- Formal baseline and All-MEPA experiments restart from iteration 0 after the gradient fix.

---

### Task 1: Make CUDA execution correct and fail-fast

**Files:**
- Modify: `ops_smm/src/smm_cuda.cu`

**Interfaces:**
- Consumes: contiguous CUDA float32 tensors and contiguous CUDA int32 index tensors.
- Produces: unchanged forward shapes and mathematically correct float32 gradients.

- [ ] Add CUDA guard and exception headers plus reusable tensor validation helpers.
- [ ] Validate device, dtype, rank, shape compatibility, and same-device placement in all four public functions.
- [ ] Create `c10::cuda::CUDAGuard` before allocations and select `at::cuda::getCurrentCUDAStream`.
- [ ] Launch all six kernels on that stream and call `C10_CUDA_KERNEL_LAUNCH_CHECK()` after each launch.
- [ ] Replace QmK and AmV shared `grad_B +=` writes with `atomicAdd`, retaining AmV's `batch * M * C_dim` stride.
- [ ] Run static searches confirming six checked stream launches and no non-atomic shared gradient writes.

### Task 2: Turn QmK output into a real regression test

**Files:**
- Modify: `ops_smm/test_smm_QmK.py`

**Interfaces:**
- Consumes: installed `smm_cuda` and one CUDA GPU.
- Produces: exit code 0 only when forward, `grad_A`, and collision-sensitive `grad_B` match PyTorch.

- [ ] Define a minimal autograd wrapper around the public QmK functions.
- [ ] Build an independent `torch.bmm(...).gather(...)` reference with repeated indices.
- [ ] Backpropagate the same non-uniform gradient through CUDA and reference paths.
- [ ] Assert forward and both gradients with `torch.testing.assert_close` and print `SMM_QmK forward/backward: PASS`.

### Task 3: Turn AmV output into a real regression test

**Files:**
- Modify: `ops_smm/test_smm_AmV.py`

**Interfaces:**
- Consumes: installed `smm_cuda` and one CUDA GPU.
- Produces: exit code 0 only when forward, `grad_A`, and collision-sensitive `grad_B` match PyTorch.

- [ ] Define a minimal autograd wrapper around the public AmV functions.
- [ ] Build an independent advanced-indexing reference with repeated indices.
- [ ] Backpropagate the same non-uniform gradient through CUDA and reference paths.
- [ ] Assert forward and both gradients with `torch.testing.assert_close` and print `SMM_AmV forward/backward: PASS`.

### Task 4: Verify and hand off the rebuild

**Files:**
- Verify: `ops_smm/src/smm_cuda.cu`
- Verify: `ops_smm/test_smm_QmK.py`
- Verify: `ops_smm/test_smm_AmV.py`

**Interfaces:**
- Consumes: the completed source and tests.
- Produces: static local evidence plus exact server rebuild commands.

- [ ] Run Python syntax compilation for both test files.
- [ ] Run `git diff --check` and inspect the complete scoped diff.
- [ ] On the CUDA 11.8 server, rebuild `./ops_smm` with `TORCH_CUDA_ARCH_LIST=8.9`.
- [ ] Run both tests with `CUDA_LAUNCH_BLOCKING=1` and require their PASS lines.
- [ ] Discard old formal checkpoints and restart both experimental arms from iteration 0.
