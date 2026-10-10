# SMM CUDA Stability Fix Design

## Goal

Make the EFMSR `smm_cuda` extension numerically correct and fail-fast on invalid CUDA use without changing the EFMSR or All-MEPA model architecture.

## Confirmed defect

`test_smm_QmK.py` shows correct forward output and `grad_A`, but an incorrect `grad_B`. The CUDA result loses updates when multiple threads write the same gradient element because both QmK and AmV use non-atomic `+=` accumulation. QmK reproduces the defect directly; AmV contains the same race even though its current small fixture happens to pass.

## CUDA extension changes

Modify `ops_smm/src/smm_cuda.cu` as follows:

- Restore `atomicAdd` for QmK and AmV `grad_B` accumulation, using the correct `Batch x M x C_dim` stride for AmV.
- Validate CUDA placement, same-device placement, contiguity, dtype, rank, and compatible tensor shapes before launching kernels.
- Establish a `c10::cuda::CUDAGuard` from the input tensor device.
- Launch every kernel on PyTorch's current CUDA stream instead of the implicit default stream.
- Run `C10_CUDA_KERNEL_LAUNCH_CHECK()` after each kernel launch so asynchronous launch failures are reported at their source.
- Preserve float32 computation, int32 sparse indices, tensor shapes, public Python function names, and forward mathematical definitions.

Runtime index min/max reductions will not be added to every production call because they would synchronize the GPU and materially slow training. Shape and dtype checks remain permanent; dedicated tests exercise repeated and colliding indices.

## Test changes

Modify `ops_smm/test_smm_QmK.py` and `ops_smm/test_smm_AmV.py` so they:

- compare CUDA forward output against an independent PyTorch reference;
- compare both input gradients against reference autograd results;
- include repeated sparse indices that force colliding `grad_B` updates;
- use `torch.testing.assert_close` so an incorrect result returns a non-zero exit code;
- print one explicit PASS line only after all assertions succeed.

## Compatibility and experiment policy

The extension remains targeted at Python 3.10, PyTorch 2.1.1, CUDA Runtime and Toolkit 11.8, GCC/G++ 11, and RTX 4090 `sm_89`.

Restoring atomic gradient accumulation changes the effective backward computation relative to the defective binary. Checkpoints trained with the old non-atomic kernel may be used only for diagnosis. Formal baseline and All-MEPA ablation runs must both restart from iteration 0 with the same rebuilt extension.

## Acceptance criteria

- The source contains no non-atomic writes to shared `grad_B` elements.
- All six CUDA launches use PyTorch's current stream and immediate launch checks.
- Invalid device, dtype, rank, or shape inputs fail with descriptive `TORCH_CHECK` errors.
- QmK and AmV forward, `grad_A`, and `grad_B` match independent references.
- Existing EFMSR architecture and YAML training configurations remain unchanged.
