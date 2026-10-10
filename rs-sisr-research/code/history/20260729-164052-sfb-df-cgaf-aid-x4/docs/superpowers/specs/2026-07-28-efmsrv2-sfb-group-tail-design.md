# EFMSRv2 SFB Group Tail Design

## Objective

Add an isolated spatial-frequency group tail to EFMSRv2 and evaluate it under the approved AID x4 protocol. The change is an architectural hypothesis: it may improve PSNR, SSIM, LPIPS, and remote-sensing detail restoration, but no gain may be claimed before reproducible training and evaluation.

## Fixed baseline

- Model: EFMSRv2 with `depths=(4,4,4,6,6,6)` and `all_mepa=True`, totaling 30 MEPA modules.
- Scale: x4.
- Dataset: AID paired HR/LR train and validation splits.
- Training: 420,000 iterations, L1-only, seed 10, Adam at `2e-4`, EMA `0.999`, batch size 6, GT patch 192.
- Scheduler milestones: 250k, 320k, 380k, and 400k with gamma 0.5.
- SMM CUDA: retain the repaired extension and do not reuse optimizer state or checkpoints produced by the old incorrect gradients.
- Comparison: train both the true EFMSRv2 baseline and the SFB variant from iter 0 under the same protocol.

## Selected architecture

Use a source-faithful SwinFIR-style SFB adapted to EFMSRv2 rather than copying its surrounding network. Create a focused `basicsr/archs/sfb.py` module with four components:

1. `SpatialResidualBranch`: two 3x3 convolutions with LeakyReLU and a local residual.
2. `FourierUnit`: orthonormal 2D real FFT, real/imaginary channel packing, 1x1 mixing, LeakyReLU, complex reconstruction, and inverse real FFT at the original spatial size.
3. `SpectralTransform`: 1x1 channel reduction to `C/2`, FourierUnit residual, and 1x1 restoration to `C`.
4. `SpatialFrequencyBlock`: concatenate spatial and spectral outputs and fuse them with a 1x1 convolution.

The FFT computation and its 1x1 frequency mixer run in float32 with autocast disabled when the incoming tensor is float16 or bfloat16. Cast the Fourier output back to the input dtype. This supports normal AMP training with float32 master weights; a model converted wholesale with `.half()` is outside the supported contract.

## Integration

Add `all_mepa_group_tail: str = "conv"` to `EFMSR`. Accept only `"conv"` and `"sfb"`.

- `all_mepa=False` requires `all_mepa_group_tail="conv"`; otherwise raise `ValueError`.
- `AllMEPAGroup` accepts `group_tail` and retains its existing `self.conv` name.
- `group_tail="conv"` constructs the existing 1conv/3conv path without changing parameter keys or behavior.
- `group_tail="sfb"` requires `resi_connection="1conv"` and constructs one `SpatialFrequencyBlock(dim)`.
- Replace only the six `AllMEPAGroup.conv` modules. Do not replace `conv_after_body`.
- Do not change MEPA pairing, W-MSA/SW-MSA shifts, PFA state, top-k schedules, layer scales, experts, losses, or reconstruction.

## Configuration

Create four AID x4 entry points:

- `options/train/train_EFMSRv2_AID_x4.yml`
- `options/train/train_EFMSRv2_SFB_AID_x4.yml`
- `options/test/test_EFMSRv2_AID_x4.yml`
- `options/test/test_EFMSRv2_SFB_AID_x4.yml`

The two training files must differ only in experiment name and `all_mepa_group_tail`. Both use the approved AID paths and 420k L1-only protocol. The test files use the same AID validation split and distinct pretrained checkpoint paths. Existing EFMSR and DF2K All-MEPA configurations remain unchanged.

PSNR and SSIM continue to use the repository's existing Y-channel, crop-border-4 implementation. LPIPS is a required post-training measurement, but its evaluator is not added in this architecture-only change because no fixed LPIPS dependency or implementation exists in the repository. The same frozen LPIPS implementation must later evaluate both checkpoints; this limitation must be reported rather than filled with an unverified number.

## Tests

- SFB preserves shape for even and irregular spatial dimensions.
- SFB produces finite input and parameter gradients on CPU float32.
- CUDA AMP produces finite output and gradients when CUDA is available; otherwise the test is skipped.
- EFMSRv2 SFB contains exactly six `SpatialFrequencyBlock`, 30 MEPA, and zero FDWA modules.
- Default EFMSRv2 retains six convolutional group tails and identical default state-dict keys.
- Invalid tail values and SFB on the original non-All-MEPA path fail clearly.
- Baseline and SFB AID configs contain the approved protocol and differ only in the isolated ablation fields.
- A small x4 forward smoke test returns `[1,3,64,64]`.

## Acceptance and rollback

Implementation acceptance requires syntax checks, focused pytest success, baseline regression success, finite CUDA AMP behavior when available, and a clean diff limited to SFB code, EFMSR integration, AID configs, tests, and design/plan documents.

Experimental promotion requires full from-scratch AID runs and identical evaluation. Treat any early proxy result as exploratory. If SFB fails quality or efficiency criteria, return to the untouched source at `main@c611652`; do not modify or delete that baseline when discarding the isolated branch.
