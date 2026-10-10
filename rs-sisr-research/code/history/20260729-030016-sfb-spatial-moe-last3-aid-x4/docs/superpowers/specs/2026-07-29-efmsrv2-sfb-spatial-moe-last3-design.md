# EFMSRv2 SFB + Spatial-MoE Last-3 Design

## Objective

Extend the completed EFMSRv2 SFB model with a lightweight spatially adaptive mixture-of-experts router in the last three residual groups. The combined model keeps all six SFB group tails and changes only the routing granularity of the final 18 MEPA modules. Expected PSNR, SSIM, LPIPS, and small-target effects remain hypotheses until reproducible AID x4 training and evaluation are complete.

## Fixed experimental baseline

- Starting implementation: commit `9c1fa616bf2b33d50f3426e17f3e90865f2aa7f5`, containing 30 MEPA modules and six SFB group tails.
- Architecture: `depths=(4,4,4,6,6,6)`, `all_mepa=True`, `all_mepa_group_tail="sfb"`.
- Scale and data: AID paired x4 train/validation protocol.
- Training: 420,000 iterations, seed 10, batch size 6, GT patch 192, Adam at `2e-4`, EMA `0.999`, and L1-only loss.
- Scheduler: milestones 250k, 320k, 380k, and 400k with gamma 0.5.
- Evaluation: PSNR and SSIM on Y with crop border 4. LPIPS must use one frozen RGB implementation for both SFB and combined checkpoints.
- Keep the repaired SMM CUDA extension. Do not resume from states produced by the old incorrect SMM gradients.
- The phase-two comparison is SFB versus SFB + Spatial-MoE. Both models train from iter 0 under the same protocol; only the routing mode and experiment identity differ.

## Selected router

Create `basicsr/archs/spatial_moe.py` with a self-contained `SpatialMoERouter`:

1. Project `x [B,C,H,W]` to `C/8` channels with a 1x1 convolution and GELU. For `C=180`, the hidden width is 22, matching the current MoE reduction rule.
2. Build four depthwise spatial branches from the projected feature:
   - native scale with a 3x3 depthwise convolution;
   - 1/2 scale with adaptive max pooling and a 7x7 depthwise convolution;
   - 1/4 scale with adaptive max pooling and a 5x5 depthwise convolution;
   - 1/8 scale with adaptive max pooling and a 3x3 depthwise convolution.
3. Clamp every pooled height and width to at least one so small or irregular inputs remain valid.
4. Resize pooled branches to `(H,W)` with bilinear interpolation and `align_corners=False` to avoid nearest-neighbor block boundaries.
5. Concatenate the four `C/8` features and use one 1x1 convolution to produce exactly three spatial logits `[B,3,H,W]`.

The router returns logits, not normalized attention and not full-channel features. It introduces no external dependency.

## Global and spatial routing

Preserve the existing global gate parameter names and computation. Remove only the parameter-free `Softmax` object from the end of `MultiScaleMoEBlock.gate`, then normalize in `forward`:

```text
global_logits  = gate(x)                         # [B,3,1,1]
spatial_logits = spatial_router(x)               # [B,3,H,W]
weights        = softmax(global_logits
                         + alpha * spatial_logits,
                         dim=1)
output         = x + out_scale * sum_i(weights_i * expert_i(x))
```

`alpha` is a scalar `nn.Parameter` initialized to exactly zero. At initialization, a spatially enabled block is numerically equivalent to the original global-only gate while `alpha` can learn whether spatial correction is useful. Do not zero-initialize the final spatial projection as well, because zeroing both paths would prevent either from receiving a useful first gradient.

Expose a side-effect-free routing method that returns the normalized weights for tests and offline diagnostics. Do not call `.item()`, accumulate Python statistics, or retain full activation maps during the normal training forward.

## Scope and configuration

Add `spatial_moe_groups: str = "none"` to `EFMSR`. Accepted values are:

- `none`: all MEPA modules use the original global gate;
- `last3`: groups 0–2 remain global-only and all 18 MEPAs in groups 3–5 use the spatial router;
- `all`: all 30 MEPAs use the spatial router for a later scope ablation.

Any non-`none` mode requires `all_mepa=True`; reject incompatible or unknown values with `ValueError`. Pass a boolean through `EFMSR -> AllMEPAGroup -> MEPAOnlyBlock -> MoEPreAttention -> MultiScaleMoEBlock`. Do not change original `EFMGroup` behavior.

The formal combined configuration uses:

```yaml
all_mepa: true
all_mepa_group_tail: sfb
spatial_moe_groups: last3
```

Create only these phase-two entry points:

- `options/train/train_EFMSRv2_SFB_SpatialMoE_Last3_AID_x4.yml`
- `options/test/test_EFMSRv2_SFB_SpatialMoE_Last3_AID_x4.yml`

The training file is copied from the existing SFB training configuration and changes only the experiment name and `spatial_moe_groups`. The test file follows the same rule plus a distinct checkpoint path. Existing baseline and SFB configurations remain unchanged.

## Efficiency boundary

At `C=180`, one router has approximately 6.36k parameters and 18 routers add approximately 0.115M parameters. The implementation test must enforce an incremental router budget below 0.12M parameters for `last3`. This is a structural ceiling, not a measured latency or FLOPs claim. Formal profiling must record Params, FLOPs, peak VRAM, throughput, median latency, and p95 latency on the same device and input protocol as SFB.

## Tests

- `SpatialMoERouter` returns `[B,3,H,W]` for regular, irregular, and small spatial sizes.
- Routing weights are finite, non-negative, and sum to one across the three experts at every pixel.
- Input, `alpha`, and router parameter gradients are finite. Router-gradient tests set `alpha` to a small nonzero value after separately checking zero initialization.
- With `alpha=0`, spatial routing matches global-only routing and output within floating-point tolerance when shared parameters and inputs are identical.
- `none`, `last3`, and `all` instantiate exactly 0, 18, and 30 spatial routers, respectively.
- The formal combined model contains 30 `MoEPreAttention`, 18 `SpatialMoERouter`, six `SpatialFrequencyBlock`, and zero `FourierDynamicWindowAttention` modules.
- The first three groups are global-only and the last three are spatially routed in `last3` mode.
- Invalid modes and spatial routing on `all_mepa=False` fail clearly.
- Existing EFMSRv2 baseline and SFB state-dict keys remain unchanged when `spatial_moe_groups` is omitted or `none`.
- The combined AID configs preserve every approved protocol field and differ from SFB only in isolated experiment fields.
- A small x4 forward produces `[1,3,64,64]`; outputs and gradients are finite.

## Diagnostics and stopping rules

Routing diagnostics are offline evaluation artifacts, not mandatory work in every forward. On a fixed validation subset, record expert mean utilization, spatial entropy, and per-expert spatial variance using the side-effect-free routing method or forward hooks. Target-versus-background routing differences require a fixed ROI or annotation manifest; do not claim them without one.

Stop or reject the candidate on NaN/Inf, invalid output shape, non-finite gradients, CUDA OOM, persistent one-expert collapse, changed dataset/evaluation protocol, or material efficiency regression without quality improvement. A full result is not attributable to phase two unless SFB and combined runs use identical training and evaluation conditions.

## Acceptance and rollback

Implementation acceptance requires failing-first tests, focused test success, SFB and All-MEPA regression success, syntax checks, exact module counts, config equivalence, and a clean tracked worktree. CUDA AMP should be checked when CUDA is available and reported as skipped otherwise.

No server upload is automatic. Before training, generate the mandatory baseline-to-HEAD server handoff with required upload, recommended upload, local-only, server-delete, dependency, config, command, commit, and uncommitted-file sections.

If the combined model fails implementation or experiment gates, retain the completed SFB branch at `9c1fa616`; do not modify or delete the first-stage worktree. The new isolated worktree and branch may be removed only after a separate explicit user request.
