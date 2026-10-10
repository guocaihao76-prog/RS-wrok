# EFMSRv2 MEPA-Guided SFB Design

## 1. Objective and evidence boundary

Starting from the validated EFMSRv2 SFB-only commit
`9c1fa616bf2b33d50f3426e17f3e90865f2aa7f5`, introduce a lightweight,
MEPA-guided spatial-frequency group tail. The design keeps the original
30-MEPA topology and every MEPA routing equation intact, while exposing
MEPA expert-use and expert-response statistics to improve the existing SFB
branch fusion.

The change is a testable architectural hypothesis for remote-sensing x4
super-resolution. It may improve PSNR, SSIM, LPIPS, and small-object detail,
but no quality improvement may be claimed until matched AID experiments are
complete. This branch must not inherit Spatial-MoE or DF-CGAF code.

## 2. Frozen baseline

- Base commit: `9c1fa616bf2b33d50f3426e17f3e90865f2aa7f5`.
- Six `AllMEPAGroup` stages with depths `[4, 4, 4, 6, 6, 6]`.
- Exactly 30 `MoEPreAttention` modules and zero FDWA modules.
- One existing `SpatialFrequencyBlock` at each group tail, six in total.
- Embedding width `C=180`.
- AID x4, seed 10, GT crop 192, batch size 6, L1-only, 420k iterations,
  EMA 0.999.
- Existing `conv` and `sfb` group-tail paths remain supported and unchanged.

## 3. Options considered

### 3.1 Raw routing guidance

Aggregate only the three softmax Gate probabilities and use them to control
SFB. This is the cheapest option, but a routing probability does not show
whether the corresponding expert produced a meaningful response.

### 3.2 Contribution-only guidance

Combine Gate probabilities with expert response magnitudes. This better
represents effective multi-scale use, but does not describe the residual
restoration demand accumulated across the current group.

### 3.3 Expert-use, contribution, and group-residual guidance

Combine raw Gate use, normalized effective contribution, and the feature
increment produced by the group. This is the selected formal candidate
because it provides the strongest causal interface between the unchanged
MEPA mixture and the already validated SFB, without adding another spatial
router or another FFT.

## 4. Selected architecture: MG-SFB

The formal name used in code and experiments is **MEPA-Guided
Spatial-Frequency Block (MG-SFB)**. The name denotes the mechanism below; it
is not intended to substitute naming for empirical novelty.

### 4.1 Per-MEPA guidance telemetry

For MEPA input `x`, retain the original Gate probabilities and expert outputs:

```text
p = softmax(GAP-MLP(x))             # [B, 3, 1, 1]
e_k = Expert_k(x)                   # [B, C, H, W]
y = x + out_scale * sum_k(p_k e_k)  # unchanged MEPA output
```

When guidance is requested, also compute the response energy

```text
a_k = mean(abs(e_k), dims=(C,H,W))  # [B]
r_k = p_k * a_k                     # [B]
q_k = r_k / (sum_j(r_j) + eps)      # [B], normalized contribution
t = concat(p_1..p_3, q_1..q_3)      # [B, 6]
```

`out_scale` is not multiplied into `q`: it is common to all three experts
and cancels under normalization. A small epsilon prevents division by zero.
Telemetry must be computed from the already evaluated expert outputs; no
expert may be evaluated twice.

The MEPA Gate, experts, softmax, weighted sum, `out_scale`, attention, FFN,
and residual equations remain unchanged. Existing callers receive the
original return type unless guidance is explicitly requested by an MG-SFB
group.

### 4.2 Group aggregation

Each `AllMEPAGroup` collects one `[B,6]` telemetry vector from every MEPA in
that group. For depth `D`, stack them into `[B,D,6]`, then compute population
mean and population standard deviation along depth:

```text
mu = mean(t, dim=1)                         # [B, 6]
sigma = sqrt(mean((t - mu)^2, dim=1) + eps) # [B, 6]
expert_descriptor = concat(mu, sigma)       # [B, 12]
```

The fixed-size descriptor supports both four-block and six-block groups.
Population variance (`unbiased=False`) avoids depth-dependent correction and
is well-defined for all supported depths.

### 4.3 Group residual descriptor

Let `X` be the token tensor entering `AllMEPAGroup` and `Z` the token tensor
after all MEPAs but before the group tail. Define:

```text
Delta = PatchUnEmbed(Z - X)                  # [B, C, H, W]
d = mean(abs(Delta), dims=(H,W))             # [B, C]
```

The absolute pooled increment represents which feature channels were most
altered by the group without allowing positive and negative responses to
cancel. The original `Z` remains the input to the spatial and spectral SFB
branches.

### 4.4 Lightweight guidance controller

For `C=180`, use hidden width `max(C // 8, 1) = 22`. The controller contains:

```text
h_delta  = Linear(C, C//8)(d)
h_expert = Linear(12, C//8)(expert_descriptor)
h = GELU(h_delta + h_expert)
delta_gain = Linear(C//8, 2G)(h)
gain = 1 + tanh(delta_gain)
```

The formal candidate uses `G=6` channel groups, so each gain controls 30
contiguous channels. Validate that `C % G == 0`. Split `gain` into spatial
and spectral gains of shape `[B,G,1,1]`, expand each group gain across its
channels, and apply them before the existing fusion:

```text
s = SpatialResidualBranch(Z)
f = SpectralTransform(Z)
y = Fusion(concat(g_s * s, g_f * f))
```

The existing spatial branch, spectral branch, Fourier unit, one-FFT-per-tail
budget, and `1x1 (2C -> C)` fusion remain unchanged.

### 4.5 Identity-compatible initialization

Zero-initialize the weight and bias of the controller's final linear layer.
At initialization, `delta_gain=0` and both branch gains are exactly one.
Therefore, after loading all matching SFB-only weights, MG-SFB produces the
same output as the original SFB before the new controller learns a residual
modulation.

Existing parameter names under the spatial, spectral, and fusion branches
must be preserved so the SFB-only checkpoint can be loaded with only the new
controller parameters missing. A focused equivalence test must verify this
property numerically in evaluation mode.

### 4.6 Gradient-control semantics

The formal candidate uses `detach_guidance=False`:

- `expert_descriptor` and `d` remain attached when passed to the controller;
- controller loss gradients may therefore update the original MEPA Gate and
  experts through the telemetry path;
- the MEPA forward routing equation itself is not modified.

The ablation `detach_guidance=True` detaches both descriptors immediately
before the controller projections. It does **not** freeze MEPA parameters and
does not block the ordinary gradient from the SFB/group output back into the
MEPA feature path. It isolates only the extra guidance-gradient pathway.

## 5. Configuration and compatibility contract

Add a distinct group-tail selection rather than silently changing `sfb`:

```yaml
network_g:
  all_mepa_group_tail: mepa_guided_sfb
  mepa_sfb_num_channel_groups: 6
  mepa_sfb_detach_guidance: false
```

Rules:

- `all_mepa_group_tail` accepts `conv`, `sfb`, and `mepa_guided_sfb`.
- `mepa_guided_sfb` requires `all_mepa=true` and
  `resi_connection='1conv'`.
- `mepa_sfb_num_channel_groups` must be positive and divide `embed_dim`.
- MG-SFB-only parameters must not alter construction or state-dict keys for
  the existing `conv` and `sfb` modes.
- Do not add new runtime dependencies.
- Training and test YAMLs must use new experiment and checkpoint names so an
  MG-SFB run cannot overwrite the validated SFB-only artifacts.

## 6. Expected cost

With `C=180`, hidden width 22, 12 telemetry inputs, and 12 output gains, the
controller is expected to add approximately 4.5k trainable parameters per
group, or about 27k across six groups. This estimate must be replaced or
supplemented by measured parameter and FLOP/operation reports after
implementation.

No convolutional expert and no Fourier transform is added. The main runtime
overhead comes from absolute-value reductions over three already-computed
expert outputs in each MEPA, group statistics, and two small linear
projections per group. Peak-memory impact, measured inference latency, and
training throughput remain empirical questions.

## 7. Experiment and ablation contract

All formal comparisons use the frozen AID x4 420k protocol and report at
least PSNR and SSIM under the existing Y-channel/crop-border-4 evaluation.
LPIPS must be added through one shared evaluation path and run on identical
image pairs; its exact color-space convention must be documented.

Required architectural comparisons:

1. `SFB-only`: unchanged commit `9c1fa61`.
2. `Gate-only`: controller receives group statistics of `p` only.
3. `Contribution-only`: controller receives group statistics of `q` only.
4. `Full MG-SFB`: `p + q + Delta`, `detach_guidance=false`.
5. `Full MG-SFB Detach`: same architecture with
   `detach_guidance=true`.

If compute budget does not permit five 420k runs initially, use proxy runs
only for candidate rejection. Any model promoted as better must be retrained
from iteration zero under the complete matched protocol. DF-CGAF combination
experiments are deferred until MG-SFB independently passes the SFB-only
comparison.

Diagnostics should optionally record, without affecting normal training:

- per-group mean Gate probabilities;
- normalized expert contribution distributions;
- routing/contribution entropy;
- spatial and spectral gain distributions;
- correlations between gain changes and image/detail-frequency statistics.

These diagnostics support mechanism analysis but do not themselves establish
quality improvements.

## 8. Verification and acceptance

Implementation acceptance requires:

- syntax/import checks;
- unit tests for telemetry shape, normalization, finiteness, and gradients;
- tests that each expert is evaluated exactly once;
- group aggregation tests for depths four and six;
- MG-SFB shape tests on even and irregular spatial sizes;
- validation failures for invalid tail mode or channel-group count;
- exact counts of 30 MEPA, six MG-SFB, and zero FDWA modules;
- baseline regression tests for unchanged `conv` and `sfb` modes;
- SFB-checkpoint loading with only expected controller keys missing;
- numerical identity between initialized MG-SFB and SFB with shared weights;
- proof that `detach_guidance=false` creates telemetry-path MEPA gradients and
  `detach_guidance=true` removes only that path;
- finite CPU float32 forward/backward and CUDA AMP checks when CUDA is
  available;
- measured parameter delta and, where tooling permits, MAC/FLOP, latency,
  peak-memory, and throughput deltas.

Experimental acceptance requires matched full training and identical
evaluation. No claim of improved PSNR, SSIM, LPIPS, small-object recovery, or
publication readiness is allowed before those results exist.

## 9. Version and server-handoff boundary

All code, tests, configs, README updates, and future server-training handoff
must be produced only in the isolated MG-SFB worktree created from
`9c1fa61`. At implementation completion, compare the isolation baseline
commit with current HEAD and classify changed paths as required upload,
recommended upload, local-only, and server deletion. The handoff must list
server-relative paths, configs, launch commands, commit ID, dependency
changes, and any uncommitted files. It generates a checklist only and must
not upload files automatically.
