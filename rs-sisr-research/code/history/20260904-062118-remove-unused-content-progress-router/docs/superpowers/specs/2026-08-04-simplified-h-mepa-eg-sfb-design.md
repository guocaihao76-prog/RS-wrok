# Simplified H-MEPA + EG-SFB Design Specification

## 1. Decision and scope

This version starts from the validated MEPA + EG-SFB baseline at commit
`83464be21d731610e444a94fbf9c09ae2fcfd8fa`. It keeps the established
six-group super-resolution backbone and changes only two internals of MEPA:

1. replace the three homogeneous multi-kernel experts with three lightweight,
   role-specific heterogeneous experts;
2. replace the GAP-only Gate with a content-and-restoration-progress Router.

The MEPA position before PFA attention, PFA, ConvFFN, group topology, EG-SFB,
reconstruction head, training protocol, and telemetry-to-EG-SFB data flow are
frozen. The formal module name is **Heterogeneous Mixture-of-Experts
Pre-Attention (H-MEPA)**. The network-level candidate is referred to as
**H-MEPA + EG-SFB**.

This document defines an architectural hypothesis, not an empirical result.
PSNR, SSIM, LPIPS, small-target recovery, expert specialization, and runtime
improvements must not be claimed until matched experiments verify them.

## 2. Frozen architecture and protocol

The following properties must remain identical to the baseline:

- six residual groups with depths `[4, 4, 4, 6, 6, 6]`;
- 30 pre-attention expert modules in total;
- embedding dimension `C=180`;
- MEPA/H-MEPA remains immediately before the existing PFA window or shifted
  window attention;
- existing PFA attention equations and feature-bank interaction;
- existing post-attention `ConvFFN` and residual equations;
- expert residual scale `out_scale`, initialized to `0.001`;
- one EG-SFB at each group tail, six in total;
- EG-SFB spatial branch, Fourier branch, fusion, six-channel-group controller,
  identity-compatible initialization, and gradient-control semantics;
- x4 PixelShuffle reconstruction;
- AID x4, 420k iterations, L1-only training protocol for the formal comparison.

Legacy `MultiScaleMoEBlock`, MEPA, SFB, and MG-SFB entry points must remain
available and behaviorally unchanged. The completed full RS-HEM branch at
`905648eae6bfa2ed04afd61bbd6d021da2bac4ff` is an archived comparison version;
it must not be modified or wholesale cherry-picked into this version.

## 3. Deliberately excluded mechanisms

The simplified design does **not** include:

- Haar, Sobel, DWT, or another explicit high-frequency Router descriptor;
- Soft Top-2, Top-3, hard Top-k, masking, or sparse dispatch;
- a load-balancing or expert-utilization auxiliary loss;
- a stage/depth embedding;
- an always-on shared expert or zero expert;
- pixel-level, window-level, or spatially adaptive routing;
- a new FFT, frequency branch, or additional group-tail module;
- a separate telemetry loss.

All three experts are evaluated and continuously fused by a three-way softmax.
These exclusions are part of the formal specification, not optional defaults.
They keep the causal story focused on expert heterogeneity and better routing
context rather than a stack of independent mechanisms.

## 4. Single-block data flow

Let group input be `X_0` and the token tensor entering block `i` be `X_i`, both
with shape `[B, N, C]`, where `N=H*W`. The block follows the baseline ordering:

```text
X_i [B,N,C]
  -> Norm1
  -> PatchUnEmbed
M_i [B,C,H,W]
  -> H-MEPA(M_i, X_i - X_0)
M'_i [B,C,H,W] + telemetry t_i [B,6]
  -> PatchEmbed
  -> unchanged PFA W-MSA/SW-MSA and its residual path
  -> unchanged Norm2 + ConvFFN and its residual path
X_{i+1} [B,N,C]
```

H-MEPA itself is:

```text
p_i = Router(M_i, X_i - X_0)                         # [B,3]
E_i,k = Expert_k(M_i), k in {dir, context, structure} # [B,C,H,W]
U_i = sum_k p_i,k * E_i,k                             # [B,C,H,W]
M'_i = M_i + out_scale * U_i                          # [B,C,H,W]
```

`out_scale` remains a learned scalar initialized to `0.001`. The Router changes
which expert responses are emphasized, but it does not move the mixture after
attention and does not alter PFA or ConvFFN.

## 5. Three heterogeneous conditional experts

For `C=180`, set:

```text
expert_width h = floor(C / 8) = 22
low_rank r = 8
activation = GELU
```

Each expert maps `[B,180,H,W] -> [B,180,H,W]`. All convolutions retain spatial
resolution. The three experts share no weights and have distinct restoration
roles.

### 5.1 Directional detail expert

Purpose: model horizontal and vertical edge continuity useful for roads,
runways, roofs, field boundaries, and elongated small structures.

```text
Z = GELU(Conv1x1_180->22(M))
H = DWConv1x7_22(Z)
V = DWConv7x1_22(Z)
D = GELU(Conv1x1_44->22(Concat(H,V)))
E_dir = Conv1x1_22->180(Z + D)
```

The residual `Z + D` preserves local content if directional filtering is not
useful. This expert changes operator geometry, not only kernel size.

### 5.2 Low-rank context expert

Purpose: use compact global channel context to maintain large-region and
repeated-structure consistency while keeping the spatial feature path local.

```text
Z = GELU(Conv1x1_180->22(M))
g = GAP(Z)                                           # [B,22,1,1]
g = GELU(Conv1x1_22->8(g))
a = Sigmoid(Conv1x1_8->22(g))
E_ctx = Conv1x1_22->180(Z * (1 + a))
```

The `1+a` modulation avoids suppressing the complete reduced feature at
initialization and gives this expert a different function from spatial
large-kernel filtering.

### 5.3 Multi-scale structure expert

Purpose: aggregate compact, medium, and wider structural context for remote
sensing objects with large scale variation.

```text
Z = GELU(Conv1x1_180->22(M))
S1 = DWConv3x3_d1_22(Z)
S2 = DWConv3x3_d2_22(Z)
S3 = DWConv3x3_d3_22(Z)
S = GELU(Conv1x1_66->22(Concat(S1,S2,S3)))
E_str = Conv1x1_22->180(Z + S)
```

Dilations use matching padding `1`, `2`, and `3`. The branches provide
different effective receptive fields without three full-width convolutions.

## 6. Simplified content-progress Router

The Router uses exactly two descriptors. It produces one sample-level mixture
for each H-MEPA block, matching the stable granularity of the original Gate.

### 6.1 Content descriptor

From the normalized feature map entering H-MEPA:

```text
c_i = LayerNorm(GAP(M_i))                             # [B,180]
h_c = Linear_180->22(c_i)                             # [B,22]
```

This retains the original Gate's global content premise while normalizing the
descriptor before projection.

### 6.2 Restoration-progress descriptor

The group anchor is fixed at `X_0`. Before block `i`, compute:

```text
R_i = PatchUnEmbed(X_i - X_0)                         # [B,180,H,W]
r_i = LayerNorm(Mean(abs(R_i), dims=(H,W)))           # [B,180]
h_r = Linear_180->22(r_i)                             # [B,22]
```

`abs` prevents opposite-signed residual responses from cancelling. The first
block naturally receives a zero progress map. The descriptor describes how
much the current group has already restored per channel; it is not a stage
embedding and contains no explicit frequency transform.

The progress path remains attached to autograd. It has no separate detach
switch because detaching it would define another architectural candidate and
expand the required ablation set.

### 6.3 Routing equation

```text
h_i = GELU(h_c + h_r)                                 # [B,22]
l_i = Linear_22->3(h_i)                               # [B,3]
p_i,k = exp(l_i,k) / sum_j exp(l_i,j)                 # [B,3]
```

Initialize the logit head with a small truncated-normal standard deviation
`1e-3` and zero bias, giving a near-uniform initial mixture. There is no
temperature hyperparameter in the formal candidate. Every `p_i,k` is retained;
no probability is masked or renormalized after softmax.

For the Router ablation only, support `legacy_gap`, which uses the baseline
GAP-MLP Gate unchanged. The formal candidate uses `content_progress`. This
explicit enum avoids treating a disabled progress projection as equivalent to
the original Gate when normalization or activation differs.

## 7. Telemetry and EG-SFB interface

Telemetry remains an internal information interface, not an auxiliary
prediction head or a separate paper contribution.

For each block, reuse the already computed softmax probabilities and expert
outputs:

```text
e_i,k = Mean(abs(E_i,k), dims=(C,H,W))                 # [B]
v_i,k = p_i,k * e_i,k                                 # [B]
q_i,k = (v_i,k + eps * p_i,k) / (sum_j v_i,j + eps)   # [B]
t_i = Concat(p_i, q_i)                                # [B,6]
```

No expert is evaluated twice. `p` measures Router use, whereas `q` estimates
effective contribution after accounting for response magnitude. `out_scale`
is omitted from `q` because the same scalar multiplies every expert and cancels
under normalization. The `eps * p` smoothing preserves a normalized,
well-defined contribution distribution even if every expert response has zero
energy.

For a group of depth `D`, stack telemetry as `T in [B,D,6]` and compute:

```text
mu = Mean(T, dim=1)                                   # [B,6]
sigma = sqrt(Mean((T-mu)^2, dim=1) + eps)             # [B,6]
g_expert = Concat(mu, sigma)                          # [B,12]
```

Use population variance (`unbiased=False`) so the descriptor is consistent for
both four-block and six-block groups. At group end:

```text
Z = final group feature before tail                   # [B,C,H,W]
Delta = PatchUnEmbed(X_D - X_0)                       # [B,C,H,W]
Y = EG-SFB(Z, Delta, g_expert)                        # [B,C,H,W]
```

The existing EG-SFB controller consumes the `[B,12]` expert descriptor and
group residual. Its spatial/Fourier branches and identity initialization are
unchanged. The existing `expert_guidance_detach` switch remains available for
compatibility, but it is not a required new training run in the minimal H-MEPA
ablation matrix. The formal candidate uses the already validated EG-SFB
setting.

## 8. Parameter and compute budget

The analytical trainable-parameter budget for `C=180`, `h=22`, `r=8`, and
Router hidden width 22 is:

| Component | Parameters per H-MEPA |
|---|---:|
| Directional detail expert | 9,464 |
| Low-rank context expert | 8,504 |
| Multi-scale structure expert | 10,256 |
| Content-progress Router | 8,753 |
| Learned `out_scale` | 1 |
| **H-MEPA total** | **36,978** |

The Router count includes two `LayerNorm(180)`, two `Linear(180,22)`, and one
`Linear(22,3)`; it excludes the removed Haar projection and any Top-k state.

Comparison estimate:

| Model scope | Estimated parameters |
|---|---:|
| Original MEPA | 31,762 per block |
| H-MEPA | 36,978 per block |
| Increment | 5,216 per block |
| 30-block increment | 156,480 |
| MEPA + EG-SFB baseline | 14,785,083 total |
| H-MEPA + EG-SFB candidate | 14,941,563 total |
| Estimated total increase | 1.058364% |

Dense expert spatial MACs are estimated at roughly `27.08K` per spatial
position versus `27.04K` for the original experts. This comparison does not
substitute for measurement: the implementation must report exact parameters,
MACs/FLOPs under one documented input size, inference latency, peak memory,
and training throughput. All experts remain dense, so this design does not
claim sparse-compute acceleration.

## 9. Initialization and checkpoint policy

- retain `out_scale=0.001` to limit the effect of newly initialized experts at
  the beginning of training;
- use standard project initialization for expert convolutions;
- initialize the Router logit head near zero as specified above;
- preserve all compatible PFA, ConvFFN, EG-SFB, shallow-feature, and
  reconstruction state-dict names;
- give H-MEPA-specific modules distinct names rather than silently changing
  legacy MEPA behavior;
- train the formal candidate from iteration zero.

Because all three expert operators and the Router are replaced, the baseline
MEPA expert/Gate weights are not treated as a formal checkpoint migration.
Partial compatible-weight loading may be used only for an initialization
sanity test, not as the main comparison protocol.

## 10. Code and configuration contract

The implementation plan should use the following boundaries:

- add a focused primitive module such as `basicsr/archs/h_mepa.py` for the
  three experts, Router, and dense mixture;
- add distinct pre-attention H-MEPA block and group wiring while reusing the
  existing PFA, ConvFFN, EG-SFB, patch embed/unembed, and reconstruction code;
- register a distinct network entry point such as `HMEPAEGSFBSR`;
- preserve legacy `EFMSR`, `MultiScaleMoEBlock`, `MoEPreAttention`, and MG-SFB
  code paths;
- expose only essential H-MEPA settings: expert width, low rank, Router hidden
  width, and Router type (`legacy_gap` or `content_progress`);
- do not expose Top-k, Haar, sparse-dispatch, shared-expert, stage-embedding,
  or balance-loss settings;
- add no new runtime dependency.

Formal training config:

```text
options/train/train_HMEPAEGSFBSR_AID_x4.yml
```

Minimal Router-ablation config may select `legacy_gap`; experiment names and
checkpoint directories must be unique and must not overwrite SFB-only,
MEPA+EG-SFB, DF-CGAF, Spatial-MoE, or full RS-HEM artifacts.

## 11. Minimal causal ablation matrix

| ID | Experts | Router | Group tail | Purpose |
|---|---|---|---|---|
| A | Original MEPA | Original GAP Gate | SFB | Existing validated SFB-only reference |
| B | Original MEPA | Original GAP Gate | EG-SFB | Existing MEPA + EG-SFB reference |
| C | Three heterogeneous experts | Original GAP Gate | EG-SFB | Isolate expert redesign |
| D | Three heterogeneous experts | Content + progress | EG-SFB | Full H-MEPA + EG-SFB candidate |

The causal comparisons are:

- `A -> B`: established EG-SFB contribution;
- `B -> C`: heterogeneous-expert contribution;
- `C -> D`: content-progress Router contribution.

No formal No-Haar, Top-3, sparse-dispatch, balance-loss, shared-expert, or
single-expert-removal training run is required. Mechanism evidence should
instead use telemetry visualizations: expert usage `p`, effective contribution
`q`, group-wise trends, entropy, and representative scene/object categories.
These diagnostics are descriptive and do not replace metric comparisons.

All promoted results must use the same AID x4 420k L1-only protocol and the
same evaluation implementation. AID, DIOR, and DOTA results may support
cross-dataset generality only when preprocessing, color space, crop border,
checkpoint selection, and LPIPS convention are documented consistently.

## 12. Verification and acceptance criteria

Implementation acceptance requires:

- syntax/import checks and registry construction;
- exact shape preservation for even and irregular `H,W` where the baseline is
  valid;
- finite CPU float32 forward/backward and CUDA AMP checks when CUDA is
  available;
- exact counts of 30 H-MEPA modules and six EG-SFB tails;
- zero Haar descriptors, Top-k masks, sparse dispatchers, shared experts, and
  new FFT modules in the formal graph;
- tests for each expert's shape and gradient flow;
- Router probability shape `[B,3]`, finiteness, non-negativity, and row sum 1;
- proof that every expert is evaluated exactly once per H-MEPA call;
- telemetry shape `[B,6]`, normalized `q`, finiteness, and gradient flow;
- group aggregation shape `[B,12]` for depths four and six;
- regression tests showing unchanged legacy MEPA/MG-SFB construction;
- measured parameter delta consistent with the analytical budget;
- documented MAC/FLOP, latency, memory, and throughput measurements;
- README version documentation after implementation;
- a server-training handoff generated from the isolation baseline versus the
  final implementation commit.

Experimental acceptance requires a from-iteration-zero matched comparison.
The candidate is considered structurally successful only if its improvements
are repeatable and not purchased by an unexplained evaluation or training
protocol change.

## 13. Risks and controls

### Expert redundancy

The three experts may still converge to similar responses. Control this risk
with `p/q` distributions, pairwise response correlation, and scene-level
visualization before considering an additional regularizer. Do not add a
diversity loss pre-emptively.

### Global routing granularity

Sample-level routing may miss tiny local objects. It is retained because the
previous spatial Router was ineffective and because changing routing
granularity would confound the expert redesign. Revisit coarse spatial routing
only as a separate future version if D fails for a diagnosed routing reason.

### Progress-descriptor coupling

`X_i-X_0` creates an additional gradient path across the group. Monitor Router
entropy, gradient norms, and numerical stability. Do not detach or clip this
path without defining and testing a separate candidate.

### Metric gain versus complexity

The expected parameter increase is small, but quality improvement is unknown.
Report the complete quality-efficiency trade-off and retain C as the simpler
fallback if the new Router adds no repeatable benefit.

## 14. Version, rollback, and server boundary

- Isolation base: `83464be21d731610e444a94fbf9c09ae2fcfd8fa`.
- Original dirty MG-SFB worktree and all its local experiment/evaluation files
  remain untouched.
- Full RS-HEM comparison version remains at
  `905648eae6bfa2ed04afd61bbd6d021da2bac4ff`.
- This isolated version must be developed and committed only on its dedicated
  branch/worktree.
- Rollback means returning to the stable MEPA + EG-SFB commit or its preserved
  worktree; no reset, stash, or overwrite is required.

When implementation is complete and server training is the next step, compare
the isolation base commit with current `HEAD` and classify all paths as:

1. required upload;
2. recommended upload;
3. local-only;
4. server deletion required.

The handoff must include repository-relative server paths, formal and ablation
configs, launch commands, current commit ID, dependency changes, and all
uncommitted files. It generates a checklist only and must not upload files
automatically.
