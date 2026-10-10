# RDEM and Behavior-Guided Figures Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce two submission-ready, editable vector method figures that accurately communicate RDEM and the GEBD--EBGC--EB-SFCB guidance chain.

**Architecture:** Each figure is authored as a standalone, hand-editable SVG with all labels and arrows as vector elements. The SVGs encode only module connections verified in the cited implementation; PDF and PNG versions are rendered from the same SVG sources for paper and document preview use.

**Tech Stack:** SVG 1.1, Arial/Helvetica, ImageMagick SVG rendering, Windows PowerShell.

## Global Constraints

- Preserve the verified model state at commit `490147d31bf6cfc3906247bc73d3816da6d22fb6`.
- Use English labels inside IEEE double-column figures, with a 180 mm-wide artboard and white, flat vector styling.
- Use dark solid arrows only for reconstruction features, thin gray solid arrows for derived residual descriptors, and orange dashed arrows only for behavioral guidance.
- Do not show Top-k dispatch, progress routing, unimplemented frequency filters, experimental gains, or semantic expert specialization claims.
- Re-render every export from the editable SVG source; the figures have no random data and therefore no seed.

---

### Task 1: Verify the architecture evidence and record the figure sources

**Files:**
- Read: `basicsr/archs/h_mepa.py:27-189`
- Read: `basicsr/archs/sfb.py:7-202`
- Read: `basicsr/archs/efmsr_arch.py:1328-1377`
- Read: `docs/paper-preparation/EBSFFormer-Figure-2-Spec-v1.md`
- Read: `docs/paper-preparation/EBSFFormer-Figure-3-Spec-v1.md`

**Interfaces:**
- Consumes: The two approved Figure Specs and the stated final-model configuration.
- Produces: A verified element list used directly by the SVGs.

- [ ] **Step 1: Verify the RDEM routing, experts, dense sum, residual scale, and behavior output**

Run:

```powershell
rg -n -C 3 "LegacyGAPRouter|DirectionalDetailExpert|LowRankContextExpert|MultiScaleStructureExpert|out_scale|contributions" basicsr/archs/h_mepa.py
```

Expected: GAP-to-Softmax routing, three fully evaluated experts, dense weighting, `out_scale = 0.001`, and `Concat(π, ρ)` are visible.

- [ ] **Step 2: Verify the group behavior aggregation, controller, and two restoration branches**

Run:

```powershell
rg -n -C 3 "aggregate_mepa_guidance|abs\(\)\.mean|repeat_interleave|rfft2|irfft2|MEPAGuidedSpatialFrequencyBlock" basicsr/archs/sfb.py basicsr/archs/efmsr_arch.py
```

Expected: population standard deviation, residual-amplitude pooling, 6-to-180 channel repetition, and separate spatial/spectral gain paths are visible.

- [ ] **Step 3: Record source provenance in the SVG metadata**

Add `dc:source` metadata that names the two Figure Specs, the three implementation files, the final configuration, and the verified commit.

### Task 2: Author Figure 2 as an editable SVG

**Files:**
- Create: `docs/paper-preparation/figures/figure2-rdem.svg`
- Test: `docs/paper-preparation/figures/figure2-rdem.svg`

**Interfaces:**
- Consumes: Verified RDEM elements from Task 1.
- Produces: A 180 mm-wide vector source with an upper dense-mixture panel and lower behavior panel.

- [ ] **Step 1: Build the upper RDEM panel**

Draw an input `M`, the `GCR` box labeled `GAP → 1×1 Conv 180→22 → ReLU → 1×1 Conv 22→3 → Softmax`, and three named expert rows. Route `π_d`, `π_c`, and `π_s` only to their respective circular multiplication nodes, then connect the nodes to `Σ`, `U`, `× α`, the residual addition node, and `M′`.

- [ ] **Step 2: Build the lower expert-behavior panel**

Draw `E_d(M), E_c(M), E_s(M) → e_k = Mean(|E_k|`, route `π` from GCR into `π ⊙ e`, and end at `t = Concat(π, ρ) ∈ R⁶`. Include the concise formula `ρ = Normalize(π ⊙ e)` without displaying the implementation epsilon.

- [ ] **Step 3: Validate Figure 2's SVG structure**

Run:

```powershell
[xml](Get-Content -LiteralPath docs/paper-preparation/figures/figure2-rdem.svg -Raw) | Out-Null
```

Expected: No XML parse error.

### Task 3: Author Figure 3 as an editable SVG

**Files:**
- Create: `docs/paper-preparation/figures/figure3-behavior-guided-sfc.svg`
- Test: `docs/paper-preparation/figures/figure3-behavior-guided-sfc.svg`

**Interfaces:**
- Consumes: Verified GEBD, EBGC, and EB-SFCB elements from Task 1.
- Produces: A 180 mm-wide three-band vector source with independently traceable spatial and spectral gains.

- [ ] **Step 1: Draw the behavior-aggregation band**

Show three representative `t_g,i = [π, ρ]` vectors, their stack `T_g ∈ R^(B×D_g×6)`, and an orange-dashed sequence through `Mean over D_g | Population Std over D_g` to `GEBD b_g = [μ_g, σ_g] ∈ R¹²`.

- [ ] **Step 2: Draw the dual-input EBGC band**

Show `Δ_g = F_g^pre − F_(g−1)`, `mean_H,W(|Δ_g|) ∈ R¹⁸⁰`, `Linear 180→22`, `GEBD → Linear 12→22`, addition, `GELU`, `Linear 22→12`, and `1+tanh`. Split the result into `γ_s ∈ R⁶` and `γ_f ∈ R⁶`, each followed by `repeat ×30 channels`.

- [ ] **Step 3: Draw the EB-SFCB reconstruction band**

Draw parallel spatial and spectral branches from `F_g^pre`. The spatial label is `3×3 → LReLU → 3×3 + skip`; the spectral label is `1×1 ↓ → LReLU → rFFT2 → Re/Im 1×1 Mix + LReLU → irFFT2 → residual → 1×1 ↑`. Connect `γ_s` only to the spatial multiplication and `γ_f` only to spectral multiplication, then draw `Concat → 1×1 Conv → PatchEmbed`, addition with `F_(g−1)`, and output `F_g`.

- [ ] **Step 4: Validate Figure 3's SVG structure**

Run:

```powershell
[xml](Get-Content -LiteralPath docs/paper-preparation/figures/figure3-behavior-guided-sfc.svg -Raw) | Out-Null
```

Expected: No XML parse error.

### Task 4: Export and inspect the final figures

**Files:**
- Create: `docs/paper-preparation/figures/figure2-rdem.pdf`
- Create: `docs/paper-preparation/figures/figure2-rdem-preview.png`
- Create: `docs/paper-preparation/figures/figure3-behavior-guided-sfc.pdf`
- Create: `docs/paper-preparation/figures/figure3-behavior-guided-sfc-preview.png`

**Interfaces:**
- Consumes: The two validated SVG sources.
- Produces: Raster previews and vector PDF exports derived from the sources.

- [ ] **Step 1: Export each SVG to PDF and 300 dpi PNG**

Run:

```powershell
magick -density 300 docs/paper-preparation/figures/figure2-rdem.svg docs/paper-preparation/figures/figure2-rdem.pdf
magick -density 300 docs/paper-preparation/figures/figure2-rdem.svg docs/paper-preparation/figures/figure2-rdem-preview.png
magick -density 300 docs/paper-preparation/figures/figure3-behavior-guided-sfc.svg docs/paper-preparation/figures/figure3-behavior-guided-sfc.pdf
magick -density 300 docs/paper-preparation/figures/figure3-behavior-guided-sfc.svg docs/paper-preparation/figures/figure3-behavior-guided-sfc-preview.png
```

Expected: Four nonempty exports exist and retain the 180 mm-wide composition.

- [ ] **Step 2: Inspect the PNG previews at final-column scale**

Verify that arrow endpoints, `π/ρ`, `γ_s/γ_f`, small labels, and the explicit non-Top-k/zero-initialization notes remain readable without overlaps.

- [ ] **Step 3: Run the final Figure Spec QA checklist**

Confirm every arrow has source-code support, each gain connects to its own branch, colors retain their stated meanings, and the metadata contains no secret paths or unsupported claims.
