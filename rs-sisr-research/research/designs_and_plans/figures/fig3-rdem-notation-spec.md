# Figure 3: RDEM notation correction

## Purpose
- Reader takeaway: RDEM routes the normalized current content together with a cumulative feature change formed relative to the group-input anchor.
- Paper claim supported: Section III-B definitions in (5), (11), and (12).
- Figure type: module explanation.
- Final placement and format: two-column method figure; editable SVG plus vector PDF.

## Evidence and scope
- Verified sources: `basicsr/archs/efmsr_arch.py` at commit `c6804d3` (lines 826--840 and 906--919) and `basicsr/archs/h_mepa.py` (lines 121--129).
- Not shown: tensor reshaping and normalization operators inside the descriptor blocks.
- Open decisions: none.

## Panels and content

| Panel | Message | Verified elements | Source | Label correction |
| --- | --- | --- | --- | --- |
| (a) | Current state and group anchor jointly condition CPR | current token state, group anchor, cumulative-change descriptor, content descriptor, three experts | current model implementation | replace the ambiguous current-feature label `M_{g,l}` at the subtraction input with `X_{g,l-1}` |
| (b)--(d) | Expert operator structures | DDE, LRCE, MSSE | current figure and model implementation | unchanged |

## Visual grammar
- Reading order: top-to-bottom, left-to-right.
- Color, shape, arrows, and typography: unchanged from the existing editable source.
- Accessibility: the correction changes notation only and does not rely on color.

## Reproducibility
- Drawing source: `C:/Users/64867/Documents/rs_work/EBSFFormer_JSTARS_figures/fig3_revised.svg`.
- Data source and seed: not applicable.
- Export path: `C:/Users/64867/Documents/rs_work/EBSFFormer_JSTARS_figures/fig3_revised.pdf`.

## Caption draft
Structure of the role-differentiated expert mixer (RDEM) and generation of routing--response information.
