# Figures 2--4, 6, and 7: Word-crop restoration for LaTeX

## Purpose
- Reader takeaway: Restore the exact visible regions used in the annotated Word manuscript so that method diagrams are centered without blank margins and qualitative figures match their captions.
- Paper claim supported: Architecture and module descriptions in Section III; attribution and receptive-field observations in Section IV-D.
- Figure type: method overview, module explanation, and qualitative analysis.
- Final placement and format: two-column IEEE figures, cropped losslessly to PNG.

## Evidence and scope
- Verified source: `EBSFFormer-v4-轻度去AI化稿.docx`, its embedded media, and each drawing's `a:srcRect` crop values.
- Not shown: Pixels hidden by the Word crop settings.
- Open decisions: The original editable/vector drawing sources were not supplied.

## Panels and content

| Figure | Message | Verified elements | Source | Crop |
| --- | --- | --- | --- | --- |
| 2 | Overall EBSFFormer and EBRG flow | Existing labels, modules, arrows, and panels | `fig_source_2.jpeg` | left 19.677%, top 24.464%, right 6.709%, bottom 13.835% |
| 3 | RDEM and expert branches | Existing CPR, DDE, LRCE, MSSE, and routing paths | `fig_source_3.jpeg` | right 7.561%, bottom 7.919% |
| 4 | GEBD--EBGC--EB-SFCB guidance | Existing behavior aggregation, gains, branches, and legend | `fig_source_4.jpeg` | top 3.191%, right 30.014%, bottom 12.173% |
| 6 | Two LAM samples | `airport_102` and `parking_104` only | `fig_source_6.png` | bottom 33.266% |
| 7 | Four ERF methods | SwinIR, RGT, FAT, and Ours only | `fig_source_7.png` | left 32.178% |

## Visual grammar
- Reading order: unchanged from the source images.
- Color, shapes, arrows, labels, and notation: unchanged.
- Typography: unchanged; crop only.
- Accessibility: unchanged from the supplied figures.

## Reproducibility
- Generator: `crop_word_figures.py`.
- Data source: embedded media extracted from the annotated Word manuscript.
- Random seed: not applicable.
- Export path: `EBSFFormer_JSTARS_figures/fig2_cropped.png`, `fig3_cropped.png`, `fig4_cropped.png`, `fig6_cropped.png`, and `fig7_cropped.png`.

## Caption
Captions remain unchanged because the crop restores the visible content already described by the manuscript.
