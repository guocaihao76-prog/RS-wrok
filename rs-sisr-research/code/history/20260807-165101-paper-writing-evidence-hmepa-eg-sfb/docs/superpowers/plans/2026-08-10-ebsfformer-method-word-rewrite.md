# EBSFFormer Method Word Rewrite Implementation Plan

> **For agentic workers:** Execute this plan inline in the current task. Do not delegate. Each step ends with a verifiable artifact or check.

**Goal:** Rewrite the EBSFFormer method section as a substantially fuller Chinese Word draft whose organization follows the method-writing patterns of SwinIR and EFMSR while remaining faithful to the final EBSFFormer code and Figure 1–3 specifications.

**Architecture:** Preserve the existing Chinese paper draft as the document template and create a new v0.2 file. Replace only Section 3 and its embedded method table/figure placeholders. Organize the rewrite as network architecture, RDEM, behavior-guided spatial-frequency collaboration, and mechanism discussion; place equations and Figure 1–3 at the points where the prose first needs them.

**Tech Stack:** Python 3 from the bundled Codex runtime, `python-docx`, OOXML paragraph insertion, Microsoft Word PDF export when available, `pypdfium2`/Pillow for render QA.

## Global Constraints

- Paper language is Chinese.
- SwinIR is the comparison baseline and macro-backbone reference; EFMSR is a limited writing/provenance reference, not the baseline.
- Do not claim the SwinIR-style macro-architecture, PFA, ConvFFN, PixelShuffle, or the basic spatial-frequency branches as new contributions.
- The final router is GCR/`legacy_gap`; do not describe the rejected recovery-progress router.
- RDEM executes all three experts and uses dense Softmax fusion; there is no Top-k dispatch or load-balancing loss.
- Expert names denote structural design roles, not empirically proven semantic specialization.
- EBGC uses `mean(|Delta_g|)`, population standard deviation, six spatial gains, six frequency gains, and 30-channel broadcasting per gain.
- Final guidance is `full` with `detach=false`; the only training loss is pixelwise L1.
- Preserve the source DOCX and write a new output file.

---

### Task 1: Reference-method analysis

**Files:**
- Read: `C:/Users/64867/Downloads/SwinIR.pdf`
- Read: `C:/Users/64867/Downloads/EFMSR的全文翻译.pdf`
- Read: `C:/Users/64867/Documents/Codex/2026-08-05/cha/outputs/超分辨率论文方法部分写作指南.md`

- [x] Extract and visually inspect SwinIR method pages 2–4.
- [x] Extract and visually inspect EFMSR method pages 3–7.
- [x] Record the transferable pattern: architecture first; input/output and stage equations; figure before module detail; each core module follows motivation → structure → equations → interpretation; close with a short mechanism discussion.

### Task 2: EBSFFormer method outline

**Files:**
- Read: `docs/paper-preparation/EBSFFormer-Method-Revised-v1.md`
- Read: `docs/paper-preparation/EBSFFormer-Figure-1-Spec-v1.md`
- Read: `docs/paper-preparation/EBSFFormer-Figure-2-Spec-v1.md`
- Read: `docs/paper-preparation/EBSFFormer-Figure-3-Spec-v1.md`

- [ ] Use Section 3.1 for the three-stage network architecture, deep-group equations, reconstruction, and L1 objective.
- [ ] Use Section 3.2 for GCR, DDE/LRCE/MSSE, dense fusion, and the behavior vector `[pi,rho]`.
- [ ] Use Section 3.3 for GEBD, residual-amplitude descriptor, EBGC gains, spatial/FFT branches, and group output.
- [ ] Use Section 3.4 to explain the expert-to-frequency collaboration chain and inheritance/new-design boundary without adding experimental claims.

### Task 3: Word rewrite

**Files:**
- Read: `docs/paper-preparation/EBSFFormer-Chinese-Draft-v0.1.docx`
- Create: `docs/paper-preparation/EBSFFormer-Chinese-Draft-v0.2-Method-Rewritten.docx`

- [ ] Copy v0.1 to the v0.2 output path.
- [ ] Remove the old Section 3 body, method mapping table, and old placeholders while preserving Sections 1, 2, 4, 5, and References.
- [ ] Insert the rewritten Section 3 using the existing heading and body styles.
- [ ] Insert centered numbered equations with Cambria Math.
- [ ] Insert the available Figure 1 preview and captions; insert clearly labeled reserved positions for Figures 2 and 3 based on the confirmed specifications.
- [ ] Keep author-verification gaps in the draft’s existing verification appendix rather than adding unsupported claims to the method prose.

### Task 4: Structural and visual verification

**Files:**
- Verify: `docs/paper-preparation/EBSFFormer-Chinese-Draft-v0.2-Method-Rewritten.docx`
- Create for QA only: `tmp/docx-method-rewrite/`

- [ ] Confirm that the document opens with `python-docx`, contains Section 3.1–3.4 in order, and retains Section 4 immediately after Section 3.
- [ ] Confirm all planned equation numbers are present exactly once.
- [ ] Export the Word file to PDF through Microsoft Word if LibreOffice is unavailable.
- [ ] Render every output page to PNG and inspect the rewritten method pages for clipping, blank pages, image overflow, font substitution, and broken captions.
- [ ] Correct layout defects and repeat the export/render check.
- [ ] Run the five-pass prose check: throat-clearing, passive constructions, self-praising adjectives, banned AI wording, and concrete technical definitions.
