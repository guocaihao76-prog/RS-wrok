# EBSFFormer Backbone and Reproducibility Revision Implementation Plan

> **For agentic worker:** Use this plan to revise the Remote Sensing LaTeX manuscript without changing model outputs, tables, figures, or reported numerical results.

**Goal:** Correct the backbone attribution, distinguish the ablation backbone from the external SwinIR comparison, add only verified evaluation details, and keep LAM/ERF claims appropriately bounded.

**Files:**

- Modify: EBSFFormer_RemoteSensing.tex
- Create: this plan file
- Verify: EBSFFormer_RemoteSensing.pdf and EBSFFormer_RemoteSensing.log

### Task 1: Correct backbone attribution

1. Replace wording that identifies the PFA--ConvFFN architecture as following SwinIR.
2. Describe the fixed macro-architecture and PFA--ConvFFN backbone factually.
3. Rename Model A in the ablation discussion as the PFA--ConvFFN backbone and retain SwinIR only as an external comparison.
4. Add a source comment requiring an author-verified primary citation for PFA--ConvFFN provenance.

### Task 2: Add only verified reproducibility details

1. State the verified x4 boundary crop for PSNR/SSIM.
2. State that fixed test-pair identifiers and crop coordinates should be released with the evaluation code only if such files exist.
3. Add non-rendering author comments for unresolved checkpoint selection, DIOR/DOTA crop provenance, overlap policy, and baseline-revision information.

### Task 3: Bound visual and scope claims

1. Add a concise LAM/ERF protocol and interpretation statement without claiming unavailable supplementary material.
2. Add an author comment specifying the missing protocol fields that must accompany a future supplement or repository release.
3. Compress arbitrary-scale related work to a single scope statement.

### Task 4: Compile and inspect

1. Compile with latexmk using the engine indicated by the manuscript preamble.
2. Check the log for LaTeX errors, unresolved references/citations, and overfull boxes.
3. Confirm that the PDF is non-empty and visually inspect the edited pages.
