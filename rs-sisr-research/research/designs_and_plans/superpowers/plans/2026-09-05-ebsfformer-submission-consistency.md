# EBSFFormer Submission Consistency Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Align the manuscript's method, experiment, and ablation text with the supplied pre-submission review while retaining only statements supported by the current manuscript evidence.

**Architecture:** Edit the IEEEtran LaTeX source and its existing tables. Preserve all figure files and figure environments. Use a distinct final PDF job name because the default preview output can be locked.

**Tech Stack:** LaTeX, IEEEtran, MiKTeX pdflatex, latexmk.

## Global Constraints

- Do not edit figures or claim unverified implementation behavior.
- Do not add citations or experimental results.
- Correct the explicitly authorized MFG-HMoE DOTA PSNR value to 34.3524 everywhere it is derived from Table I.

---

### Task 1: Audit the source against the supplied review

**Files:**
- Modify: `EBSFFormer_JSTARS_English.tex`

- [ ] Identify all CPR, processing-state, full-detach, visual-interpretation, and Table VI/VII references.
- [ ] Identify definitions and claims that can be corrected strictly from the review and current source.

### Task 2: Close the minimum method notation

**Files:**
- Modify: `EBSFFormer_JSTARS_English.tex`

- [ ] Define token-form group input and spatial group features at first use.
- [ ] Replace obsolete CPR wording with the supported routing preference and response-weighted proportion description.
- [ ] Add only the supported normalization, alpha, EBGC initialization, and packed-frequency clarifications.

### Task 3: Tighten experiments and ablations

**Files:**
- Modify: `EBSFFormer_JSTARS_English.tex`

- [ ] Correct Table I MFG-HMoE DOTA PSNR and all stated comparison differences.
- [ ] Limit expert and visualization interpretations to the evidence shown.
- [ ] Correct the Full-detach definition and constrain single-run claims.
- [ ] Add permitted table notes and remove or reframe obsolete ablation claims.

### Task 4: Compile and validate

**Files:**
- Verify: `EBSFFormer_JSTARS_English_submission_consistency.pdf`

- [ ] Run `latexmk -pdf -jobname=EBSFFormer_JSTARS_English_submission_consistency -interaction=nonstopmode -halt-on-error EBSFFormer_JSTARS_English.tex`.
- [ ] Check that there are no undefined citations, undefined references, or LaTeX errors.
- [ ] Inspect page placement around revised tables and report remaining unsupported author-input gaps without inventing details.
