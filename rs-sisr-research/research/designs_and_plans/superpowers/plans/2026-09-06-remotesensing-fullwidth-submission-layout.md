# Remote Sensing Full-Width Submission Layout Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce a clean Remote Sensing submission PDF with full-width single-column text and no publication-stage metadata.

**Architecture:** Replace the MDPI published-article front matter with a neutral A4 submission layout while preserving the manuscript body, equations, result values, figures, tables, and numeric citations. Resize only the LaTeX placement of figures and tables; do not alter image files or scientific content.

**Tech Stack:** pdfLaTeX, `latexmk`, `geometry`, `caption`, `titlesec`, `natbib`, Poppler.

## Global Constraints

- Preserve all scientific text, numerical values, figures, tables, equations, and citation keys.
- Do not insert author affiliations, dates, copyright text, publisher notes, preprint text, or other unsupplied metadata.
- Keep figures and tables adjacent to their first discussion where float placement permits.
- Maintain table text at no less than 8 pt.

---

### Task 1: Replace publication-style front matter with submission front matter

**Files:**
- Modify: `EBSFFormer_RemoteSensing.tex:1-37`

- [x] Replace the `mdpi` document class and its publication metadata commands with a neutral A4 article preamble.
- [x] Retain the title, author placeholder, abstract, and keywords.
- [x] Add line numbering for the peer-review PDF without a publisher sidebar or footer.

### Task 2: Normalize float dimensions for the full-width layout

**Files:**
- Modify: `EBSFFormer_RemoteSensing.tex:55-675`

- [x] Reduce figure widths according to the source aspect ratios so that figures do not dominate pages.
- [x] Use 8 pt table text and width-bounded tables; do not use image or table source edits.
- [x] Keep captions directly below figures and directly above tables.

### Task 3: Compile and visually inspect the submission PDF

**Files:**
- Produce: `EBSFFormer_RemoteSensing.pdf`

- [x] Compile with `latexmk -pdf` until references resolve.
- [x] Confirm no undefined references, undefined citations, LaTeX errors, or overfull boxes remain.
- [x] Render and inspect the title page, representative method pages, figure pages, table pages, and references.

### Task 4: Update the submission package

**Files:**
- Produce: `EBSFFormer_RemoteSensing_submission_package.zip`
- Modify: `RemoteSensing_submission_checklist.md`

- [x] Package the updated source, PDF, reference source, and figure assets.
- [x] Record the reviewed format status and the user-supplied information still needed before uploading.
