# EBSFFormer-v3 Positioning Tightening Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce a commented Word revision that positions EBSFFormer as a compact SwinIR-based model with competitive, rather than universal state-of-the-art, reconstruction results.

**Architecture:** Preserve all reported methods, data, and numerical results in the supplied DOCX. Revise only the framing text in the abstract, method overview, comparison section, qualitative analysis, and conclusion; attach concise Word comments that explain the evidentiary rationale for each material change.

**Tech Stack:** DOCX OOXML, python-docx, document comment helper scripts, ZIP/XML structural validation.

## Global Constraints

- Source document remains unchanged: `C:\Users\64867\Desktop\EBSFFormer-v3-fixed.docx`.
- Do not fabricate experiments, statistical tests, citations, or numerical results.
- Use cautious language for single-training-run comparisons.
- Output must be a separate `.docx` with Word comments.

---

### Task 1: Locate claim-bearing passages

**Files:**
- Read: `C:\Users\64867\Desktop\EBSFFormer-v3-fixed.docx`
- Produce: a paragraph replacement map held by the revision script.

**Interfaces:**
- Consumes: source DOCX paragraphs and tables.
- Produces: exact old-to-new text replacements that preserve factual results.

- [ ] **Step 1: Extract paragraphs and tables**

Run the document inspection script and identify passages that describe the SwinIR baseline, comparative status, and conclusion.

- [ ] **Step 2: Cross-check numbers**

Verify every retained PSNR/SSIM/parameter count against the source table before editing.

### Task 2: Create the commented revision

**Files:**
- Create: `C:\Users\64867\Documents\rs_work\EBSFFormer-v3-positioning-tightened-commented.docx`

**Interfaces:**
- Consumes: exact replacement map from Task 1.
- Produces: revised DOCX with stable Word-compatible comment anchors.

- [ ] **Step 1: Apply minimal text replacements**

Replace broad claims such as “state of the art” with “representative methods” and state that results are competitive under the current unified protocol.

- [ ] **Step 2: Add author-facing comments**

Attach comments that identify the revised positioning and the reason for the wording boundary.

### Task 3: Validate the deliverable

**Files:**
- Read: `C:\Users\64867\Documents\rs_work\EBSFFormer-v3-positioning-tightened-commented.docx`

**Interfaces:**
- Consumes: generated DOCX package.
- Produces: confirmation that the file opens structurally, the revised passages exist, and comments are embedded.

- [ ] **Step 1: Verify DOCX XML and comments**

Inspect document XML and extract comments; require at least one comment and all intended anchors.

- [ ] **Step 2: Attempt visual rendering**

Run the provided renderer. If the environment lacks the required office renderer, report that limitation instead of claiming visual QA passed.
