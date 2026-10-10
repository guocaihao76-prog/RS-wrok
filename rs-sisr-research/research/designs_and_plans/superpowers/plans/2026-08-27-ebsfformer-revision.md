# EBSFFormer Targeted Revision Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce a commented DOCX that fixes the approved terminology, figure-caption, table-format, and prose issues while preserving all results and deferred experimental work.

**Architecture:** Copy the supplied DOCX to a new deliverable, apply only author-approved textual and table corrections, add Word comments at each substantive change, and perform structural and visual QA. No new experiments, results, references, or protocol details will be invented.

**Tech Stack:** Bundled Python, python-docx, document OOXML comment helper, Word/LibreOffice rendering when available.

## Global Constraints

- Preserve the original `D:\Deepseekharness\EBSFFormer-v2-reviewed.docx` unchanged.
- Retain all reported numerical values except approved display rounding in Table 2.
- Do not add unverified experimental details or citations.
- Add reviewer-style comments to material changes.

---

### Task 1: Create the reviewed copy and correct figure/terminology defects

**Files:**
- Create: `C:\Users\64867\Documents\rs_work\EBSFFormer-v2-reviewed-revised.docx`

- [x] Copy the source document to the deliverable path.
- [x] Correct the Figure 2 cross-reference, diagram labels, Figure 3 typo, Figure 4 GEBD label, Figure 5 caption, and the 4.5.4 heading.
- [x] Add comments describing each correction.

### Task 2: Tighten results language and normalize tables

**Files:**
- Modify: `C:\Users\64867\Documents\rs_work\EBSFFormer-v2-reviewed-revised.docx`

- [x] Replace overstrong or defensive prose only in the approved passages.
- [x] Revise the LAM caption/discussion to avoid treating a larger DI as universally better.
- [x] Normalize Table 1 labels and round Table 2 numerical display values to two decimals.
- [x] Add comments for substantive language changes.

### Task 3: Verify the DOCX

**Files:**
- Verify: `C:\Users\64867\Documents\rs_work\EBSFFormer-v2-reviewed-revised.docx`

- [x] Confirm inserted Word comments and anchors structurally.
- [ ] Render and inspect the revised DOCX when a supported renderer is available. The local renderer is unavailable because no LibreOffice executable is installed.
- [x] Report the rendering limitation without altering the source.
