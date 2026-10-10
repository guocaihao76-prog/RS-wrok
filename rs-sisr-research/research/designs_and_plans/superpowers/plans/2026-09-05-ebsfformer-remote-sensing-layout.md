# EBSFFormer Remote Sensing Layout Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce a separately compilable Remote Sensing (MDPI) LaTeX submission-layout version of the verified EBSFFormer manuscript without changing its scientific content, figures, or reported results.

**Architecture:** Preserve the current manuscript source as the single content authority. Create a Remote Sensing main file that uses the MDPI class, adapts the existing section, figure, table, equation, and manual-reference environments to the single-column MDPI layout, and retains shared figure assets by relative path.

**Tech Stack:** LaTeX, MDPI class/template assets, MiKTeX pdflatex, latexmk, Poppler.

## Global Constraints

- Preserve the current English prose, equations, citations, tables, numerical values, and figure files.
- Do not alter or regenerate any figure asset.
- Do not invent author affiliation, email, funding, data-availability location, author-contribution roles, or competing-interest information.
- Use the current official Remote Sensing author instructions and MDPI LaTeX guidance as the formatting basis.
- Generate a separate PDF so the IEEE/JSTARS source and output remain intact.

---

### Task 1: Acquire and inspect an MDPI-compatible template bundle

**Files:**
- Create: `RemoteSensing_MDPI_template/`

**Interfaces:**
- Consumes: the official MDPI LaTeX template source files.
- Produces: a local `mdpi.cls` and required companion definitions usable by pdflatex.

- [ ] **Step 1: Obtain the class and template assets**

Download the MDPI class bundle into `RemoteSensing_MDPI_template/` and verify that `mdpi.cls` and the journal-name definitions are present.

- [ ] **Step 2: Inspect template metadata commands**

Run:

```powershell
rg -n "\\Title|\\Author|\\address|\\abstract|\\keyword|\\journalname" RemoteSensing_MDPI_template
```

Expected: the MDPI title, author, abstract, keyword, and journal-selection interfaces are identified before manuscript conversion.

### Task 2: Create the Remote Sensing manuscript source

**Files:**
- Create: `EBSFFormer_RemoteSensing.tex`
- Modify: `EBSFFormer_JSTARS_references.tex` only if the MDPI class requires an environment compatibility adjustment.

**Interfaces:**
- Consumes: `EBSFFormer_JSTARS_English.tex`, `EBSFFormer_JSTARS_references.tex`, and `EBSFFormer_JSTARS_figures/`.
- Produces: a standalone, single-column MDPI source retaining the same manuscript content.

- [ ] **Step 1: Copy the current verified body into an MDPI document skeleton**

Replace IEEEtran preamble and title commands with MDPI class metadata. Keep the title and current author name unchanged in substance. Retain the abstract, keyword terms, all sections, equations, tables, captions, references, and shared figure paths.

- [ ] **Step 2: Adapt IEEE-only commands**

Replace `IEEEkeywords` with the MDPI keyword interface, remove IEEE float-tuning directives, and convert `figure*`/`table*` environments to MDPI-compatible single-column equivalents where needed. Retain labels and citations unchanged.

- [ ] **Step 3: Preserve unavailable submission metadata without fabrication**

Leave affiliation, email, author contributions, funding, data availability, acknowledgments, and competing-interest declarations as visible author-completion placeholders or documented omissions rather than inventing them.

### Task 3: Compile and visually validate the MDPI layout

**Files:**
- Create: `EBSFFormer_RemoteSensing.pdf`
- Create: `tmp/remote_sensing_qa/`

**Interfaces:**
- Consumes: `EBSFFormer_RemoteSensing.tex` and template assets.
- Produces: a non-empty PDF with resolved citations and references.

- [ ] **Step 1: Compile using the template-supported engine**

Run:

```powershell
latexmk -pdf -interaction=nonstopmode -halt-on-error EBSFFormer_RemoteSensing.tex
```

Expected: exit code 0 and a generated `EBSFFormer_RemoteSensing.pdf`.

- [ ] **Step 2: Validate LaTeX diagnostics**

Run:

```powershell
Select-String -Path EBSFFormer_RemoteSensing.log -Pattern 'LaTeX Error|Undefined control sequence|Citation.*undefined|Reference.*undefined|Overfull \\hbox'
```

Expected: zero errors, undefined citations, undefined references, and overfull boxes.

- [ ] **Step 3: Render representative pages and inspect layout**

Run:

```powershell
pdftoppm -f 1 -l 3 -png -r 140 EBSFFormer_RemoteSensing.pdf tmp/remote_sensing_qa/page
```

Inspect the title page, a method page containing equations and figures, and pages containing the larger tables for clipped text, unreadable tables, broken references, or float gaps.

### Task 4: Record submission-format status

**Files:**
- Create: `RemoteSensing_submission_checklist.md`

**Interfaces:**
- Consumes: the current Remote Sensing instructions and generated PDF.
- Produces: a concise checklist separating completed layout items from author-supplied submission metadata.

- [ ] **Step 1: Record verified layout requirements**

Include the use of the MDPI LaTeX layout, shared figure source inclusion, embedded tables/captions, and resolved citations.

- [ ] **Step 2: Record author-completion items**

List author affiliation/email, author contributions, funding, data availability, acknowledgments, conflicts of interest, cover letter statements, and the mandatory Highlights section as items requiring author confirmation rather than generated facts.

## Self-Review

- [ ] The source text, equations, quantitative results, citations, and figures match the verified IEEE version.
- [ ] The Remote Sensing manuscript is independently compilable with the included template assets.
- [ ] No personal, institutional, funding, or availability information was invented.
- [ ] The final PDF has been visually inspected after the last compilation.
