# Isolate Major Changes Version README Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Require every completed isolated code version to maintain a validated, human-readable version block at the top of its root `README.md` before server handoff.

**Architecture:** A standard-library validator reuses `create_server_handoff.build_handoff` to resolve Git provenance and changed paths, then validates one managed README block, nine required headings, documented commits, branch, clean implementation state, and exact changed-path coverage. `SKILL.md` makes the README stage mandatory between implementation verification and server handoff.

**Tech Stack:** Python 3.10 standard library, Git, `unittest`, Markdown, Codex Skill metadata.

## Global Constraints

- Modify only `C:\Users\64867\.codex\skills\isolate-major-changes`, this plan document, and the latest approved EFMSRv2 Spatial-MoE worktree README used for forward validation.
- Preserve all project README content outside `<!-- CODEX_VERSION_README:START -->` and `<!-- CODEX_VERSION_README:END -->`.
- Keep the validator read-only and never stage, commit, upload, delete, or connect to a server from the script.
- Require code/config/test changes to be committed before README documentation.
- Keep `.codex-isolation.json` local-only and non-blocking.
- Do not modify the completed first-stage SFB worktree during forward validation.

---

### Task 1: Add failing validator tests

**Files:**
- Create: `C:\Users\64867\.codex\skills\isolate-major-changes\scripts\test_validate_version_readme.py`

**Interfaces:**
- Consumes: future `validate_version_readme(project, baseline=None, readme="README.md") -> dict[str, object]` and CLI.
- Produces: temporary-Git contracts for markers, headings, provenance, dirty-state handling, path coverage, and exit codes.

- [ ] Create a temporary `main` repository with an upstream README, runtime source, training config, test, and a later-deleted file.
- [ ] Commit a baseline, then commit modified source, a new train config, a new test, and deletion of the obsolete runtime file.
- [ ] Add `.codex-isolation.json` with the baseline commit and an uncommitted managed README block documenting every changed path.
- [ ] Assert the complete block validates while the uncommitted README and isolation manifest remain non-blocking.
- [ ] Assert missing headings, missing changed paths, incorrect branch, incorrect baseline, invalid/non-ancestor implementation commits, duplicate markers, reversed markers, and uncommitted runtime files fail with explicit errors.
- [ ] Assert CLI returns `0` with `status: VALID` and `2` with `status: INVALID`, both as one JSON object.
- [ ] Run the test and require import failure before implementation.

### Task 2: Implement the read-only validator

**Files:**
- Create: `C:\Users\64867\.codex\skills\isolate-major-changes\scripts\validate_version_readme.py`
- Test: `C:\Users\64867\.codex\skills\isolate-major-changes\scripts\test_validate_version_readme.py`

**Interfaces:**
- Produces: `validate_version_readme`, `build_parser`, and `main`.
- Reuses: `create_server_handoff.build_handoff`, `HandoffError`, and Git provenance from its report.

- [ ] Require exactly one ordered marker pair and extract only the managed block.
- [ ] Require all nine exact level-two headings.
- [ ] Parse `分支`, `隔离基线`, and `实现提交` from backtick-valued list fields.
- [ ] Require the documented branch and baseline to match the handoff report.
- [ ] Resolve the implementation commit and require it to be an ancestor of current `HEAD`.
- [ ] Collect every path from `必须上传`, `建议上传`, and `服务器需删除`; require each exact backtick path inside the block.
- [ ] Ignore root README and `.codex-isolation.json` as dirty blockers, but reject every other uncommitted runtime/config/test path.
- [ ] Emit deterministic JSON and exit `0` for valid, `2` for invalid content, and `3` for project/Git analyzer errors.
- [ ] Run validator tests plus existing isolation and handoff tests.

### Task 3: Make Version README a mandatory Skill stage

**Files:**
- Modify: `C:\Users\64867\.codex\skills\isolate-major-changes\SKILL.md`
- Modify: `C:\Users\64867\.codex\skills\isolate-major-changes\agents\openai.yaml`

**Interfaces:**
- Consumes: validator CLI contract.
- Produces: mandatory sequence `implementation commit -> README update -> validate -> README commit -> validate -> server handoff`.

- [ ] Extend frontmatter triggers to version documentation and code-version completion.
- [ ] Add the managed markers, nine headings, semantic code-reading requirement, exact validator command, preservation rule, and failure behavior.
- [ ] Require final user responses to link the root README as well as list server upload/delete files.
- [ ] Update server handoff instructions so README validation is a prerequisite.
- [ ] Regenerate `agents/openai.yaml` with Skill Creator's generator and a default prompt mentioning isolation, version README, and read-only server handoff.

### Task 4: Forward-test on the latest EFMSRv2 combined version

**Files:**
- Modify: `C:\Users\64867\Documents\GitHub\RS-wrok\research\EFMSR-codeandpaper\EFMSR-main (1)\EFMSR-main-worktrees\20260729-030016-sfb-spatial-moe-last3-aid-x4\README.md`

**Interfaces:**
- Consumes: architecture/config/test evidence and commit `b46d72bed32579ed249b549cba71ead4f9d9cf91`.
- Produces: a Chinese top-level version block that explains the SFB + last-three Spatial-MoE version without altering upstream README content below the end marker.

- [ ] Read the architecture entry, SFB/router modules, train/test configs, tests, Git diff, handoff report, and existing README.
- [ ] Insert all nine required sections and every required/recommended/server-delete project-relative path.
- [ ] State 30 MEPA, six SFB tails, 18 routed MEPAs, `none|last3|all`, C/8 four-scale routing, zero-initialized alpha, 114,516 incremental parameters, AID x4 420k L1-only, verification results, known historical test limitation, and rollback branch.
- [ ] Run the validator before committing; require `VALID`.
- [ ] Commit only `README.md`, rerun the validator, and require `VALID` with the documented implementation commit as an ancestor.
- [ ] Regenerate the server handoff and require `READY`; do not upload.

### Task 5: Final Skill validation

**Files:**
- Verify all files under `C:\Users\64867\.codex\skills\isolate-major-changes`.

**Interfaces:**
- Produces: passing unit tests, compiled scripts, valid Skill metadata, and a real validated version README.

- [ ] Compile all Skill scripts and tests.
- [ ] Run `test_create_isolated_workspace.py`, `test_create_server_handoff.py`, and `test_validate_version_readme.py`.
- [ ] Run Skill Creator `quick_validate.py`.
- [ ] Scan Skill files for placeholders and encoding corruption.
- [ ] Report the modified Skill files, updated project README, latest project commit, validator result, and read-only server handoff.
