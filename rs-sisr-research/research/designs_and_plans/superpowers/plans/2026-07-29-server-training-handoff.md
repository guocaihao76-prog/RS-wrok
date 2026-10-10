# Server Training Handoff Extension Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a deterministic server-training upload/delete manifest to `isolate-major-changes` and require it before server training handoff.

**Architecture:** A standard-library Python script computes a project-scoped Git diff from the isolation baseline to `HEAD`, classifies files, discovers train configs, and blocks readiness on dirty state. `SKILL.md` invokes the script and presents its output without performing upload or deletion.

**Tech Stack:** Python 3.10 standard library, Git, `unittest`, Codex Skill metadata.

## Global Constraints

- Modify only `C:\Users\64867\.codex\skills\isolate-major-changes` plus this design/plan documentation.
- Use Git state read-only; never stage, commit, stash, reset, discard, upload, or delete through the analyzer.
- Print project-relative server paths.
- Exit `2` when uncommitted files make the handoff incomplete.
- Preserve existing isolation creation behavior and tests.

---

### Task 1: Add failing analyzer tests

**Files:**
- Create: `C:\Users\64867\.codex\skills\isolate-major-changes\scripts\test_create_server_handoff.py`

**Interfaces:**
- Consumes: future `build_handoff(project: Path, baseline: str | None = None) -> dict[str, object]` and `render_markdown(report) -> str`.
- Produces: temporary-repository tests for all classifications, manifest discovery, dirty blocking, training commands, dependency changes, and CLI return codes.

- [ ] Create an initial commit containing runtime code, test config, test file, documentation, dependency file, and a file later deleted.
- [ ] Create a second commit that modifies runtime code, adds train/test configs and tests, updates requirements, adds docs, and deletes the obsolete file.
- [ ] Assert the four exact categories and project-relative paths.
- [ ] Add untracked and modified files; assert `status == "BLOCKED"` and exact porcelain entries, while `.codex-isolation.json` remains non-blocking and local-only.
- [ ] Run tests and confirm import failure before the analyzer exists.

### Task 2: Implement the read-only analyzer

**Files:**
- Create: `C:\Users\64867\.codex\skills\isolate-major-changes\scripts\create_server_handoff.py`
- Test: `C:\Users\64867\.codex\skills\isolate-major-changes\scripts\test_create_server_handoff.py`

**Interfaces:**
- Produces: `build_handoff`, `render_markdown`, and a CLI accepting `--project` and optional `--baseline`.

- [ ] Resolve and validate project, Git root, branch, `HEAD`, and baseline.
- [ ] Discover `base_commit` from `.codex-isolation.json` when the option is omitted.
- [ ] Parse NUL-delimited `git diff --name-status --no-renames` output for the project subtree.
- [ ] Classify added/modified files and place every deleted file in `服务器需删除`.
- [ ] Detect dependency/build files and changed `options/train/*.yml|yaml` files.
- [ ] Render commits, categories, training commands, dependencies, and uncommitted blockers as Markdown.
- [ ] Return CLI code `0` for `READY`, `2` for `BLOCKED`, and nonzero for analyzer errors.
- [ ] Run all analyzer and existing isolation-script tests.

### Task 3: Update Skill instructions and metadata

**Files:**
- Modify: `C:\Users\64867\.codex\skills\isolate-major-changes\SKILL.md`
- Modify: `C:\Users\64867\.codex\skills\isolate-major-changes\agents\openai.yaml`

**Interfaces:**
- Consumes: analyzer Markdown contract.
- Produces: a mandatory server handoff stage with no automatic external action.

- [ ] Extend the frontmatter trigger to server upload, training, evaluation, deployment, and code synchronization requests.
- [ ] Add the exact analyzer command and require all four categories in the final user response.
- [ ] Require commit, dependency, train config, command, and dirty-state reporting.
- [ ] Regenerate UI metadata with `generate_openai_yaml.py` using the updated Skill semantics.

### Task 4: Validate and forward-test

**Files:**
- Verify all Skill files.

**Interfaces:**
- Produces: passing tests, valid Skill metadata, and a real EFMSRv2 SFB server handoff report.

- [ ] Compile both Skill scripts and tests.
- [ ] Run both unittest files and require all tests to pass.
- [ ] Run `quick_validate.py` with the existing Python 3.10 environment.
- [ ] Scan for template markers and ensure no auxiliary documentation was added inside the Skill.
- [ ] Run the analyzer against the EFMSRv2 SFB worktree and verify it reports the implementation commit, four upload categories, two training commands, no dependency changes, and the untracked isolation manifest as a non-blocking local-only file.
