# Isolate Major Changes Skill Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Install a user-level Codex Skill that creates a safe Git worktree or non-Git version copy before any major project mutation.

**Architecture:** Keep decision guidance in `SKILL.md` and put all filesystem and Git mutations in one standard-library Python script. The script performs a complete no-write preflight before creation, returns machine-readable JSON, and refuses dirty Git state without staging, committing, stashing, or deleting anything.

**Tech Stack:** Python 3.10 standard library, Git 2.45+, `unittest`, Codex Skill metadata.

## Global Constraints

- Install only under `C:\Users\64867\.codex\skills\isolate-major-changes`.
- Git branches use `codex/<YYYYMMDD-HHMMSS>-<task-slug>`.
- Git worktrees use sibling `<repository-name>-worktrees/<YYYYMMDD-HHMMSS>-<task-slug>` directories.
- Non-Git copies use sibling `<project-name>-versions/<YYYYMMDD-HHMMSS>-<task-slug>` directories.
- Dirty Git state is a hard refusal; never stage, commit, stash, reset, discard, or copy it automatically.
- Never merge, remove a worktree, delete a branch, or delete a completed copy automatically.
- Use only the Python standard library in the deterministic script and its tests.

---

### Task 1: Initialize the Skill skeleton

**Files:**
- Create: `C:\Users\64867\.codex\skills\isolate-major-changes\SKILL.md`
- Create: `C:\Users\64867\.codex\skills\isolate-major-changes\agents\openai.yaml`
- Create: `C:\Users\64867\.codex\skills\isolate-major-changes\scripts\`

**Interfaces:**
- Consumes: Skill Creator `scripts/init_skill.py`.
- Produces: a discoverable Skill directory with UI metadata and no example assets.

- [ ] **Step 1: Run the official initializer.**

```powershell
python C:\Users\64867\.codex\skills\.system\skill-creator\scripts\init_skill.py isolate-major-changes --path C:\Users\64867\.codex\skills --resources scripts --interface "display_name=Isolate Major Changes" --interface "short_description=Create a safe worktree or copy before major changes" --interface "default_prompt=Use `$isolate-major-changes to create a safe isolated workspace before modifying this project."
```

- [ ] **Step 2: Verify only the required skeleton paths exist.**

```powershell
Get-ChildItem -LiteralPath C:\Users\64867\.codex\skills\isolate-major-changes -Recurse
```

Expected: `SKILL.md`, `agents/openai.yaml`, and `scripts/`; no examples, references, assets, or auxiliary README files.

### Task 2: Specify behavior with isolated tests

**Files:**
- Create: `C:\Users\64867\.codex\skills\isolate-major-changes\scripts\test_create_isolated_workspace.py`
- Test: `C:\Users\64867\.codex\skills\isolate-major-changes\scripts\test_create_isolated_workspace.py`

**Interfaces:**
- Consumes: `create_isolated_workspace(source: Path, task: str, dry_run: bool = False, timestamp: str | None = None) -> dict[str, object]`, `slugify(task: str) -> str`, and `IsolationError`.
- Produces: regression coverage for safe Git worktrees, dirty-state refusal, non-Git copies, dry runs, collisions, disk checks, manifests, and slugs.

- [ ] **Step 1: Write `unittest` fixtures that create disposable Git repositories.**

```python
def init_repo(path: Path) -> None:
    run_git(path, "init")
    run_git(path, "config", "user.email", "test@example.com")
    run_git(path, "config", "user.name", "Skill Test")
    (path / "model.py").write_text("VALUE = 1\n", encoding="utf-8")
    run_git(path, "add", "model.py")
    run_git(path, "commit", "-m", "initial")
```

- [ ] **Step 2: Add tests for clean Git creation and dry-run behavior.**

Assert `strategy == "git-worktree"`, the branch starts with `codex/`, the returned `project_path` exists only outside dry-run mode, and `.codex-isolation.json` contains the base commit and rollback argument arrays.

- [ ] **Step 3: Add separate dirty tracked and untracked refusal tests.**

Assert `IsolationError` includes the exact porcelain status line and that neither the sibling worktree parent nor a new branch was created.

- [ ] **Step 4: Add non-Git copy, target-collision, insufficient-space, and slug tests.**

Patch `shutil.disk_usage` only inside the insufficient-space test. Assert Chinese-only task text produces `task-<8 hex digits>` and mixed text produces a lowercase ASCII slug.

- [ ] **Step 5: Run the tests and verify the missing module fails.**

```powershell
python -m unittest C:\Users\64867\.codex\skills\isolate-major-changes\scripts\test_create_isolated_workspace.py -v
```

Expected: FAIL because `create_isolated_workspace.py` has not been implemented.

### Task 3: Implement deterministic isolation

**Files:**
- Create: `C:\Users\64867\.codex\skills\isolate-major-changes\scripts\create_isolated_workspace.py`
- Test: `C:\Users\64867\.codex\skills\isolate-major-changes\scripts\test_create_isolated_workspace.py`

**Interfaces:**
- Consumes: `--source`, `--task`, optional `--dry-run`.
- Produces: stdout JSON with `status`, `strategy`, `source_path`, `workspace_path`, `project_path`, `task_slug`, `created_at_utc`, Git identifiers when applicable, and rollback instructions.

- [ ] **Step 1: Implement `slugify`, command execution, path containment, source sizing, and manifest helpers.**

```python
class IsolationError(RuntimeError):
    pass

def slugify(task: str) -> str:
    normalized = unicodedata.normalize("NFKD", task).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-z0-9]+", "-", normalized.lower()).strip("-")[:48].rstrip("-")
    return slug or f"task-{hashlib.sha256(task.encode('utf-8')).hexdigest()[:8]}"
```

- [ ] **Step 2: Implement clean-Git preflight and creation.**

Resolve the repository root, reject detached or missing `HEAD`, reject any `git status --porcelain=v1 --untracked-files=all` output, reject branch or target collisions, then run:

```python
["git", "-C", str(repo_root), "worktree", "add", "-b", branch, str(target), base_commit]
```

For a nested source path, return `project_path = target / source.relative_to(repo_root)`.

- [ ] **Step 3: Implement non-Git copy preflight and creation.**

Measure regular-file bytes without following symlinks, require `free >= ceil(source_size * 1.2)`, call `shutil.copytree(source, target, symlinks=True)`, and remove only a partial target created by the current failed copy attempt.

- [ ] **Step 4: Write the manifest and CLI.**

Write UTF-8 JSON with `indent=2`, print exactly one JSON object on success, print concise failures to stderr, and return exit code `2` for `IsolationError`.

- [ ] **Step 5: Run the complete script test suite.**

```powershell
python -m unittest C:\Users\64867\.codex\skills\isolate-major-changes\scripts\test_create_isolated_workspace.py -v
```

Expected: all tests PASS and all created repositories remain inside temporary test directories.

### Task 4: Replace template guidance and validate the Skill

**Files:**
- Modify: `C:\Users\64867\.codex\skills\isolate-major-changes\SKILL.md`
- Verify: `C:\Users\64867\.codex\skills\isolate-major-changes\agents\openai.yaml`
- Verify: `C:\Users\64867\.codex\skills\isolate-major-changes\scripts\create_isolated_workspace.py`
- Verify: `C:\Users\64867\.codex\skills\isolate-major-changes\scripts\test_create_isolated_workspace.py`

**Interfaces:**
- Consumes: the validated script JSON contract.
- Produces: concise trigger metadata, a hard pre-mutation gate, exact invocation instructions, and user-facing rollback reporting.

- [ ] **Step 1: Replace `SKILL.md` with final frontmatter and workflow.**

The frontmatter contains only `name` and a description that triggers on major model/code changes, refactors, dependency upgrades, safe versioning, rollback preparation, worktrees, and requests to avoid modifying the original folder.

- [ ] **Step 2: Require a dry-run followed by actual creation.**

The body must require Codex to stop on refusal, use `project_path` as every subsequent mutation's working directory, and never claim rollback or cleanup occurred without verifying it.

- [ ] **Step 3: Compile and rerun tests.**

```powershell
python -m py_compile C:\Users\64867\.codex\skills\isolate-major-changes\scripts\create_isolated_workspace.py C:\Users\64867\.codex\skills\isolate-major-changes\scripts\test_create_isolated_workspace.py
python -m unittest C:\Users\64867\.codex\skills\isolate-major-changes\scripts\test_create_isolated_workspace.py -v
```

Expected: compilation exit code `0`; all tests PASS.

- [ ] **Step 4: Run Skill Creator validation and template-marker scan.**

```powershell
python C:\Users\64867\.codex\skills\.system\skill-creator\scripts\quick_validate.py C:\Users\64867\.codex\skills\isolate-major-changes
rg -n "TB[D]|TO[D]O|PLACEHOLD[E]R" C:\Users\64867\.codex\skills\isolate-major-changes
```

Expected: `Skill is valid!`; template-marker scan returns no matches.

- [ ] **Step 5: Report installation and limitations.**

Report the installed Skill path, test count, validation result, exact trigger example, and that the current dirty `RS-wrok` repository would be refused until its existing changes are intentionally preserved by the user.
