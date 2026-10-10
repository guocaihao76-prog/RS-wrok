# Isolate Major Changes Skill Design

## Goal

Create a user-level Codex Skill named `isolate-major-changes` that prevents major model or project changes from being made directly in the current project directory. The Skill must create an isolated workspace first, preserve the source workspace, and provide an explicit recovery path.

## Trigger boundary

Trigger automatically before model-architecture changes, cross-file feature work, dependency upgrades, broad refactors, migrations, or high-risk fixes. Do not trigger for read-only analysis, test execution, documentation-only edits, or a clearly local low-risk correction.

When the boundary is uncertain, classify the task as major if failure could leave multiple project files or the runtime contract inconsistent.

## Isolation strategies

### Git repository

Use a Git worktree and a new branch when the source repository is clean.

- Branch: `codex/<YYYYMMDD-HHMMSS>-<task-slug>`
- Worktree parent: a sibling directory named `<repository-name>-worktrees`
- Worktree directory: `<YYYYMMDD-HHMMSS>-<task-slug>`
- Base: the source worktree's current `HEAD`

Do not automatically stage, commit, stash, discard, or copy dirty Git state. If tracked modifications, staged changes, or untracked files exist, stop before creating anything and report the exact files that block isolation.

### Non-Git project

Create a sibling parent directory named `<project-name>-versions` and copy the project to `<YYYYMMDD-HHMMSS>-<task-slug>`. Preserve symlinks. Refuse the copy when the target exists or available space is less than 120% of the measured source size.

## Workflow

1. Resolve the source path to an absolute directory.
2. Generate a sanitized lowercase task slug containing letters, digits, and hyphens.
3. Run a no-write preflight that reports the selected strategy, source, target, branch, Git state, and space check.
4. Stop on dirty Git state, path collision, invalid source, detached `HEAD`, missing `HEAD`, insufficient disk space, or a failed Git command.
5. Create the worktree or project copy only after preflight passes.
6. Write `.codex-isolation.json` in the isolated directory with schema version, strategy, source path, isolated path, UTC creation time, task slug, base commit and branch when applicable, and rollback instructions.
7. Return the isolated directory and require all subsequent mutations to use it as the working directory.
8. Never merge, delete a branch, remove a worktree, or delete a copied version automatically.

## Deterministic script

Provide `scripts/create_isolated_workspace.py` using only the Python standard library.

Command interface:

```text
python scripts/create_isolated_workspace.py \
  --source <absolute-or-relative-project-path> \
  --task <human-readable-task-name> \
  [--dry-run]
```

On success, print one JSON object to stdout and exit `0`. On a safety refusal or operational failure, print a concise message to stderr, create no partial target, and exit nonzero. If a Git worktree command creates a target but manifest creation fails, retain the worktree and report the exact manual inspection and cleanup commands rather than deleting it automatically.

## Skill instructions

`SKILL.md` must establish isolation as a hard gate: after the Skill triggers, no project mutation may occur until the script succeeds. It must tell Codex to inspect the returned JSON, switch every subsequent tool call to the isolated path, preserve unrelated changes, and report the source, branch, base commit, isolated path, and rollback procedure to the user.

The Skill must not describe unverified recovery as completed. Rollback means returning to the untouched source directory; removing the isolated worktree or branch requires a separate explicit user request.

## UI metadata

- Display name: `Isolate Major Changes`
- Short description: `Create a safe worktree or copy before major code changes`
- Default prompt: `Use $isolate-major-changes to create a safe isolated workspace before modifying this project.`

## Validation

Automated tests must use temporary directories and cover:

1. Clean Git repository creates a sibling worktree, `codex/` branch, and valid manifest.
2. Dirty tracked state refuses without creating a target.
3. Untracked files refuse without creating a target.
4. Dry run reports the intended worktree without creating a branch or directory.
5. Non-Git source creates a sibling version copy and manifest.
6. Existing target and insufficient-space decisions refuse safely.
7. Task text is converted to a safe non-empty slug.

Run the Skill Creator `quick_validate.py` after the script tests. No test may modify an existing user repository.

## Installation

Install to `C:\Users\64867\.codex\skills\isolate-major-changes`. Include only `SKILL.md`, `agents/openai.yaml`, the deterministic creation script, and its automated test file.
