# Server Training Handoff Extension Design

## Goal

Extend `isolate-major-changes` with a mandatory, read-only server-training handoff stage. Before declaring a modified model ready for server training, Codex must generate an exact upload/delete checklist from the isolation baseline commit to the current `HEAD` and must detect uncommitted files that could otherwise be omitted.

## Trigger and boundary

Run the stage after major code work when the user is preparing to upload, synchronize, train, evaluate, or deploy on a server. Do not upload files, contact a server, delete server files, or infer that synchronization succeeded.

## Deterministic analyzer

Add `scripts/create_server_handoff.py` with this interface:

```text
python scripts/create_server_handoff.py --project <project-path> [--baseline <commit>]
```

Resolve the Git root and current `HEAD`. When `--baseline` is omitted, read `base_commit` from the nearest `.codex-isolation.json` between the project directory and Git root. Validate both commits and restrict the diff to the supplied project subtree.

Use `git diff --name-status --no-renames -z <baseline>..<HEAD>` so additions, modifications, and deletions are unambiguous. Inspect staged, unstaged, and untracked project files with porcelain status. Generate the report even when dirty, but set status to `BLOCKED`, list every uncommitted path, and forbid a final ready claim. Treat the exact `.codex-isolation.json` file as an inspected, non-blocking local-only artifact because every valid isolated worktree contains it.

## Classification

- `必须上传`: added or modified runtime code, training configuration, dependency/build files, and other project files not covered below.
- `建议上传`: tests, test/evaluation configurations, and verification utilities.
- `本地专用`: design documents, project notes, Git metadata helpers, and `.codex-isolation.json`.
- `服务器需删除`: every path deleted between baseline and `HEAD`. This is advisory only; never perform deletion automatically.

Every entry includes change status and a project-relative server path. Report the baseline commit, current commit, branch, project path, dependency/build changes, detected training configurations, and one `python basicsr/train.py -opt ... --launcher pytorch` command per changed training YAML.

## Output and safety

Print Markdown to stdout. Exit `0` only for a clean `READY` report and exit `2` for a dirty `BLOCKED` report. Fail nonzero for invalid paths, missing manifests, non-Git projects, or invalid commits.

Never modify the project, Git index, server, or isolation manifest. Never convert a blocked report into ready by staging, committing, stashing, resetting, or discarding files automatically.

## Skill workflow

Add a mandatory `Server training handoff` section to `SKILL.md`. Require Codex to run the analyzer, reproduce its four categories in the final response, distinguish required and optional uploads, give training commands and commit information, and explicitly state whether dependencies or native extensions changed.

## Validation

Use temporary Git repositories to test classification, project-relative paths, deleted files, training commands, dependency detection, manifest baseline discovery, dirty-state blocking, and CLI exit codes. Run Skill Creator validation after tests. Forward-test with the existing EFMSRv2 SFB worktree without uploading anything.
