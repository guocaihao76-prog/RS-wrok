# Isolate Major Changes Version README Design

## Goal

Extend `isolate-major-changes` so every isolated code version explains itself from the project-root `README.md`. After material code changes are implemented and verified, Codex must document the previous architecture, the current architecture, exact changed files, experiment entry points, verification evidence, server synchronization, limitations, and rollback before declaring the version complete or ready for server training.

## Placement and preservation

Use the existing project-root `README.md`. If it does not exist, create it. Insert or replace one managed block at the top:

```markdown
<!-- CODEX_VERSION_README:START -->

# 当前版本说明

...

<!-- CODEX_VERSION_README:END -->
```

Preserve every byte outside the managed markers except unavoidable newline normalization caused by the edit tool. Never overwrite the upstream project documentation or append multiple version blocks. The managed block is Chinese by default; code symbols, configuration keys, commands, and paths remain in their original English form.

## Mandatory content

The managed block contains these exact level-two headings:

1. `## 版本概览`
2. `## 原有结构`
3. `## 本次修改`
4. `## 当前结构`
5. `## 关键文件`
6. `## 训练与测试`
7. `## 验证结果`
8. `## 服务器交接`
9. `## 已知限制与回退`

`版本概览` records the branch, isolation baseline commit, and documented implementation commit. The implementation commit is the clean code/config/test commit immediately before the README update; after the README is committed, it remains a valid ancestor of `HEAD`.

`原有结构` and `当前结构` must come from reading the actual architecture entry, configuration path, and forward/data flow. A copied generic description or a changed-file list alone is invalid. Explain module counts, residual/data-flow positions, enabled/disabled variants, and the experiment configuration when those facts are relevant.

`关键文件` lists every added, modified, or deleted runtime file, training/evaluation configuration, and test using an exact project-relative path in backticks. Include the role and material symbols changed. Documentation and local metadata may be summarized rather than listed individually.

`训练与测试` records the formal configuration paths and launch commands. `验证结果` distinguishes passing, failing, skipped, and pre-existing failures. `服务器交接` summarizes required upload, recommended upload, local-only, server-delete, and dependency changes without claiming upload occurred. `已知限制与回退` records unmeasured claims, open risks, the preserved previous version, and rollback provenance.

## Mandatory workflow

Run this stage after code/config/test implementation and local verification, and before the final server handoff:

1. Commit the material implementation so there is one stable implementation commit to document.
2. Read the isolation manifest, architecture entry, relevant configs, tests, verification output, and baseline-to-implementation diff.
3. Update the managed README block with `apply_patch`; preserve all upstream README content outside the markers.
4. Run the bundled README validator. It checks markers, headings, Git provenance, and coverage of every required/recommended/server-delete path.
5. Commit `README.md` separately so documentation history is visible.
6. Run the validator again; the documented implementation commit must remain an ancestor of the README commit.
7. Generate the existing read-only server handoff. The handoff remains the source of truth for upload/delete paths, while README provides human-readable version understanding.

Do not auto-upload, auto-delete, or connect to a server. A README validation failure blocks version completion and server-readiness claims but does not authorize staging, stashing, resetting, or discarding user work.

## Deterministic validator

Add `scripts/validate_version_readme.py` with:

```text
python scripts/validate_version_readme.py --project <project-path> [--baseline <commit>] [--readme README.md]
```

The validator is read-only and uses the same baseline discovery as `create_server_handoff.py`. It must:

- require a Git project and valid baseline;
- require exactly one start marker and one end marker in order;
- require all nine headings inside the managed block;
- parse full 40-character baseline and implementation commit fields;
- require the documented baseline to equal the resolved isolation baseline;
- require the implementation commit to exist and be an ancestor of current `HEAD`;
- require the documented branch to equal the current branch;
- call the existing handoff analyzer and require every path in `必须上传`, `建议上传`, and `服务器需删除` to appear in backticks inside the managed block, excluding the root README itself;
- print a compact JSON result with `status`, provenance, covered paths, and errors;
- exit `0` for valid and `2` for invalid README content without changing files.

The validator does not judge prose quality. `SKILL.md` retains the semantic requirement that Codex read and accurately explain the code rather than mechanically filling headings.

## Skill integration

Update the Skill description so it triggers for isolated code versions, version documentation, and server handoff. Add a mandatory `Version README` stage before `Mandatory server training handoff`. The final user response after a code version is completed must link the root README and separately list code changes and server paths.

Regenerate `agents/openai.yaml` so the default prompt mentions isolation, version README, and read-only server handoff.

## Tests and forward validation

Use temporary Git repositories to cover:

- a complete managed block with source/config/test changes passes;
- a missing required heading fails;
- an uncovered changed runtime/config/test path fails;
- a mismatched baseline or branch fails;
- a non-ancestor or invalid implementation commit fails;
- duplicate or reversed markers fail;
- CLI exit codes and JSON output are deterministic;
- the existing isolation and server-handoff tests continue to pass.

Forward-test the validator on the latest EFMSRv2 SFB + Spatial-MoE worktree after updating its project-root README. Do not modify the completed first-stage SFB worktree unless the user separately requests historical backfilling.
