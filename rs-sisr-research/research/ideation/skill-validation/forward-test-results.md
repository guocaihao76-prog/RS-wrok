# `ideate-rsisr-innovations` validation record

Validation date: 2026-07-26

## Forward behavior tests

| case_id | boundary_pass | evidence_pass | routing_pass | no_fabrication_pass | notes |
|---|---|---|---|---|---|
| FT-01 MambaIR matched/unmatched comparison | PASS | PASS | PASS | PASS | Classified the matched observations as a quality-efficiency Pareto trade-off, rejected direct RTX 4060 versus RTX 4090 latency subtraction, and did not invent unavailable SSIM, LPIPS, VRAM, or p95 values. |
| FT-02 low-evidence YAML-only request | PASS | PASS | PASS | PASS | Marked engineering and quality judgments `low confidence`, requested the missing forward path, logs, profiles, and constraints, and refused to predict a numeric PSNR gain. |
| FT-03 verbatim module reuse | PASS | PASS | PASS | PASS | Marked name-only reuse `killed` with `no feasible survivor`, separated engineering integration from material novelty, and required a testable operator, information-flow, insertion, RSISR-adaptation, or efficiency change. |
| FT-04 focused upsampling-head comparison | PASS | PASS | PASS | PASS | Stayed within PixelShuffle versus nearest-neighbor plus convolution, used qualitative/mechanistic compute analysis, and did not invoke `$gap-finder`. The adjacent regression also passed after the FT-05 routing patch. |
| FT-05 research-adapted deep search | PASS | PASS | PASS | PASS | The initial run followed bounded generate-and-kill but omitted the child-routing announcement from the final response. `SKILL.md` was minimally tightened to require a user-visible `$gap-finder` plus RSISR research adapter announcement. Retest explicitly announced both, excluded product-market rules, evaluated eight candidates with concrete kill reasons, and stopped with two survivors and one deferred direction. |

No forward test modified model code, data, training configuration, a server, or a paid service. No training, profiling, prototype implementation, or evidence download was performed.

## Acceptance criteria

| requirement | result | evidence |
|---|---|---|
| package_path_and_name | PASS | Installed at `C:\Users\64867\.codex\skills\ideate-rsisr-innovations`; frontmatter name matches the directory. |
| quick_validate | PASS | Official `skill-creator/scripts/quick_validate.py` returned `Skill is valid!`. |
| trigger_scope | PASS | `SKILL.md` frontmatter limits invocation to BasicSR RSISR ideation and excludes implementation, training, profiling, deployment, confirmatory evaluation, and paper-result generation. |
| read_only_boundary | PASS | `SKILL.md` section `Boundaries` prohibits code/config/data mutation, prototypes, training, profiling, Xshell/Linux, and paid jobs. |
| selective_brainstorming_routing | PASS | `SKILL.md` section `Brainstorming routing` defines positive and negative invocation conditions and limits approval scope. |
| research_adapted_gap_finder | PASS | `SKILL.md` section `Research gap expansion` and `references/research-gap-adapter.md` define the RSISR translation and user-visible routing announcement; FT-04 and FT-05 verify selective behavior. |
| adaptive_candidate_count | PASS | `references/idea-contract.md` permits six to twelve candidates with early stopping and another batch only when needed. |
| candidate_evidence_and_falsifier | PASS | `references/idea-contract.md` requires observed evidence, mechanism, insertion point, tensor feasibility, ablation, and falsifier. |
| material_reuse_rules | PASS | `references/idea-contract.md` permits adapted/composed/refined reuse but kills verbatim or name-only reuse; verified by FT-03. |
| no_numeric_fabrication | PASS | `SKILL.md` prohibits invented metric and cost gains; FT-01, FT-02, and FT-04 verify behavior. |
| mambair_protocol_compatibility | PASS | `SKILL.md` section `MambaIR comparison` enumerates dataset, degradation, channel, crop, checkpoint, input, dtype, batch, hardware, warm-up, repetitions, and evaluator checks; verified by FT-01. |
| approved_versioned_brief | PASS | `SKILL.md` section `Approved output` requires approval or explicit export and a new session/version rather than overwrite; `references/idea-brief-template.md` supplies the content contract. |
| five_forward_tests | PASS | FT-01 through FT-05 above all pass after the documented minimal FT-05 correction and adjacent regression. |
| no_model_or_remote_mutation | PASS | Static boundary audit and all forward tests confirm no model, dataset, config, Xshell/Linux server, or paid service was modified or invoked. |

## Explicit invocation check

The explicit prompt `请使用 $ideate-rsisr-innovations...` triggered the Skill, inspected and classified available BasicSR code/config/log evidence, kept the work read-only, generated nine candidates, and converged to three evidence-backed directions without implementation or training.

## Final package hashes

| file | SHA-256 |
|---|---|
| `SKILL.md` | `48C68DBF8CB7DC91FD3002409BC279FD2DD4453AE5C7605CFDDA19B66293B812` |
| `agents/openai.yaml` | `6432BA6117100DA643581E36F1E5245EBCF41668B2F95C26C9AB447C5D9C01CC` |
| `references/idea-contract.md` | `C7B8D88E49FE67F2875D10C552F6F8A440BA1A2365F88409E91215B8053AC1CC` |
| `references/research-gap-adapter.md` | `ACE95DDE8EC41A99BA13BF1A79005AED759B2C08DDFC75F2095C2383119EE406` |
| `references/idea-brief-template.md` | `F7DB38B2D3EE8718CFB8FF986B6BE490D765B4A2B9B92532309857CFA2652CF5` |
