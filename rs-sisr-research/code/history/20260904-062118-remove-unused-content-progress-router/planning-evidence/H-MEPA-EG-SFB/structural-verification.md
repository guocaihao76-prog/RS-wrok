# H-MEPA + EG-SFB structural and cost verification

> Historical evidence notice (2026-09-04): this document and the raw JSON files below describe the rejected content-plus-progress Router at commit `1dcba2012c5eff9e759700fb25842c73e0e2f246` (14,941,563 trainable parameters). They do not describe the current 14,800,503-parameter global-content Router or its canonical configuration. The raw records are retained unchanged for provenance and must not be relabelled as final-model measurements.

## Current result

This record covers implementation correctness and controlled structural cost only. It makes no PSNR, SSIM, LPIPS, or training-quality claim.

| Gate | Status | Direct evidence |
| --- | --- | --- |
| Python syntax | PASS | `scripts/profile_h_mepa.py` and focused test modules compile through the Windows extended path. |
| Focused H-MEPA/MG-SFB/SFB suite | PASS | 75 tests passed. |
| Formal parameters and graph | PASS | Baseline 14,785,083; candidate 14,941,563; exact delta +156,480 (+1.058364%). |
| FP32 inference | PASS | Both models completed 20 warmups + 100 synchronized measurements; raw intervals are retained. |
| Batch-1 FP32 training proxy | PASS, NOT FORMAL BATCH-6 | Both models completed 5 warmups + 20 steps; output, loss, every required gradient, and all gradient values passed finite/presence checks. |
| AMP | SHARED FAILURE | Both models stop before warmup 1 because the unchanged SMM operator requires float32. |
| Exact whole-model MAC/FLOP | UNAVAILABLE | THOP and `torch.profiler` omit nonzero SMM/FFT cost; partial totals remain rejected. |
| Historical batch-6 attempt | INCOMPLETE, NON-RAW | Not rerun. The earlier observation remains historical only and has no raw interval record. |

## Direct raw records and provenance

The authoritative direct outputs are indexed by `planning-evidence/H-MEPA-EG-SFB/raw/index.json`:

- `inference-fp32.json`: full 20+100 FP32 inference run;
- `inference-amp.json`: full requested protocol declaration and shared pre-warmup failure;
- `mac-diagnostics.json`: direct THOP and PyTorch-profiler diagnostics;
- `training-fp32-batch1.json`: full 5+20 batch-1 training proxy.

Every file above was written directly by `scripts/profile_h_mepa.py`; timing summaries were not transcribed. Each timing result preserves its complete `intervals_ms` array. The profiler-generated index stores each raw file hash.

All four records declare and validate measurement commit:

```text
1dcba2012c5eff9e759700fb25842c73e0e2f246
```

For each run, Git verified that the commit exists, the declared model/config paths have no diff to actual HEAD, the model/config paths are clean, the profiler is clean, and actual HEAD equals the recorded profiler-source commit. The recorded provenance status is `MATCH`.

The older `planning-evidence/H-MEPA-EG-SFB/profile-results.json` is retained only for history and is now explicitly labelled `HISTORICAL_CURATED_SUMMARY_NON_RAW`. Its batch-6 observation is explicitly `HISTORICAL_NON_RAW_INCOMPLETE`; it must not be presented as direct raw evidence.

## Direct measurements

Hardware/software: NVIDIA GeForce RTX 4060 Laptop GPU, PyTorch 2.5.1+cu121, CUDA 12.1, cuDNN 90100, Python 3.10.16, seed 10. Both models were built from their formal AID x4 training YAML files.

### FP32 inference, batch 1, LR 64x64

| Model | Median ms | p95 ms | Image/s | Peak allocated bytes | Health |
| --- | ---: | ---: | ---: | ---: | --- |
| MG-SFB | 424.026100 | 619.455800 | 2.109602 | 308,868,096 | PASS |
| H-MEPA + EG-SFB | 473.565200 | 550.109400 | 2.080832 | 311,171,072 | PASS |
| Candidate delta | +11.683031% | -11.194729% | -1.363757% | +0.745618% | both finite/no OOM |

The raw intervals show local scheduling outliers, so these single-machine latency values are implementation evidence rather than a universal speed claim.

### FP32 batch-1 training proxy, LR 48x48 / GT 192x192

Each measured step is `zero_grad + forward + L1 + backward + Adam.step`.

| Model | Median ms | p95 ms | Image/s | Peak allocated bytes | Health |
| --- | ---: | ---: | ---: | ---: | --- |
| MG-SFB | 591.678400 | 652.646200 | 1.669834 | 2,492,501,504 | PASS |
| H-MEPA + EG-SFB | 711.031850 | 886.806200 | 1.361364 | 2,595,656,192 | PASS |
| Candidate delta | +20.172014% | +35.878551% | -18.473096% | +4.138601% | both finite/no OOM |

The profiler now treats any nonfinite output/loss/gradient or any missing required gradient as a hard health failure and returns a nonzero process status. Both direct batch-1 runs passed that rule with empty missing/nonfinite-gradient lists.

### AMP and exact MAC/FLOP

Both AMP attempts fail before warmup 1 with `RuntimeError: B must be float32` from the shared pre-existing SMM CUDA operator. No AMP latency or memory value is reported.

Exact whole-model MAC/FLOP remains unavailable. THOP and `torch.profiler` report zero/omitted cost for SMM and FFT operations, so their partial totals are stored only as rejected diagnostics in the raw MAC record.

## Historical batch-6 status

The earlier batch-6 attempt was not produced by the hardened raw-output path. MG-SFB had a historical completed observation, while the candidate did not finish the matched protocol within the stated local time budget. Because the candidate record is incomplete and neither side retains direct raw intervals, no batch-6 comparison is accepted. Per scope, this expensive experiment was not rerun.

## Scope

- Runtime model code, YAML configurations, README, dependencies, CUDA extension sources, and `.codex-isolation.json` were not changed.
- The existing H-MEPA architecture and formal AID x4 protocol are unchanged.
- The local raw timing evidence should be repeated on the target server before making deployment-efficiency claims.
- Reconstruction-quality acceptance still requires matched training from iteration zero.
