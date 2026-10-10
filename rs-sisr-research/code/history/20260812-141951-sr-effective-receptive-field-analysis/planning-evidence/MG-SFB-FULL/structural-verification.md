# MG-SFB Full structural verification

## Result

This record covers implementation correctness and measured structural cost only. It makes no training-quality claim.

| Gate | Status | Evidence |
| --- | --- | --- |
| Python syntax | PASS | `py_compile` exited 0. |
| Focused compatibility tests | PASS | 40 passed. |
| Formal controller identity | PASS | Six controllers were constructed from the formal Full AID `network_g`; every `output.weight` and `output.bias` was zero. |
| Parameter increase | PASS | 27,264 parameters, 0.184743%, below the 1% limit. |
| FP32 latency increase | PASS | Median +4.0405%, p95 +4.7848%, below the 15% limit. |
| FP32 peak allocated memory increase | PASS | +252,928 bytes, +0.08213%, below the 15% limit. |
| FP32 finite/no OOM | PASS | Both models completed 20 warmups and 100 measured forwards with finite outputs and no OOM. |
| AMP finite/timing | **FAIL** | Both SFB and Full MG-SFB stopped at warmup 1 with `RuntimeError: B must be float32`; no AMP timing values were invented. |
| Repository suite | PRE-EXISTING FAILURE | With the real local `smm_cuda` extension available, 54 passed and one old YAML parity test failed. |

The complete structural gate is not fully accepted because the formal models cannot execute the required AMP protocol in the current baseline PFA implementation.

## Source and environment

- Project: `C:\Users\64867\Documents\GitHub\RS-wrok\research\EFMSR-codeandpaper\EFMSR-main (1)\EFMSR-main-worktrees\20260728-142736-sfb-group-tail-aid-x4-worktrees\20260801-100722-mepa-guided-sfb-aid-x4`
- Branch: `codex/20260801-100722-mepa-guided-sfb-aid-x4`
- Baseline: `9c1fa616bf2b33d50f3426e17f3e90865f2aa7f5`
- Tested parent commit: `44419d54ba23bad97f4f45beb19b888b6566ff51`
- Implementation commits reviewed: `ced0a07`, `26ea1df`, `e37881b`, `44419d5`
- Verification interval: 2026-08-01 19:02:27 to 19:20:08 Asia/Shanghai
- Final recorded FP32 timing interval: 2026-08-01T11:16:58Z to 2026-08-01T11:17:26Z
- Python executable: `C:\ProgramData\anaconda3\envs\resshift\python.exe`
- Python: 3.10.16
- PyTorch: 2.5.1+cu121
- PyTorch CUDA build: 12.1
- cuDNN: 90100
- GPU: NVIDIA GeForce RTX 4060 Laptop GPU, compute capability 8.9
- Driver: 572.83
- GPU memory reported by `nvidia-smi`: 8188 MiB
- Seed used for construction/input: 10

The evidence and the identity-initialization correction are committed together, so the tested parent commit plus the diff in this verification commit identifies the measured source exactly without attempting a circular self-hash.

## Commands and test status

All Python commands used the required interpreter.

```powershell
$py='C:\ProgramData\anaconda3\envs\resshift\python.exe'
& $py -m py_compile basicsr/archs/efmsr_arch.py basicsr/archs/sfb.py
& $py -m pytest tests/test_efmsrv2_mepa_guided_sfb.py tests/test_efmsrv2_sfb.py -q
```

Final status: exit 0 and `40 passed`.

The literal repository command was also run before a local extension was built:

```powershell
& $py -m pytest -q
```

It exited 2 during collection because `ops_smm/test_smm_AmV.py` and `ops_smm/test_smm_QmK.py` import an uninstalled `smm_cuda`. No file below `ops_smm` differs between baseline and the tested parent commit.

The repository's own CUDA extension was then compiled locally with CUDA Toolkit 12.0 and Visual Studio 2022 from `ops_smm/setup.py`. The two executable operator checks passed:

```text
SMM_AmV forward/backward: PASS
SMM_QmK forward/backward: PASS
```

With that real extension on `PYTHONPATH`, the complete suite was collected and run:

```powershell
$env:PYTHONPATH=((Resolve-Path 'ops_smm').Path + [IO.Path]::PathSeparator + $env:PYTHONPATH)
& $py -m pytest -q
```

Final status: exit 1, `54 passed, 1 failed`. The sole failure was:

```text
tests/test_efmsr_all_mepa.py::test_all_mepa_configs_change_only_ablation_fields[
  options/train/train_EFMSR_x4.yml-
  options/train/train_EFMSR_AllMEPA_x4.yml
]
```

The old original and AllMEPA train YAML files differ in datasets and scheduler fields. The following independence check produced no changed paths, and the files were last touched by the pre-baseline snapshot commit `c61165251f25aa64094eaf291e93f54f3988e67b`:

```powershell
git diff --name-status 9c1fa616bf2b33d50f3426e17f3e90865f2aa7f5..HEAD -- `
  tests/test_efmsr_all_mepa.py `
  options/train/train_EFMSR_x4.yml `
  options/train/train_EFMSR_AllMEPA_x4.yml
```

This failure is recorded as pre-existing. The unrelated mother configurations were not changed.

## Defect exposed and corrected

The first formal construction showed that all six controller output biases were zero but their output weights were nonzero. `MEPAGuidanceController` zeroed the layer in its constructor, after which `EFMSR.apply(_init_weights)` reinitialized every `nn.Linear` weight.

A regression assertion was first added and reproduced the failure. The correction marks the controller output as the identity-output layer and makes the existing EFMSR linear initializer preserve zero weight and bias only for that marked layer. A second regression constructs the exact formal Full AID `network_g`. Both tests pass. Existing linear initialization and existing `conv`/`sfb` state-dict keys remain unchanged.

## Formal construction and parameter cost

The two models were constructed from these exact training configurations:

- `options/train/train_EFMSRv2_SFB_AID_x4.yml`
- `options/train/train_EFMSRv2_MGSFB_AID_x4.yml`

For each file, `network_g` was deep-copied, `type` was removed, and construction used `ARCH_REGISTRY.get(type)(**network_g)`.

| Model | Parameters | Controllers | Controller output zero |
| --- | ---: | ---: | --- |
| SFB-only | 14,757,819 | 0 | not applicable |
| Full MG-SFB | 14,785,083 | 6 | weight and bias: yes |
| Delta | +27,264 | +6 | +0.184743% |

The focused tests also verify 30 `MoEPreAttention`, six `MEPAGuidedSpatialFrequencyBlock`, zero `FourierDynamicWindowAttention`, x4 output shape, telemetry contracts, detach semantics, legacy tails and checkpoint compatibility.

## CUDA FP32 timing and memory

Protocol: same GPU, batch 1, LR input `[1,3,64,64]`, FP32, inference mode, 20 warmups and 100 measured forwards. CUDA was synchronized immediately before and after every measured interval. Peak allocated memory was reset after warmup and read after the measured section. Throughput is 100 images divided by the sum of the 100 synchronized intervals. p95 is the nearest-rank 95th percentile.

| Model | Median ms | p95 ms | Throughput image/s | Peak allocated bytes | Finite/OOM |
| --- | ---: | ---: | ---: | ---: | --- |
| SFB-only | 113.041150 | 115.376300 | 8.866217 | 307,956,736 | finite / no OOM |
| Full MG-SFB | 117.608600 | 120.896800 | 8.491741 | 308,209,664 | finite / no OOM |
| Full versus SFB | +4.040520% | +4.784778% | -4.223618% | +252,928 / +0.082131% | PASS |

The benchmark driver used this measurement core for each registry-constructed model:

```python
model = model.eval().cuda()
x = torch.randn((1, 3, 64, 64), device="cuda")
with torch.inference_mode():
    for _ in range(20):
        output = model(x)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    intervals_ms = []
    for _ in range(100):
        torch.cuda.synchronize()
        start = time.perf_counter()
        output = model(x)
        torch.cuda.synchronize()
        intervals_ms.append((time.perf_counter() - start) * 1000)
        assert torch.isfinite(output).all()
    peak_allocated_bytes = torch.cuda.max_memory_allocated()
```

## AMP stop evidence

The same formal SFB and Full configurations were attempted with `torch.autocast('cuda', dtype=torch.float16)`. Both stopped on the first warmup forward:

```text
SFB AMP_WARMUP_1=FAIL RuntimeError: B must be float32
Full MG-SFB AMP_WARMUP_1=FAIL RuntimeError: B must be float32
```

`ops_smm/src/smm_cuda.cu` explicitly requires each value tensor to have `at::kFloat`. The failure is therefore shared by the pre-existing SFB baseline and Full MG-SFB before the measured section begins. Warmups were not reduced and the failed protocol was not reported as passing. AMP median, p95, throughput and peak-memory deltas are unavailable, and the AMP gate is FAIL.

## Local-only build artifacts

No CUDA extension, build directory or dependency change is included in this commit. The locally compiled `.pyd` and temporary build directories were moved out of the project after measurement because the environment safety policy rejected recursive deletion. They are recoverable at:

```text
%TEMP%\codex-mgsfb-smm-artifacts-20260801-1118
```

`.codex-isolation.json` was not read, modified, staged or committed.
