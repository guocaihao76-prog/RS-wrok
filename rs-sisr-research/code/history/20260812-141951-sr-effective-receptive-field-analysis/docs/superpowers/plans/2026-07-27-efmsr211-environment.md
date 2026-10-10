# EFMSR PyTorch 2.1.1 / CUDA 11.8 Environment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify an isolated `efmsr211` environment for EFMSR on RTX 4090 while retaining `mamba2`.

**Architecture:** Create Python 3.10 with plugin-free classic Conda solving and an environment-local CUDA 11.8/GCC 11 toolchain. Install PyTorch cu118 separately, filter cu129 pins, compile `smm_cuda` for `sm_89`, and require extension plus 1000-iteration smoke tests before Slurm adoption.

**Tech Stack:** Conda, Python 3.10, pip, PyTorch 2.1.1+cu118, CUDA 11.8, GCC/G++ 11, BasicSR, Slurm.

## Global Constraints

- Preserve `/home/guocaihao/miniconda3/envs/mamba2` and all global caches.
- Do not modify `/usr/local/cuda`.
- Fix Python 3.10, PyTorch 2.1.1+cu118, Torchvision 0.16.1+cu118, NumPy 1.26.4, CUDA/NVCC 11.8, GCC/G++ 11, and `sm_89`.
- Do not let `requirements.txt` install PyTorch 2.8.0+cu129.
- Do not start a formal experiment before extension tests and a 1000-iteration smoke run pass.

---

### Task 1: Create the isolated toolchain

**Files:**
- Create: `/home/guocaihao/miniconda3/envs/efmsr211`
- Preserve: `/home/guocaihao/miniconda3/envs/mamba2`

**Interfaces:** Produces Python 3.10, CUDA 11.8, GCC/G++ 11, Ninja, and CMake.

- [ ] Confirm old environments and disk space with `conda env list` and `df -h`.
- [ ] Create the environment using `CONDA_NO_PLUGINS=true conda create -n efmsr211 --solver=classic -y python=3.10 pip setuptools wheel`.
- [ ] Install `cuda-toolkit=11.8` from `nvidia/label/cuda-11.8.0` using the same plugin-free classic solver.
- [ ] Install `gcc_linux-64=11 gxx_linux-64=11 ninja cmake` from conda-forge.
- [ ] Verify `python --version`, `nvcc --version`, `CC --version`, and `CXX --version`.

### Task 2: Install fixed Python dependencies

**Files:**
- Create: `/tmp/efmsr211-requirements.txt`

**Interfaces:** Produces the fixed PyTorch stack without modifying repository requirements.

- [ ] Activate `efmsr211` and verify `which python` and `python -m pip --version` point inside it.
- [ ] Install `torch==2.1.1 torchvision==0.16.1` from the official cu118 wheel index.
- [ ] Filter top-level `torch` and `torchvision` lines from `requirements.txt` into `/tmp/efmsr211-requirements.txt`.
- [ ] Install the filtered requirements and then force `numpy==1.26.4`.
- [ ] Install the root package with `python -m pip install -e . --no-build-isolation --no-deps`.
- [ ] Verify `basicsr.version`, PyTorch, Torchvision, NumPy, CUDA runtime, and GPU capability.

### Task 3: Compile `smm_cuda`

**Files:**
- Verify: `ops_smm/setup.py`
- Build: `ops_smm/src/smm_cuda.cu`
- Create: `work/environment_logs/smm_cuda_build_cu118.log`

**Interfaces:** Produces `smm_cuda*.so` inside `efmsr211` for `sm_89`.

- [ ] Export `CUDA_HOME=$CONDA_PREFIX`, environment-local PATH/library paths, `TORCH_CUDA_ARCH_LIST=8.9`, compiler variables, and `MAX_JOBS=4`.
- [ ] Stop if `ops_smm/setup.py` still contains `compute_120` or `sm_120`.
- [ ] Build with `python -m pip install -v --no-build-isolation --no-deps --force-reinstall ./ops_smm` and tee the output to the build log.
- [ ] Import `smm_cuda` and assert its real path starts with `$CONDA_PREFIX/`.

### Task 4: Validate extension execution

**Files:**
- Test: `ops_smm/test_smm_QmK.py`
- Test: `ops_smm/test_smm_AmV.py`

**Interfaces:** Produces synchronous CUDA forward/backward evidence.

- [ ] Set `CUDA_LAUNCH_BLOCKING=1`, `PYTHONFAULTHANDLER=1`, and `TORCH_SHOW_CPP_STACKTRACES=1`.
- [ ] Run both bundled SMM tests and require exit code 0.
- [ ] Run `pip check` and record any BasicSR metadata-only torch pin conflict separately from runtime failures.

### Task 5: Cross the previous failure point

**Files:**
- Create: `options/train/train_EFMSR_AllMEPA_x4_env_smoke.yml`
- Preserve: `options/train/train_EFMSR_AllMEPA_x4.yml`

**Interfaces:** Produces an isolated 1000-iteration training smoke result.

- [ ] Copy the real all-MEPA config, change its experiment name to `Train_EFMSR_AllMEPA_x4_env_smoke`, and set `total_iter: 1000`.
- [ ] Parse the copy and assert `depths == [4,4,4,6,6,6]`, `all_mepa is True`, dataset roots are correct, and total iterations equal 1000.
- [ ] Run one-GPU `torchrun` with synchronous CUDA reporting.
- [ ] Require completion without SIGSEGV, SIGABRT, CUDA internal assertions, or extension errors.

### Task 6: Persist and adopt

**Files:**
- Create: `work/environment_logs/efmsr211-pip-freeze.txt`
- Create: `work/environment_logs/efmsr211-conda-explicit.txt`
- Create: `work/environment_logs/efmsr211-nvcc.txt`
- Modify externally: Slurm launcher.

**Interfaces:** Produces reproducibility manifests and the final activation block.

- [ ] Save `pip freeze`, `conda list --explicit`, `nvcc --version`, and `nvidia-smi` outputs.
- [ ] Update Slurm to activate `efmsr211`, set environment-local CUDA paths and `sm_89`, and verify `torch` plus `smm_cuda` before `torchrun`.
- [ ] Start formal training only after every earlier gate passes.
