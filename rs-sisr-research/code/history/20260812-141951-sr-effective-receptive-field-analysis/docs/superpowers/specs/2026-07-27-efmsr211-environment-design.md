# EFMSR PyTorch 2.1.1 / CUDA 11.8 环境设计

## 目标

在保留现有 `mamba2` 环境的前提下，新建独立环境 `efmsr211`，用于在 NVIDIA RTX 4090 上以 Python 3.10、PyTorch 2.1.1 和 CUDA 11.8 复现实验并编译 EFMSR 的 `smm_cuda` 扩展。

## 固定版本

- 环境名：`efmsr211`
- Python：3.10
- PyTorch：2.1.1+cu118
- Torchvision：0.16.1+cu118
- CUDA runtime：11.8
- CUDA Toolkit / NVCC：11.8
- NumPy：1.26.4
- C/C++ 编译器：GCC/G++ 11
- GPU：NVIDIA RTX 4090
- CUDA architecture：8.9 (`sm_89`)

## 隔离与安全

- 不删除、不重命名、不修改 `mamba2`。
- 不清理全局 Conda 或 pip 缓存。
- 所有安装命令明确指定 `efmsr211` 或在该环境激活后执行。
- 鉴于现有 Conda 曾发生段错误，Conda 操作禁用插件并使用 classic solver。
- 不修改系统 `/usr/local/cuda` 或其软链接。
- 新环境优先使用环境内 CUDA 11.8 Toolkit，`CUDA_HOME` 指向 `$CONDA_PREFIX`。

## 依赖安装

PyTorch 与 Torchvision从官方 cu118 wheel 索引安装。项目 `requirements.txt` 中固定的 `torch==2.8.0+cu129` 和 `torchvision` 必须在安装普通依赖时过滤，不能覆盖实验版本。

项目根包以 editable、no-deps 方式安装。`ops_smm` 使用已修改的 `setup.py` 独立编译，设置 `TORCH_CUDA_ARCH_LIST=8.9`，只生成 RTX 4090 所需代码。

## 验收顺序

1. 验证激活环境路径、Python 版本和 pip 路径均属于 `efmsr211`。
2. 验证 PyTorch 2.1.1+cu118、Torchvision 0.16.1+cu118、NumPy 1.26.4。
3. 验证 `torch.version.cuda == '11.8'`、NVCC 11.8、GPU capability `(8, 9)`。
4. 验证 BasicSR 和 `basicsr.version` 可导入。
5. 验证 `smm_cuda` 可导入且 `.so` 位于 `efmsr211`。
6. 运行 `SMM_QmK` 与 `SMM_AmV` 前向/反向测试。
7. 以同步 CUDA 错误报告进行短训练，至少超过此前约 600 iter 的失败点。
8. 保存 `pip freeze`、PyTorch/CUDA/GPU信息和编译日志，作为实验复现记录。

## 失败处理

- Conda再次段错误：停止使用该 Conda 进程，不删除旧环境，改用独立 Micromamba/Miniforge 安装根。
- 找不到环境内 NVCC 11.8：不使用系统 NVCC 12.2继续编译，先补齐 CUDA 11.8 Toolkit。
- `smm_cuda` 测试失败或短训练再次出现原生崩溃：停止正式训练，保留日志并转入扩展源码审计；不得将该环境视为通过。
