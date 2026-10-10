<!-- CODEX_VERSION_README:START -->

# 当前版本说明

## 版本概览

- 分支：`codex/20260907-152249-add-mambair-mambairv2-mair-profiler`
- 隔离基线：`eafce5974407788b53f3522003b09c9e5e78b2fa`
- 实现提交：`8f35fa37d4cad6df1af7cbff176949f942fb19d7`
- 版本用途：在统一效率统计入口中增加 MambaIR、MambaIRv2 和 MaIR，使九个论文模型可在各自 Conda 环境中逐个测试并安全汇总。

## 原有结构

上一统一工具版本支持 EDSR、RDN、SwinIR、RGT、FAT 和 EBSFFormer，并通过独立子进程隔离 Python 模块与 CUDA 显存状态。但是所有子进程仍继承启动入口的同一 Python 环境，且清单会检查所有模型路径；这不适合 MambaIR、MambaIRv2、MaIR 与其他模型分别依赖不同 Conda 环境的服务器布局。普通 THOP 也会漏计 Mamba selective scan。

## 本次修改

- `--model` 现在只检查所选模型的文件，因此可以激活一个模型的 Conda 环境后独立运行，不受其他仓库或权重路径影响。
- 新增 `mamba_fvcore` 计数 profile，使用 fvcore 图跟踪，并为六种已知 SelectiveScan PythonOp 名称注册 `9*B*L*D*N + B*D*L` MAC-equivalent 公式。
- 若 selective scan 仍出现在 unsupported operations 中，直接终止该模型统计，避免将低估的 MACs/FLOPs 写入论文。
- 汇总 CSV 新增 PyTorch、CUDA build 与 cuDNN 版本列；最终聚合拒绝混用不同 GPU 型号或不同输入/计时协议。
- 清单新增 MambaIR、MambaIRv2、MaIR 的 BasicSR YAML 和 `params` checkpoint，并把 `net_g_180000.pth` 指向匹配的 `content_progress` 项目/config。

## 当前结构

本版本仍不修改任何被测模型架构。EBSFFormer 工具仓库本身保留 14,800,503 参数的 GlobalContentRouter 代码；清单中的现有 `net_g_180000.pth` 属于 ContentProgressRouter，因此评测时显式从外部 `ours-paper-staging-20260808` 构建匹配网络。MambaIR、MambaIRv2 和 MaIR 均通过各自仓库的 `network_g` YAML 构建并严格加载 `params`。

统一评测协议默认为 64×64 LR、batch size 1、FP32、seed 10、20 次预热和 100 次测量；关闭 TF32 与 cuDNN benchmark，启用 deterministic cuDNN，并在每次计时前后执行 CUDA 同步。每个结果保留全部 100 个原始延迟样本，P95 使用 nearest-rank 定义。

## 关键文件

- `scripts/profile_sr_models.py`：新增 selected-only 校验、`mamba_fvcore`、selective-scan 关键漏计检查、跨环境版本列和最终 cohort 一致性检查。
- `options/analysis/server_model_efficiency.yml`：保存九个模型的服务器代码、配置、checkpoint 与计数 profile；新增三个 Mamba 系列条目并修正 Ours 的历史权重/代码匹配。
- `tests/test_unified_model_profiler.py`：新增 selected-only 文件校验、selective-scan 公式、Mamba fvcore 输出与混合 GPU 拒绝测试。
- `docs/superpowers/plans/2026-09-07-add-mamba-family-profiler.md`：本次扩展计划。
- `docs/superpowers/plans/2026-09-07-unified-server-model-profiler.md`：上一统一工具版本计划。
- `scripts/model_complexity.py`：继续作为 EBSFFormer 专用的 PFA/SMM/FFT 底层计数实现，由统一入口复用，未在本版本修改。

## 训练与测试

每次先激活该模型自己的环境，再校验并运行一个模型。例如：

```bash
python scripts/profile_sr_models.py validate --manifest options/analysis/server_model_efficiency.yml --model MambaIR
python scripts/profile_sr_models.py run \
  --manifest options/analysis/server_model_efficiency.yml \
  --output-dir results/model_efficiency_rtx4090 \
  --model MambaIR
```

对 EDSR、RDN、SwinIR、RGT、FAT、EBSFFormer、MambaIR、MambaIRv2、MaIR 分别重复以上命令并始终使用同一 `output-dir`。全部 raw JSON 完成后，在任一能导入 PyTorch/PyYAML 的环境执行不带 `--model` 的同命令并加 `--resume`，生成九行汇总。Mamba 环境额外要求 `fvcore==0.1.5.post20221221` 及其模型原有 selective-scan 扩展。

## 验证结果

- PASS：`tests/test_unified_model_profiler.py` 与 `tests/test_model_complexity.py` 共 24 项通过。
- PASS：统一入口通过源码编译检查、清单 schema 校验和 Git whitespace 检查。
- PASS：selected-only 路径隔离、Mamba fvcore 基础图统计、selective-scan 公式、混合 GPU/协议拒绝均通过单元测试。
- PREVIOUS PASS：上一提交已在本机构建六个原有模型；EDSR、RDN、SwinIR、RGT、FAT 严格加载权重且无不兼容键。
- NOT RUN：本机没有 MambaIR/MambaIRv2/MaIR 环境，三个模型没有执行真实构建、checkpoint 加载、selective-scan 图跟踪或 CUDA 速度测试；必须以服务器 raw JSON 为准。
- NOT RUN：尚未在目标服务器/RTX 4090 上执行正式九模型 20+100 套件。

## 服务器交接

服务器必须上传更新后的 `scripts/profile_sr_models.py` 与 `options/analysis/server_model_efficiency.yml`，并保留基线已有的 `scripts/model_complexity.py`。建议上传测试。Mamba 三个环境需有 `fvcore==0.1.5.post20221221`，其余依赖沿用各模型环境。本任务只准备文件和清单，不连接或上传服务器。

## 已知限制与回退

- 当前 `net_g_180000.pth` 必须与清单指定的外部 ContentProgressRouter 代码一起测，不能切回本工具仓库的 GlobalContentRouter 结构。
- MACs/FLOPs 对自定义 attention 与 FFT 使用明示的分析规则，不应描述成“所有硬件指令的精确总数”；逐模型 JSON 保存公式、范围和未完整统计的逐元素操作说明。
- Mamba selective-scan 计数沿用仓库 fvcore 分析中的分析公式，仍不包含所有逐元素、索引和数据重排成本；论文必须称为统一约定下的 MAC-equivalent/estimated FLOPs。
- EDSR 使用官方仓库模型时精确参数量为 1,517,595，包含 MeanShift 的 24 个固定参数；论文四舍五入仍为 1.52 M。
- 运行时指标依赖 GPU、驱动、PyTorch/CUDA 和后台负载；不得混用 4060 与 4090。不同 Conda 环境版本会记录到 CSV/JSON，并应在论文实验设置中披露。
- 回退基线为 `eafce5974407788b53f3522003b09c9e5e78b2fa`；该提交保留正式网络与单模型 profiler，但不含统一跨模型入口。

<!-- CODEX_VERSION_README:END -->

# Enhanced Fourier-Mixture Transformer for High-Performance Image Super-Resolution (EFMSR), The Visual Computer

[DOI](https://doi.org/10.1007/s00371-026-04401-5)

## Dependencies

- Ubuntu 24.04
- Python 3.12
- PyTorch 2.8.0 + cu129
- NVIDIA GPU + [CUDA](https://developer.nvidia.com/cuda-downloads)

```bash
git clone https://github.com/MnTeriri/EFMSR.git
cd EFMSR
conda create -n EFMSR python=3.12
conda activate EFMSR
pip3 install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu129
pip install -r requirements.txt
pip install -e . --no-build-isolation
```

## Training

- Download [training](https://www.kaggle.com/datasets/anvu1204/df2kdata/data) (DF2K) and [testing](https://github.com/MnTeriri/EFMSR/releases/tag/v1.0) (Set5, Set14, BSD100, Urban100, Manga109) datasets, place them in `datasets/`.

- Run the following scripts. The training configuration is in `options/train/`.

- The training experiment is in `experiments/`.

- For multiple GPUs
  ```bash
  # EFMSR 8 GPUs
  torchrun --nproc-per-node=8 --master-port=4321 basicsr/train.py -opt options/train/train_EFMSR_x2.yml --launcher pytorch
  torchrun --nproc-per-node=8 --master-port=4321 basicsr/train.py -opt options/train/train_EFMSR_x3.yml --launcher pytorch
  torchrun --nproc-per-node=8 --master-port=4321 basicsr/train.py -opt options/train/train_EFMSR_x4.yml --launcher pytorch
  
  # EFMSR-light 8 GPUs
  torchrun --nproc-per-node=8 --master-port=4321 basicsr/train.py -opt options/train/train_EFMSR_Light_x2.yml --launcher pytorch
  torchrun --nproc-per-node=8 --master-port=4321 basicsr/train.py -opt options/train/train_EFMSR_Light_x3.yml --launcher pytorch
  torchrun --nproc-per-node=8 --master-port=4321 basicsr/train.py -opt options/train/train_EFMSR_Light_x4.yml --launcher pytorch
  ```
  
- For single GPU
  ```bash
  # EFMSR single GPU
  torchrun --nproc-per-node=1 --master-port=4321 basicsr/train.py -opt options/train/train_EFMSR_x2.yml --launcher pytorch
  torchrun --nproc-per-node=1 --master-port=4321 basicsr/train.py -opt options/train/train_EFMSR_x3.yml --launcher pytorch
  torchrun --nproc-per-node=1 --master-port=4321 basicsr/train.py -opt options/train/train_EFMSR_x4.yml --launcher pytorch
  
  # EFMSR-light single GPU
  torchrun --nproc-per-node=1 --master-port=4321 basicsr/train.py -opt options/train/train_EFMSR_Light_x2.yml --launcher pytorch
  torchrun --nproc-per-node=1 --master-port=4321 basicsr/train.py -opt options/train/train_EFMSR_Light_x3.yml --launcher pytorch
  torchrun --nproc-per-node=1 --master-port=4321 basicsr/train.py -opt options/train/train_EFMSR_Light_x4.yml --launcher pytorch
  ```

## Testing

- We provide EFMSR and EFMSR-light with scale factors: x2, x3, x4.

- Download testing (Set5, Set14, BSD100, Urban100, Manga109) datasets, place them in `datasets/`.

- Run the following scripts.
  ```bash
  # EFMSR
  python basicsr/test.py -opt options/test/test_EFMSR_x2.yml
  python basicsr/test.py -opt options/test/test_EFMSR_x3.yml
  python basicsr/test.py -opt options/test/test_EFMSR_x4.yml
  
  # EFMSR-light
  python basicsr/test.py -opt options/test/test_EFMSR_Light_x2.yml
  python basicsr/test.py -opt options/test/test_EFMSR_Light_x3.yml
  python basicsr/test.py -opt options/test/test_EFMSR_Light_x4.yml
  ```

## Acknowledgements

This code is built on  [BasicSR](https://github.com/XPixelGroup/BasicSR). The smm-cuda is derived from [PFT-SR](https://github.com/LabShuHangGU/PFT-SR/tree/master/ops_smm).
