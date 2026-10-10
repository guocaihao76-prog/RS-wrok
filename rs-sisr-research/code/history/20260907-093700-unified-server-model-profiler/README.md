<!-- CODEX_VERSION_README:START -->

# 当前版本说明

## 版本概览

- 分支：`codex/20260907-093700-unified-server-model-profiler`
- 隔离基线：`eafce5974407788b53f3522003b09c9e5e78b2fa`
- 实现提交：`7b91ba31dcebbf3d6b7872f984fd5e02dfe9f035`
- 版本用途：在不修改正式 EBSFFormer 网络结构的前提下，为 EDSR、RDN、SwinIR、RGT、FAT 和 EBSFFormer 提供一套服务器端统一效率统计入口，生成可追溯的逐模型 JSON 与论文汇总 CSV。

## 原有结构

隔离基线已经固定为 14,800,503 参数的 H-MEPA + EG-SFB 正式网络，并有单模型 `scripts/model_complexity.py` 可统计当前模型的 PFA/SMM 与 FFT。但是对比模型此前依赖独立命令和工作区外适配器，容易造成输入、计时、权重加载和自定义算子口径漂移，也不便于在新服务器上一键复现整张效率表。

## 本次修改

- 新增统一入口 `scripts/profile_sr_models.py`，同一清单控制全部模型的 Params、MACs/FLOPs、Median/P95 latency、吞吐量以及 allocated/reserved peak memory。
- 每个模型由相同入口启动独立子进程，隔离不同仓库的同名 Python 包、BasicSR 注册表和 CUDA 峰值显存状态。
- 内置 EDSR、RDN、SwinIR、RGT、FAT 与 EBSFFormer 六类适配器；正式模式严格加载 checkpoint，并记录 checkpoint、配置、清单和脚本 SHA-256。
- 为 SwinIR、RGT、FAT 和 EBSFFormer保留各自可审计的 attention/FFT 自定义计数规则；原始 JSON 明确区分分析估计与原生 THOP 统计范围。
- `--resume` 只复用脚本哈希和清单哈希完全一致的 PASS 结果，避免旧硬件或旧协议 JSON 混入新表格。

## 当前结构

模型结构仍为六组 `[4,4,4,6,6,6]`、30 个 H-MEPA、六个 EG-SFB 和 x4 PixelShuffle；每个 H-MEPA 使用三个异构专家、全局内容 Router、dense Softmax 与 `[p,q]` telemetry，EG-SFB 在组尾接收聚合引导。本次只增加论文效率评测工具，不改变训练或推理数据流。

统一评测协议默认为 64×64 LR、batch size 1、FP32、seed 10、20 次预热和 100 次测量；关闭 TF32 与 cuDNN benchmark，启用 deterministic cuDNN，并在每次计时前后执行 CUDA 同步。每个结果保留全部 100 个原始延迟样本，P95 使用 nearest-rank 定义。

## 关键文件

- `scripts/profile_sr_models.py`：唯一套件入口、六类模型适配、严格权重加载、复杂度/运行时统计、子进程隔离以及 JSON/CSV 汇总。
- `options/analysis/server_model_efficiency.yml`：服务器路径、统一论文协议、模型代码/config/checkpoint 和计数 profile 清单；服务器只需优先修改顶部 `roots`。
- `tests/test_unified_model_profiler.py`：清单校验、路径展开、严格 checkpoint 状态提取、P95/吞吐量、原子 JSON/CSV 与安全 resume 测试。
- `docs/superpowers/plans/2026-09-07-unified-server-model-profiler.md`：本版本实现与验证计划。
- `scripts/model_complexity.py`：继续作为 EBSFFormer 专用的 PFA/SMM/FFT 底层计数实现，由统一入口复用，未在本版本修改。

## 训练与测试

服务器先修改 `options/analysis/server_model_efficiency.yml` 的 `comparison_root` 与 `ours_checkpoint`，然后执行：

```bash
python scripts/profile_sr_models.py validate --manifest options/analysis/server_model_efficiency.yml
python scripts/profile_sr_models.py run \
  --manifest options/analysis/server_model_efficiency.yml \
  --output-dir results/model_efficiency_rtx4090
```

中断后可增加 `--resume`；只测试一个模型可增加 `--model SwinIR`。依赖为现有 PyTorch/PyYAML，加 `ultralytics-thop==2.1.6`。正式运行必须保证全部六行使用同一张 GPU、同一软件环境和同一清单。

## 验证结果

- PASS：`tests/test_unified_model_profiler.py` 与 `tests/test_model_complexity.py` 共 20 项通过。
- PASS：统一入口通过源码编译检查、清单 schema 校验和 Git whitespace 检查。
- PASS：本机烟雾测试成功构建六个模型；EDSR、RDN、SwinIR、RGT、FAT 均严格加载现有 checkpoint，缺失键、意外键和形状冲突均为 0。
- PASS：烟雾测试六行参数量与 MACs 达到既有论文口径；EBSFFormer 为 14.800503 M 与 65.998035 G MAC-equivalent。
- NOT PAPER EVIDENCE：烟雾测试仅使用 1 次预热和 2 次测量，EBSFFormer 又未加载正式匹配 checkpoint，因此烟雾 JSON 不得写入论文。
- NOT RUN：尚未在目标服务器/RTX 4090 上执行 20+100 次正式六模型套件。

## 服务器交接

服务器必须上传 `scripts/profile_sr_models.py` 与 `options/analysis/server_model_efficiency.yml`；由于统一入口复用 EBSFFormer 底层计数，服务器还必须保留基线已有的 `scripts/model_complexity.py`。建议上传测试与计划文档。依赖新增 `ultralytics-thop==2.1.6`；PyTorch 和 PyYAML 沿用服务器现有环境。默认只生成同步清单，不自动连接或上传服务器。

## 已知限制与回退

- 正式 EBSFFormer checkpoint 必须与当前 14,800,503 参数 GlobalContentRouter 结构严格匹配；历史 ContentProgressRouter 权重不能通过严格检查。
- MACs/FLOPs 对自定义 attention 与 FFT 使用明示的分析规则，不应描述成“所有硬件指令的精确总数”；逐模型 JSON 保存公式、范围和未完整统计的逐元素操作说明。
- EDSR 使用官方仓库模型时精确参数量为 1,517,595，包含 MeanShift 的 24 个固定参数；论文四舍五入仍为 1.52 M。
- 运行时指标依赖 GPU、驱动、PyTorch/CUDA 和后台负载；不得混用 4060 与 4090 行。4090 正式表必须由本清单一次性重跑全部六个模型。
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
