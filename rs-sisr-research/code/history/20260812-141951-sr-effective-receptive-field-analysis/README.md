<!-- CODEX_VERSION_README:START -->

# 当前版本说明

## 版本概览

- 分支：`codex/20260812-141951-sr-effective-receptive-field-analysis`
- 隔离基线：`490147d31bf6cfc3906247bc73d3816da6d22fb6`
- 实现提交：`5c025c23bdadab304dabc90ad378413cb5ede11a`
- 版本用途：为遥感超分辨率论文生成可复现的有效感受野（Effective Receptive Field, ERF）对比证据。本分支不修改模型结构、权重或训练协议。

## 原有结构

隔离基线是论文资料分支，已固定最终候选为“异构专家 + `legacy_gap` 内容路由 + EG-SFB”：六组 `[4,4,4,6,6,6]`、30 个 H-MEPA、六个 EG-SFB 和 x4 PixelShuffle。它同时保存模型事实、版本/消融索引和论文会话交接文档，但原先没有统一的感受野测量、原始证据保存和论文绘图工具。

## 本次修改

- 新增 `scripts/sr_erf.py`，提供 `measure`、`plot`、`run` 三种命令，兼容 BasicSR YAML 模型和外部仓库 factory。
- 使用中心 `scale×scale` SR 输出块作为默认目标，计算其对 LR 输入的绝对梯度能量；先逐图 L1 归一化，再跨图平均，降低样本梯度幅值差异和 PixelShuffle 相位偏差。
- 每个模型保存聚合矩阵、逐图矩阵、图像/checkpoint/config/脚本哈希、严格权重加载结果、软件环境、协议和 ERF50/80/90/95 等指标。
- 论文图使用统一对数显示变换、共享色标和 ERF90 累积能量圈，同时导出 PDF、SVG、400 dpi PNG、CSV 与 JSON。
- 新增模型清单示例、中文使用说明、图形规范和 15 项聚焦测试；没有新增依赖，也没有修改模型运行时代码。
- 后续配置增强允许将 `data_root`、`image_list`、`output_dir`、`num_images`、`device` 和 `model_labels` 全部写入 YAML；当 `image_list: null` 时递归扫描图像目录并保存最终路径与哈希。

## 当前结构

模型本身保持隔离基线不变。ERF 工具作为独立分析层读取固定 LR 图像和已训练 checkpoint：模型前向得到 SR 输出，中心输出块反向到输入，RGB 梯度按通道聚合，逐图归一化后形成模型 ERF。绘图阶段只读取已落盘的 `.npz/.json`，并拒绝协议、图像列表、哈希或矩阵形状不一致的模型组合。

外部模型通过 `module:callable` factory 接入；不同仓库若存在同名包，可用 `--model-label` 为每个模型启动独立进程，再统一绘图。主论文比较必须使用相同输入尺寸、样本、x4 尺度、目标和梯度模式。

## 关键文件

- `scripts/sr_erf.py`：测量、证据保存、指标计算和论文绘图入口。
- `options/analysis/sr_erf_models.example.yml`：MG-SFB、最终模型和外部模型的清单模板。
- `options/analysis/sr_erf_models.yml`：当前 AID/SFB checkpoint 的服务器可运行清单，不需要额外传入图像列表。
- `docs/paper-preparation/sr-erf-usage.md`：完整协议、factory 示例、运行命令、输出解释和写作边界。
- `docs/paper-preparation/sr-erf-figure-spec.md`：论文图目的、视觉规范、caption 草稿和 QA 清单。
- `tests/test_sr_erf.py`：数学、BasicSR/factory 加载、严格 checkpoint、聚合与绘图回归测试。
- `docs/superpowers/plans/2026-08-12-sr-effective-receptive-field-analysis.md`：实现计划与完成记录。

## 训练与测试

本工具不训练模型。复制示例清单、填写正式 checkpoint 和外部模型 factory 后，推荐分别测量再统一绘图：

```bash
python scripts/sr_erf.py measure --manifest options/analysis/sr_erf_models.yml --model-label Ours --data-root /path/to/LR --image-list /path/to/image-list.txt --output-dir results/sr_erf_aid_x4 --num-images 100 --device cuda
python scripts/sr_erf.py plot --measurements results/sr_erf_aid_x4/rcan.json results/sr_erf_aid_x4/swinir.json results/sr_erf_aid_x4/srformer.json results/sr_erf_aid_x4/ours.json --output-dir results/sr_erf_aid_x4/figure
```

当前正式清单已包含上述参数，实际可直接运行：

```bash
python scripts/sr_erf.py measure --manifest options/analysis/sr_erf_models.yml
```

若各模型没有 Python 包冲突，也可使用 `run` 一次完成全部测量和绘图。正式论文建议固定至少 100 张遥感 LR 测试图；若 ERF90 接近输入半对角线或边缘仍有明显能量，应统一增大所有模型的 `input_size`。

## 验证结果

- PASS：`python -m pytest tests/test_sr_erf.py -q`，15 项测试全部通过。
- PASS：`python -m py_compile scripts/sr_erf.py tests/test_sr_erf.py`。
- PASS：CLI `run --help`、CPU toy 模型端到端 `run`，成功输出 NPZ/JSON/PDF/SVG/PNG/CSV。
- PASS：四面板模拟热图已进行视觉检查，色条位于面板外，标题、ERF90 圈和 400 dpi 输出正常。
- 已知非错误警告：当前 PyTorch 在测试 checkpoint 加载时报告 `TypedStorage` 弃用提示。

## 服务器交接

相对隔离基线，服务器执行 ERF 时必须上传：`scripts/sr_erf.py` 和由示例复制填写的 `options/analysis/sr_erf_models.yml`；若希望服务器保留模板，也上传 `options/analysis/sr_erf_models.example.yml`。建议上传 `tests/test_sr_erf.py`。README、计划和论文图规范可只保留本地。服务器需删除无，依赖变化无；工具使用仓库已有 PyTorch、NumPy、Pillow、PyYAML 和 Matplotlib。默认只提供清单，不自动上传或同步。

## 已知限制与回退

- 当前未持有作者的正式 RCAN/SwinIR/SRFormer checkpoint 和统一图像清单，因此只交付工具与清单模板，不生成或声称真实模型排序。
- ERF 是输入梯度敏感性，不等于理论感受野，也不能单独证明 PSNR/SSIM、检测性能或机制因果性。
- 默认 64×64 LR 输入可能截断深层模型的感受野，正式实验需要检查边界能量并统一调整尺寸。
- 最终输出中的直接残差或双三次路径属于被测映射；若改测中间特征，必须作为单独且跨模型可比的辅助协议。
- 回退提交为 `490147d31bf6cfc3906247bc73d3816da6d22fb6`；返回该提交或保留原工作树即可。本任务未覆盖任何历史版本。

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
