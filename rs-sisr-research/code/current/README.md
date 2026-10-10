<!-- CODEX_VERSION_README:START -->

# 当前版本说明

## 版本概览

- 分支：`codex/20260807-165101-paper-writing-evidence-hmepa-eg-sfb`
- 隔离基线：`c6804d3c3e3c98b9c181322f1ba3cf2852f1d8da`
- 实现提交：`dee76e44f8b675befc3904ee7e4d21ac5016a01a`
- 版本用途：为下一次论文专用会话提供可追溯的模型事实、实验索引、版本沿革和创新边界。本分支不确定论文名称，不开始新的架构实验。

## 原有结构

隔离基线包含精简 H-MEPA + EG-SFB 的完整工程实现：六个 `AllMEPAGroup`，深度 `[4,4,4,6,6,6]`，共 30 个 H-MEPA 和六个 EG-SFB。H-MEPA 位于 PFA window/shifted-window attention 之前，之后保持 PFA、LePE、ConvFFN 和残差结构；组尾 EG-SFB 使用 MEPA/H-MEPA 的 `[p,q]` telemetry 与组残差控制空间/频率分支融合；最终通过 x4 PixelShuffle 重建。

基线同时保留 `content_progress` 和 `legacy_gap` 两种 Router。后续实验结论是：三个异构专家有贡献，恢复进度 Router 没有贡献，因此论文最终候选选择异构专家 + `legacy_gap` 内容路由 + EG-SFB。

## 本次修改

- 新增论文事实底稿，固定最终结构、张量/数据流、参数量、预备成本、创新主线与不能越过的写作边界。
- 新增版本与消融索引，记录全部历史分支、commit、工作目录、训练/测试配置和已发现日志路径。
- 新增会话交接文档，提供下一会话的阅读顺序、禁止事项和可直接复制的开场指令。
- 没有修改模型运行时代码、训练配置、测试配置、依赖或 checkpoint。

## 当前结构

论文选择的网络仍为六组 `[4,4,4,6,6,6]`、30 个 H-MEPA、六个 EG-SFB 和 x4 PixelShuffle。每个 H-MEPA 使用方向细节、低秩上下文和多尺度结构三个异构专家；轻量 GAP 内容 Router 输出三路 dense Softmax；`out_scale=0.001` 残差注入。每块复用专家概率和输出能量计算 `[p,q]`，组内 mean/std 聚合为 `[B,12]` 后指导 EG-SFB。

最终候选现有入口是 `h_mepa_router_type: legacy_gap`。它保留 MEPA 外围位置与混合范式，但替换原同质专家；不是原 MEPA 专家与异构专家并联。参数量为 14,800,503，相对已验证 MG-SFB 增加 15,420，约 0.104294%。

## 关键文件

- `EFMSR_PAPER_WRITING_HANDOFF.md`：下一次论文对话的唯一首要入口。
- `docs/paper-preparation/model-facts.md`：最终模型、创新点、成本和证据边界。
- `docs/paper-preparation/version-and-ablation-index.md`：历史版本、消融配置和实验材料路径。
- `basicsr/archs/h_mepa.py`：已有三个异构专家、两种 Router 和 dense mixer 实现；本分支未修改。
- `basicsr/archs/efmsr_arch.py`：已有 H-MEPA、PFA、ConvFFN、telemetry 与 EG-SFB 接线；本分支未修改。
- `options/train/train_HMEPAEGSFBSR_LegacyRouter_AID_x4.yml`：最终架构的现有训练入口；本分支未修改。
- `options/test/test_HMEPAEGSFBSR_LegacyRouter_AID_x4.yml`：最终架构的现有测试入口；本分支未修改。

## 训练与测试

本分支用于论文资料整理，没有启动训练或重新运行模型测试。最终候选的现有命令为：

```bash
torchrun --nproc-per-node=1 --master-port=4321 basicsr/train.py -opt options/train/train_HMEPAEGSFBSR_LegacyRouter_AID_x4.yml --launcher pytorch
python basicsr/test.py -opt options/test/test_HMEPAEGSFBSR_LegacyRouter_AID_x4.yml
```

论文正式数字必须回溯到匹配的配置、commit、seed、日志、checkpoint、评估脚本和原始输出。配置存在不等于消融结果已完成。

## 验证结果

- PASS：三份新增论文文档存在，内部引用的仓库文件均已核对。
- PASS：历史 Git 分支、commit、worktree、AID 日志和桌面实验目录已建立索引。
- 作者已确认：SFB、MG-SFB 和异构专家有效；MG-SFB 在 AID、DIOR、DOTA 有正向效果；Spatial-MoE 和恢复进度 Router 无效。
- 待归档：最终 GAP Router 异构专家版本以及 DIOR/DOTA 的精确指标、日志、checkpoint 与原始评估输出。
- NOT RUN：本论文资料分支没有重新执行模型训练、质量评估或完整 pytest。

## 服务器交接

该分支主要用于本地论文写作，不要求上传服务器。相对隔离基线：必须上传无；建议上传无；本地专用为 `README.md`、`EFMSR_PAPER_WRITING_HANDOFF.md`、`docs/paper-preparation/model-facts.md`、`docs/paper-preparation/version-and-ablation-index.md` 和 `.codex-isolation.json`；服务器需删除无；依赖变化无。当前只生成清单，不连接、不上传、不同步服务器。

## 已知限制与回退

- 当前代码仍把 `content_progress` 保留为历史正式配置名，而论文最终选择通过 `LegacyRouter` 配置启用。后续若要发布最终代码，可另建代码发布版本做命名和无效残差计算清理；不要在论文资料分支混入新实验变量。
- 预备推理时间的原始 JSON 尚未提交，正式论文效率表必须统一硬件重测。
- 精确整网 MAC/FLOP 因 SMM 与 FFT 漏计仍不可用。
- LPIPS 和跨数据集精确表格尚未完成证据归档。
- 保留的前一版本为 `c6804d3c3e3c98b9c181322f1ba3cf2852f1d8da`；已验证 MG-SFB 为 `83464be21d731610e444a94fbf9c09ae2fcfd8fa`；SFB-only 为 `9c1fa616bf2b33d50f3426e17f3e90865f2aa7f5`。
- 回退只需返回上述 commit 或保留 worktree。本任务未合并、删除或覆盖任何有效历史版本。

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
