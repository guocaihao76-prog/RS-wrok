<!-- CODEX_VERSION_README:START -->

# 当前版本说明

## 版本概览

- 分支：`codex/20260904-062118-remove-unused-content-progress-router`
- 隔离基线：`490147d31bf6cfc3906247bc73d3816da6d22fb6`
- 实现提交：`4b614b29da62a09bcbd7df6aa396175f54c2039b`
- 版本用途：发布与论文 14.8 M 参数口径一致的唯一 H-MEPA + EG-SFB 代码，删除未采用的 ContentProgressRouter、组锚点旁路和重复 Router 配置，避免训练入口与论文模型混淆。

## 原有结构

隔离基线同时包含两个 H-MEPA Router：`legacy_gap` 对应论文采用的全局内容 Router，`content_progress` 额外引入内容投影、累计变化投影和组锚点传递。默认正式配置却指向后者，使代码构造为 14,941,563 参数，而论文完整模型口径为 14,800,503 参数。两个命名近似的训练/测试 YAML 又分别选择不同 Router，容易误训和误测。

## 本次修改

- 将 `LegacyGAPRouter` 重命名为 `GlobalContentRouter`，保留内部 `router.gate.*` 参数键布局。
- 删除 `ContentProgressRouter`、`h_mepa_router_type` 选择器、组锚点准备和向 H-MEPA 传递累计残差的死路径。
- 将 `train/test_HMEPAEGSFBSR_AID_x4.yml` 固定为唯一正式入口，删除重复的 `LegacyRouter` YAML。
- 更新结构、精确参数量、配置契约和无进度状态测试；补充代码清理计划及论文事实/历史证据标记。
- 未改变三个异构专家、dense Softmax 混合、`[p,q]` telemetry、组尾 EG-SFB、组级残差调制或 x4 重建路径。

## 当前结构

当前网络为六组 `[4,4,4,6,6,6]`、30 个 H-MEPA、六个 EG-SFB 和 x4 PixelShuffle。每个 H-MEPA 使用方向细节、低秩上下文和多尺度结构三个预定义角色专家；`GlobalContentRouter` 对当前归一化特征执行 GAP，并输出样本级三路 dense Softmax 权重。每块复用路由概率和专家响应幅值形成 `[p,q]` telemetry，组内 mean/std 聚合后与组级残差共同指导组尾 EG-SFB。

正式模型精确可训练参数量为 14,800,503；相对 MG-SFB 的 14,785,083 增加 15,420。已删除的 14,941,563 参数 ContentProgressRouter 只保留在历史提交和历史证据中，不再能由当前正式配置构造。

## 关键文件

- `basicsr/archs/h_mepa.py`：三个异构专家、唯一全局内容 Router、dense mixer 与 telemetry。
- `basicsr/archs/efmsr_arch.py`：H-MEPA、PFA、ConvFFN、telemetry 聚合、组级残差和 EG-SFB 接线。
- `options/train/train_HMEPAEGSFBSR_AID_x4.yml`：唯一正式 AID x4 训练配置。
- `options/test/test_HMEPAEGSFBSR_AID_x4.yml`：唯一正式 AID x4 测试配置。
- `options/train/train_HMEPAEGSFBSR_LegacyRouter_AID_x4.yml`：已删除的重复训练入口。
- `options/test/test_HMEPAEGSFBSR_LegacyRouter_AID_x4.yml`：已删除的重复测试入口。
- `tests/test_h_mepa.py`：结构、参数预算、配置一致性、前向/梯度与无进度路径回归测试。
- `docs/superpowers/plans/2026-09-04-remove-unused-content-progress-router.md`：本次安全精简计划。
- `EFMSR_PAPER_WRITING_HANDOFF.md` 与 `docs/paper-preparation/`：论文事实、证据边界及历史索引。

## 训练与测试

本地未启动正式训练。服务器训练与评估使用：

```bash
torchrun --nproc-per-node=1 --master-port=4321 basicsr/train.py -opt options/train/train_HMEPAEGSFBSR_AID_x4.yml --launcher pytorch
python basicsr/test.py -opt options/test/test_HMEPAEGSFBSR_AID_x4.yml
```

旧 ContentProgressRouter checkpoint 含 `content_projection` / `progress_projection` 参数，不能当作当前正式模型权重加载。最终 GAP Router checkpoint 应具有 `router.gate.*` 键；正式训练前仍应核对 checkpoint 来源。

## 验证结果

- PASS：`tests/test_h_mepa.py`、`tests/test_efmsrv2_mepa_guided_sfb.py`、`tests/test_efmsrv2_sfb.py` 共 71 项通过。
- PASS：`tests/` 总计 85 项通过；另 1 项 `AllMEPA` 配置一致性测试失败，并已在未修改的隔离基线复现为同一历史失败。
- PASS：修改的 Python 文件通过 `py_compile`；Git diff whitespace 检查通过。
- PASS：正式模型结构为 30 个 H-MEPA，精确可训练参数量 14,800,503；每个新 mixer 为 32,276 参数，30 个 mixer 共 968,280 参数。
- ENVIRONMENT LIMITATION：仓库根目录完整 pytest 在收集 `ops_smm/test_smm_AmV.py` 与 `ops_smm/test_smm_QmK.py` 时因本机未安装编译后的 `smm_cuda` 扩展而停止。
- NOT RUN：未重新训练、未生成 PSNR/SSIM、未用真实最终 checkpoint 做加载验证；本机现有 `net_g_180000.pth` 属于被删除的 ContentProgressRouter，不是最终 14.8 M 模型。

## 服务器交接

服务器必须上传两个运行时代码文件和正式训练 YAML，建议同时上传测试 YAML 与回归测试，并删除旧 `LegacyRouter` YAML；计划、README 和论文事实文档仅用于本地审计。依赖未变化。已用隔离工具生成并核对只读服务器交接清单；该工具只输出清单，不写入仓库。本任务不连接、不上传、不执行服务器训练。

## 已知限制与回退

- 现有性能 JSON 对应历史 14,941,563 参数模型，不可用于当前 14,800,503 参数模型；正式速度、显存和精度必须从本提交重新测量并归档。
- 未定位到能与当前异构专家 + GAP Router 严格匹配的最终训练日志/checkpoint；不得把历史 ContentProgressRouter 或旧同质专家 checkpoint 作为当前结果证据。
- 精确整网 MAC/FLOP 因现有工具漏计 SMM 与 FFT 仍不可用；AMP 还受 float32-only SMM 限制。
- 本次不顺带修复基线已存在的 `train_EFMSR_AllMEPA_x4.yml` 协议漂移，以免扩大修改范围。
- 回退到清理前隔离基线：`490147d31bf6cfc3906247bc73d3816da6d22fb6`。MG-SFB 保留于 `83464be21d731610e444a94fbf9c09ae2fcfd8fa`，SFB-only 保留于 `9c1fa616bf2b33d50f3426e17f3e90865f2aa7f5`。旧脏工作树将按用户明确授权移除，但 Git 提交历史仍可恢复。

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
