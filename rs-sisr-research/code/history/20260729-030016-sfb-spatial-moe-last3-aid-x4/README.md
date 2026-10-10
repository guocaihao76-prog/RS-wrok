<!-- CODEX_VERSION_README:START -->
# EFMSRv2：SFB + Spatially-Adaptive MoE（Last 3 Groups）

本区块记录当前隔离版本相对基线的结构、代码、实验与服务器交接信息。下方保留原项目 README，便于继续查阅上游安装和基础使用说明。

## 版本概览

- 版本定位：EFMSRv2 第一阶段 SFB Group Tail 与第二阶段 Spatially-Adaptive MoE Gate 的组合版本。
- 分支：`codex/20260729-030016-sfb-spatial-moe-last3-aid-x4`
- 隔离基线：`c61165251f25aa64094eaf291e93f54f3988e67b`
- 实现提交：`b46d72bed32579ed249b549cba71ead4f9d9cf91`
- 实验协议：AID x4、420k iterations、L1-only；与真正的 30-MEPA EFMSRv2 baseline 和 SFB 单阶段版本从 iter 0 公平对照。
- 当前状态：代码实现和本地结构测试已完成，尚未进行服务器正式训练，因此不声明 PSNR、SSIM 或 LPIPS 已提升。

## 原有结构

- 隔离基线 EFMSRv2 使用 `depths=(4, 4, 4, 6, 6, 6)` 和 `all_mepa=True`，六个 Transformer group 共包含 30 个 MEPA。
- 原始全局 MoE gate 根据全局池化特征为三个专家生成每张图像一组权重；同一张图像内所有空间位置共享路由，可能不能充分区分小目标、边缘和纹理区域。
- 第一阶段 SFB 版本已将六个 group 的普通尾部卷积替换为 Spatial-Frequency Block：空间残差分支与 Fourier 分支融合，同时保持 30 个 MEPA 不变。
- 第一阶段独立回退点为分支 `codex/20260728-142736-sfb-group-tail-aid-x4`、提交 `9c1fa616bf2b33d50f3426e17f3e90865f2aa7f5`。

## 本次修改

- 保留第一阶段的六个 SFB group tail，并在其基础上加入轻量四尺度空间路由。
- 仅对最后三个 group 启用 Spatial-MoE，因此 18 个 MEPA 使用空间自适应 gate；前三个 group 的 12 个 MEPA 继续使用原有 global gate。
- Spatial-MoE 的通道压缩为 `C/8`，与现有 MoE reduction 一致；路由器使用原尺度、1/2、1/4 和 1/8 四个尺度，再融合生成三个专家的空间 logits。
- 最终专家权重为 `softmax(global_logits + alpha * spatial_logits)`；可学习系数 `alpha` 初始化为 0，使新版本从原有 global gate 行为平滑起步。
- 新增 `none`、`last3`、`all` 三种空间路由模式，正式组合实验采用 `spatial_moe_groups: last3`，SFB 采用 `all_mepa_group_tail: sfb`。

## 当前结构

- 主干仍为六个 group、30 个 MEPA，不改变 EFMSRv2 的深度分配。
- 六个 group 尾部均为 SFB，通过空间残差和频域分支补充高频细节恢复。
- Group 1–3：12 个 MEPA，保持原 global gate。
- Group 4–6：18 个 MEPA，使用 global gate 与四尺度 spatial logits 的残差式组合。
- 单个空间路由器依次执行 `C -> C/8` 投影、四尺度深度卷积分支、双线性上采样融合和三专家 logits 输出；分支卷积核分别为 3、7、5、3。
- 每个路由器增加 6,361 个参数；18 个路由器连同 `alpha` 共增加 114,516 个参数，明显低于在所有 MEPA 上启用完整多尺度注意力的方案。

## 关键文件

- `basicsr/archs/efmsr_arch.py`：接入 SFB group tail、Spatial-MoE 模式选择，并仅为指定 group 的 MEPA 构造空间路由器。
- `basicsr/archs/sfb.py`：第一阶段 Spatial-Frequency Block，实现空间残差、Fourier 分支与融合。
- `basicsr/archs/spatial_moe.py`：第二阶段轻量四尺度 `SpatialMoERouter` 实现。
- `options/train/train_EFMSRv2_AID_x4.yml`：30-MEPA EFMSRv2 的 AID x4、420k baseline 训练配置。
- `options/train/train_EFMSRv2_SFB_AID_x4.yml`：仅启用 SFB 的第一阶段对照训练配置。
- `options/train/train_EFMSRv2_SFB_SpatialMoE_Last3_AID_x4.yml`：SFB + Spatial-MoE Last 3 的正式组合训练配置。
- `options/test/test_EFMSRv2_AID_x4.yml`：EFMSRv2 baseline 测试配置。
- `options/test/test_EFMSRv2_SFB_AID_x4.yml`：SFB 单阶段测试配置。
- `options/test/test_EFMSRv2_SFB_SpatialMoE_Last3_AID_x4.yml`：组合模型测试配置。
- `tests/test_efmsrv2_sfb.py`：SFB 接入、形状和配置回归测试。
- `tests/test_efmsrv2_spatial_moe.py`：Spatial-MoE 路由范围、初始化、梯度、参数量和 AMP 测试。

## 训练与测试

三组实验均应从 iter 0 独立训练，不要把原始 EFMSR 的历史 AID 日志当作 30-MEPA EFMSRv2 对照。

```bash
# EFMSRv2 baseline
python basicsr/train.py -opt options/train/train_EFMSRv2_AID_x4.yml --launcher pytorch

# 第一阶段：SFB only
python basicsr/train.py -opt options/train/train_EFMSRv2_SFB_AID_x4.yml --launcher pytorch

# 第二阶段：SFB + Spatial-MoE Last 3（当前版本）
python basicsr/train.py -opt options/train/train_EFMSRv2_SFB_SpatialMoE_Last3_AID_x4.yml --launcher pytorch
```

关键实验参数：随机种子 10、batch size 6、GT patch 192、Adam 初始学习率 `2e-4`、EMA decay `0.999`，里程碑为 250k、320k、380k、400k，总迭代数 420k。

本地回归测试命令：

```bash
python -m pytest tests/test_efmsrv2_spatial_moe.py tests/test_efmsrv2_sfb.py tests/test_efmsr_all_mepa.py -q -k "not test_all_mepa_configs_change_only_ablation_fields"
```

## 验证结果

- `efmsr_arch.py`、`sfb.py`、`spatial_moe.py` 已通过 Python 编译检查。
- 相关回归测试共 43 项通过，包含 CUDA AMP 路径；为保持当前 AID 420k 协议，排除了 2 个要求历史配置字段完全相等的参数化用例。
- 一个历史训练配置等同性用例在未修改的 SFB 分支同样可复现失败，原因是历史 All-MEPA 配置的 schedule/`val_freq` 不同，不是本次 Spatial-MoE 引入的回归。
- 尚未完成 AID x4 正式训练与指标评估；PSNR、SSIM、LPIPS、小目标恢复和运行效率必须以三组从 iter 0 的服务器实验结果为准。

## 服务器交接

必须上传：

- `basicsr/archs/efmsr_arch.py`
- `basicsr/archs/sfb.py`
- `basicsr/archs/spatial_moe.py`
- `options/train/train_EFMSRv2_AID_x4.yml`
- `options/train/train_EFMSRv2_SFB_AID_x4.yml`
- `options/train/train_EFMSRv2_SFB_SpatialMoE_Last3_AID_x4.yml`

建议上传，便于服务器复现评估和回归测试：

- `options/test/test_EFMSRv2_AID_x4.yml`
- `options/test/test_EFMSRv2_SFB_AID_x4.yml`
- `options/test/test_EFMSRv2_SFB_SpatialMoE_Last3_AID_x4.yml`
- `tests/test_efmsrv2_sfb.py`
- `tests/test_efmsrv2_spatial_moe.py`

本地专用：本 README 的版本说明、`.codex-isolation.json` 以及本地设计/计划文档；它们不是启动训练的运行时依赖。服务器需删除：无。依赖变化：无，不需要重新安装环境。当前流程只生成交接清单，不会自动上传服务器。

## 已知限制与回退

- 当前结论只覆盖实现正确性与配置一致性，不覆盖训练后图像质量增益；正式实验前不得将预期提升写成已验证结果。
- Spatial-MoE 的额外显存、速度和指标收益需在服务器记录；建议同时保存 baseline、SFB only、组合模型的最佳与最新 checkpoint。
- 若组合模型训练异常，可将 `spatial_moe_groups` 切换为 `none` 验证路由影响，或直接回退到第一阶段提交 `9c1fa616bf2b33d50f3426e17f3e90865f2aa7f5`。
- 若需要完全回到本次隔离前的 EFMSRv2，则使用隔离基线 `c61165251f25aa64094eaf291e93f54f3988e67b`；不要覆盖现有稳定工作树。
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
