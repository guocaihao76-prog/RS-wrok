<!-- CODEX_VERSION_README:START -->

# 当前版本说明

## 版本概览

- 分支：`codex/20260729-164052-sfb-df-cgaf-aid-x4`
- 隔离基线：`9c1fa616bf2b33d50f3426e17f3e90865f2aa7f5`
- 实现提交：`b39c6035306351d15d65df32f91efd3627f00be5`
- 版本定位：以已验证有效的 EFMSRv2 SFB-only 版本为基线，移除无效的 Spatial-MoE 路线，在不改变 30 个 MEPA 和 6 个 SFB 的前提下增加两阶段 Directional-Frequency Cross-Group Adaptive Feature Aggregation（DF-CGAF）。
- 正式候选：AID x4、420k iterations、L1-only、`dwt` Gate；`uniform` 与 `channel` 仅作为同协议消融。

## 原有结构

隔离基线是提交 `9c1fa616bf2b33d50f3426e17f3e90865f2aa7f5` 的 SFB-only EFMSRv2。主干包含 6 个 `AllMEPAGroup`，深度为 `[4, 4, 4, 6, 6, 6]`，合计 30 个 `MoEPreAttention`（MEPA）；每个 group 尾部各有一个 `SpatialFrequencyBlock`（SFB），合计 6 个 SFB。每个 MEPA 内原有 `MultiScaleMoEBlock` 继续使用 `AdaptiveAvgPool2d(1)` 产生三个专家的全局 Gate，相关专家、注意力和参数共享逻辑均未改动。基线的 `forward_features()` 按顺序执行六个 group，不保留跨 group 残差，也不做跨 group 聚合。

## 本次修改

- 新增固定 Haar 方向频率描述器和 `DirectionalFrequencyCrossGroupAggregation`。Haar 仅从路由分支提取 LL/LH/HL/HH 能量及高频/低频比值，不执行 IDWT、不改写主干特征、不引入 wavelet loss，也不增加第三方小波依赖。
- 实现 `uniform`、`channel`、`dwt` 三种 Gate。`uniform` 固定对三个残差增量取等权；`channel` 使用通道统计描述；`dwt` 使用固定 Haar 方向能量描述，并作为默认及正式候选。自适应 Gate 的末层以零初始化，初始路由严格等权；聚合修正由可学习 `gamma=1e-3` 缩放。
- 在 `EFMSR` 增加四个配置键：`cross_group_aggregation`、`cross_group_gate_type`、`cross_group_reduction`、`cross_group_gate_groups`。默认值分别为 `none`、`dwt`、`8`、`6`；`cross_group_aggregation: none` 保持 SFB-only 的 state dict 键和 forward 路径不变。
- 明确不包含 `SpatialMoERouter`、`spatial_moe.py` 或 `spatial_moe_groups`；本版保留的是原始 MEPA 内全局 MoE，而不是第二阶段 Spatial-MoE。

## 当前结构

主干仍为 30 MEPA、6 SFB。启用 `cross_group_aggregation: df_cgaf` 后，六个 group 被组织为 3+3 两阶段：

1. 第一阶段依次得到局部残差增量 `R1=X1-X0`、`R2=X2-X1`、`R3=X3-X2`，第一个独立 CGAF 在 Group 3 后融合 `[R1,R2,R3]`，将小尺度残差修正加到 `X3`；修正后的输出是 Group 4 的真实输入。
2. 第二阶段基于修正后的连续数据流得到 `R4=X4-X3'`、`R5=X5-X4`、`R6=X6-X5`，第二个独立 CGAF 在 Group 6 后融合 `[R4,R5,R6]`，再进入原有末端归一化和重建路径。
3. 两个 CGAF 不共享参数。每个 Gate 以 6 个、每组 30 通道的方式给三个 group 增量分配权重；`dwt`/`channel` 使用 `C/8` 压缩，即正式 `C=180` 时隐藏通道为 22。

正式 DWT 模型共 `14,836,545` 个参数；SFB-only 基线为 `14,757,819`，精确增加 `78,726`，增幅约 `0.533%`，低于 1% 预算。该数字由正式配置实例化测试锁定，不代表 FLOPs、显存或延迟已经完成服务器实测。

## 关键文件

- `basicsr/archs/cross_group_aggregation.py`：新增 `FixedHaarDirectionalEnergy` 与 `DirectionalFrequencyCrossGroupAggregation`，实现固定 Haar 描述、三种 Gate、六通道组路由、1x1 输出投影和残差缩放。
- `basicsr/archs/efmsr_arch.py`：增加四个跨 group 配置键与边界校验；构造两个独立聚合器；将 `forward_features()` 扩展为 3+3 局部残差增量拓扑，同时保留 `none` 的原始 SFB-only 路径。
- `options/train/train_EFMSRv2_SFB_DFCGAF_DWT_AID_x4.yml`：正式 DWT Gate 的 AID x4、单卡 batch 6、420k、L1-only 训练配置。
- `options/train/train_EFMSRv2_SFB_DFCGAF_Uniform_AID_x4.yml`：Uniform Gate 的同协议训练消融配置。
- `options/train/train_EFMSRv2_SFB_DFCGAF_Channel_AID_x4.yml`：Channel Gate 的同协议训练消融配置。
- `options/test/test_EFMSRv2_SFB_DFCGAF_DWT_AID_x4.yml`：正式 DWT checkpoint 的 AID x4 PSNR/SSIM 测试配置。
- `options/test/test_EFMSRv2_SFB_DFCGAF_Uniform_AID_x4.yml`：Uniform Gate checkpoint 的同协议测试配置。
- `options/test/test_EFMSRv2_SFB_DFCGAF_Channel_AID_x4.yml`：Channel Gate checkpoint 的同协议测试配置。
- `tests/test_efmsrv2_cross_group_aggregation.py`：覆盖 Haar 数值契约、奇数尺寸、Gate 归一化与梯度、3+3 数据流、SFB-only 兼容、checkpoint 兼容、参数预算、配置同协议及禁止重新引入 Spatial-MoE。
- `docs/superpowers/specs/2026-07-30-efmsrv2-sfb-df-cgaf-design.md`：经确认的 SFB-only DF-CGAF 设计规格。
- `docs/superpowers/plans/2026-07-30-efmsrv2-sfb-df-cgaf.md`：逐测试、逐提交的实施和服务器验证计划。

## 训练与测试

正式训练配置及启动命令：

```bash
torchrun --nproc-per-node=1 --master-port=4321 basicsr/train.py -opt options/train/train_EFMSRv2_SFB_DFCGAF_DWT_AID_x4.yml --launcher pytorch
```

同协议基线与消融训练命令：

```bash
torchrun --nproc-per-node=1 --master-port=4321 basicsr/train.py -opt options/train/train_EFMSRv2_SFB_AID_x4.yml --launcher pytorch
torchrun --nproc-per-node=1 --master-port=4321 basicsr/train.py -opt options/train/train_EFMSRv2_SFB_DFCGAF_Uniform_AID_x4.yml --launcher pytorch
torchrun --nproc-per-node=1 --master-port=4321 basicsr/train.py -opt options/train/train_EFMSRv2_SFB_DFCGAF_Channel_AID_x4.yml --launcher pytorch
```

正式测试与消融测试命令：

```bash
python basicsr/test.py -opt options/test/test_EFMSRv2_SFB_DFCGAF_DWT_AID_x4.yml
python basicsr/test.py -opt options/test/test_EFMSRv2_SFB_DFCGAF_Uniform_AID_x4.yml
python basicsr/test.py -opt options/test/test_EFMSRv2_SFB_DFCGAF_Channel_AID_x4.yml
python basicsr/test.py -opt options/test/test_EFMSRv2_SFB_AID_x4.yml
```

本地回归命令使用已有 Conda 环境，不需要安装新依赖：

```powershell
conda run -n basicsr python -m pytest tests/test_efmsrv2_cross_group_aggregation.py tests/test_efmsrv2_sfb.py -q
conda run -n basicsr python -m pytest tests -q
```

## 验证结果

- 通过：CGAF 与 SFB 定向回归共 `86 passed in 12.89s`；其中包括本机可用 CUDA 下的 AMP 有限值/梯度检查。
- 通过：正式 DWT 参数计数、SFB-only 默认路径逐键及逐值兼容、3+3 拓扑、Group 4 接收第一阶段修正、三种 Gate 配置同协议、严格/非严格 checkpoint 加载和运行时禁止 Spatial-MoE 检查。
- 全量结果：`100 passed, 1 failed in 13.06s`。唯一失败为 `tests/test_efmsr_all_mepa.py::test_all_mepa_configs_change_only_ablation_fields[options/train/train_EFMSR_x4.yml-options/train/train_EFMSR_AllMEPA_x4.yml]`；相关旧测试和两份旧配置相对隔离基线均未改变，失败由既有 AID/DF2K 协议不一致触发，属于预存失败，不是 DF-CGAF 回归。
- 跳过：本次定向运行没有跳过项。
- 未测量：未进行 AID 服务器训练，尚无本版 PSNR、SSIM 或 LPIPS 结果；也未完成真实原生算子条件下的 FLOPs、峰值显存、吞吐、median/p95 latency profiling。

## 服务器交接

- 必须上传：`basicsr/archs/cross_group_aggregation.py`、`basicsr/archs/efmsr_arch.py`，以及三份 `options/train/train_EFMSRv2_SFB_DFCGAF_{Uniform,Channel,DWT}_AID_x4.yml`。
- 建议上传：`tests/test_efmsrv2_cross_group_aggregation.py`，以及三份 `options/test/test_EFMSRv2_SFB_DFCGAF_{Uniform,Channel,DWT}_AID_x4.yml`，用于服务器冒烟、评估和结果复核。
- 本地专用：`README.md`、`docs/superpowers/specs/2026-07-30-efmsrv2-sfb-df-cgaf-design.md`、`docs/superpowers/plans/2026-07-30-efmsrv2-sfb-df-cgaf.md` 和 `.codex-isolation.json`；它们不参与服务器训练。
- 服务器需删除：无。
- 依赖或构建变化：无；未新增 Python 包、CUDA 扩展或构建文件。服务器仍需按原项目方式提供可用的 `ops_smm`/`smm_cuda`。
- 当前这里只生成同步清单，没有连接服务器、上传文件或删除服务器文件。

## 已知限制与回退

- 质量指标尚未测量：不能声称 DF-CGAF 已提高 PSNR、SSIM 或 LPIPS；DWT 是正式候选，不是已证实优于 SFB-only、Uniform 或 Channel 的结论。
- 本机 `basicsr` 环境为 PyTorch `2.4.0`、CUDA `11.8`，`torch.cuda.is_available()` 为 true，但直接导入 `smm_cuda` 得到 `ModuleNotFoundError`。因此本地测试依赖测试桩完成结构回归，不能替代服务器上真实 `smm_cuda` 的训练和 profiling；服务器开始长训练前应先编译/验证原生扩展并执行短冒烟。
- 保留的上一稳定版本是分支 `codex/20260728-142736-sfb-group-tail-aid-x4`、提交 `9c1fa616bf2b33d50f3426e17f3e90865f2aa7f5`；该版本只有 SFB，不含 CGAF，也不含 Spatial-MoE。更早的 EFMSRv2 快照为 `c611652`。
- 本版提交链为：设计 `de772f54a31e85317d96f9951a35c77d6eeb220d`，实施计划 `2bce87adb12fe80eaa9f255ef0a73e03fe49fc09`，Haar/CGAF/集成/配置/验证提交 `9ac5667` 至 `b39c6035306351d15d65df32f91efd3627f00be5`。回退时优先返回上述 SFB-only 分支或提交；删除当前 worktree 或分支必须另行明确授权。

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
