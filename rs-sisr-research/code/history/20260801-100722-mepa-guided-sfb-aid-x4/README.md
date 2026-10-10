<!-- CODEX_VERSION_README:START -->

# 当前版本说明

## 版本概览

- 分支：`codex/20260801-100722-mepa-guided-sfb-aid-x4`
- 隔离基线：`9c1fa616bf2b33d50f3426e17f3e90865f2aa7f5`
- 实现提交：`05da742b6671da997d2f663825067e2c1ec04f63`
- 目标：在 EFMSRv2 SFB-only AID x4 基线上增加显式启用、零初始化可回退、可消融并可选择指导梯度回传的 MEPA-Guided Spatial-Frequency Block（MG-SFB）。本版本只完成实现与结构/兼容性验证，尚未完成 AID 训练，不声明 PSNR、SSIM、LPIPS 或视觉质量提升。

## 原有结构

隔离基线采用 `embed_dim=180`、六个 `AllMEPAGroup` 和深度 `[4,4,4,6,6,6]`，总计 **30 个 MEPA、6 个普通 SFB、0 个 FDWA**。每组的数据流为：

```text
X (BNC) -> D 个 MEPAOnlyBlock -> Z (BNC)
        -> PatchUnEmbed(Z) -> SpatialFrequencyBlock
        -> PatchEmbed -> + X
```

每个 MEPA 的 `MultiScaleMoEBlock` 用全局池化 Gate 生成三个 softmax 权重，三个专家分别提供有效 3x3、5x5、7x7 感受野；专家加权和乘以初始化为 0.001 的 `out_scale` 后与输入相加。原版只返回特征，不向组尾暴露 Gate 或专家贡献。普通 SFB 对 `Z` 分别执行两层 3x3 空间残差分支与 `rfft2/irfft2` 频率分支，再以 `1x1 (2C -> C)` 静态融合；它既不知道专家选择，也不知道组残差 `Z-X`。

## 本次修改

- MEPA telemetry：`MultiScaleMoEBlock.forward(..., return_guidance=True)` 从已计算的三个专家输出生成 `[B,6] = [p1,p2,p3,q1,q2,q3]`；`p` 是 Gate 概率，`q` 是按专家响应能量归一化的实际贡献。默认返回合同和 MEPA 输出方程不变，三个专家不会为 telemetry 重算。
- 控制器：新增 `aggregate_mepa_guidance`，将每组 `[B,D,6]` telemetry 的深度均值和总体标准差拼成 `[B,12]`；新增 `MEPAGuidanceController`，联合使用 `Z-X` 的通道残差描述符和专家描述符，输出六个通道组的空间/频率增益。
- 零初始化回退：控制器最后一层权重与偏置为零并受 EFMSR 全局初始化器保护，初始增益为 `1 + tanh(0) = 1`；加载共享 SFB 权重后，MG-SFB 初始输出与 SFB 数值等价。
- Group 集成：只有 `all_mepa_group_tail: mepa_guided_sfb` 请求并传播 telemetry；旧 `conv` 与 `sfb` 构造、调用合同和 state-dict key 保持兼容。
- 可消融控制：新增 `mepa_sfb_num_channel_groups`、`mepa_sfb_guidance_mode` 和 `mepa_sfb_detach_guidance`。`full` 同时使用残差、Gate 和贡献；`gate` 只保留 Gate 的均值/标准差；`contribution` 只保留贡献的均值/标准差；detach 只切断进入控制器的指导梯度，原 MEPA 特征路径仍保持不变。
- 配置：新增 Full、Detach、Gate-only、Contribution-only 四组严格配对的 AID x4 训练与评估配置，保持 seed 10、GT 192、batch 6、L1-only、420k iterations、EMA 0.999 等母配置协议不变。

## 当前结构

正式 Full 配置仍为 `[4,4,4,6,6,6]`，因此当前网络包含 **30 个 MEPA、6 个 MG-SFB、0 个 FDWA**。每组的完整数据流为：

```text
X (BNC)
  -> D 个 MEPAOnlyBlock -> Z (BNC)
       └─ 每个 MEPA 复用已算专家输出，产生 [p1,p2,p3,q1,q2,q3]
          -> stack [B,D,6]
          -> depth mean + population std -> expert_descriptor [B,12]
  -> PatchUnEmbed(Z-X) -> abs + spatial mean -> residual_descriptor [B,C]
  -> controller(residual_descriptor, expert_descriptor)
       -> Linear + GELU + zero-initialized Linear + 1+tanh
       -> 6 组 spatial_gain / spectral_gain -> repeat 到 C 通道
  -> PatchUnEmbed(Z)
       -> spatial_gain * spatial(Z)
       -> spectral_gain * spectral(Z)
       -> concat -> 1x1 fusion
  -> PatchEmbed -> + X
```

Full 的 `mepa_sfb_detach_guidance: false` 允许组尾损失经指导分支回传到 MEPA Gate/专家统计；Detach 设为 `true` 时切断 residual/expert descriptor 的控制器梯度；Gate-only 与 Contribution-only 通过固定宽度掩码保持相同控制器参数形状。四个变体均使用 `embed_dim=180`、六个通道组、controller reduction 8、`resi_connection: '1conv'` 和 x4 pixel-shuffle 重建。

## 关键文件

运行时实现：

- `basicsr/archs/efmsr_arch.py`：修改 `MultiScaleMoEBlock`、`MoEPreAttention`、`MEPAOnlyBlock`、`AllMEPAGroup` 与 `EFMSR`，负责 telemetry、条件返回、组残差/描述符数据流、新 tail 参数校验和零输出层初始化保护。
- `basicsr/archs/sfb.py`：新增 `aggregate_mepa_guidance`、`MEPAGuidanceController`、`MEPAGuidedSpatialFrequencyBlock` 及导出项；保留 `SpatialFrequencyBlock` 的空间、频率和融合子树。

正式训练配置：

- `options/train/train_EFMSRv2_MGSFB_AID_x4.yml`：Full，`guidance_mode: full`、`detach_guidance: false`。
- `options/train/train_EFMSRv2_MGSFB_Detach_AID_x4.yml`：Detach，只有名称和 `detach_guidance: true` 等声明的消融字段不同。
- `options/train/train_EFMSRv2_MGSFB_GateOnly_AID_x4.yml`：Gate-only，`guidance_mode: gate`。
- `options/train/train_EFMSRv2_MGSFB_ContributionOnly_AID_x4.yml`：Contribution-only，`guidance_mode: contribution`。

正式评估配置：

- `options/test/test_EFMSRv2_MGSFB_AID_x4.yml`：Full checkpoint 的 AID x4 PSNR/SSIM 入口。
- `options/test/test_EFMSRv2_MGSFB_Detach_AID_x4.yml`：Detach checkpoint 的配对入口。
- `options/test/test_EFMSRv2_MGSFB_GateOnly_AID_x4.yml`：Gate-only checkpoint 的配对入口。
- `options/test/test_EFMSRv2_MGSFB_ContributionOnly_AID_x4.yml`：Contribution-only checkpoint 的配对入口。

测试与证据：

- `tests/test_efmsrv2_mepa_guided_sfb.py`：覆盖 telemetry 归一化/单次专家求值、聚合、MG-SFB 身份初始化、模块计数、梯度 detach、参数传播、checkpoint 兼容、配置协议和正式配置零输出层。
- `planning-evidence/MG-SFB-FULL/structural-verification.md`：记录环境、命令、40 项 focused 测试、repository suite、参数、FP32 CUDA 延迟/显存和 AMP 停止证据。

本地设计与验收依据：

- `docs/innovation/mepa-guided-sfb/acceptance-criteria.md`：结构、兼容性、效率和实验验收门槛。
- `docs/innovation/mepa-guided-sfb/baseline-architecture.md`：基线拓扑、MEPA/SFB 路径和必须保持的合同。
- `docs/innovation/mepa-guided-sfb/design-brief.json`：候选设计约束和实现摘要。
- `docs/innovation/mepa-guided-sfb/experiment-matrix.yaml`：四个 AID x4 变体及比较矩阵。
- `docs/innovation/mepa-guided-sfb/implementation-plan.md`：批准计划入口和状态摘要。
- `docs/innovation/mepa-guided-sfb/ranked-survivors.json`：创新候选筛选结果。
- `docs/superpowers/plans/2026-08-01-efmsrv2-mepa-guided-sfb.md`：七任务 TDD 实施计划。
- `docs/superpowers/specs/2026-08-01-efmsrv2-mepa-guided-sfb-design.md`：MG-SFB 详细设计规格。

## 训练与测试

四个正式训练命令（均为单卡 AID x4；尚未在本地启动完整训练）：

```bash
torchrun --nproc-per-node=1 --master-port=4321 basicsr/train.py -opt options/train/train_EFMSRv2_MGSFB_AID_x4.yml --launcher pytorch
torchrun --nproc-per-node=1 --master-port=4321 basicsr/train.py -opt options/train/train_EFMSRv2_MGSFB_Detach_AID_x4.yml --launcher pytorch
torchrun --nproc-per-node=1 --master-port=4321 basicsr/train.py -opt options/train/train_EFMSRv2_MGSFB_GateOnly_AID_x4.yml --launcher pytorch
torchrun --nproc-per-node=1 --master-port=4321 basicsr/train.py -opt options/train/train_EFMSRv2_MGSFB_ContributionOnly_AID_x4.yml --launcher pytorch
```

对应 checkpoint 到位后的评估命令：

```bash
python basicsr/test.py -opt options/test/test_EFMSRv2_MGSFB_AID_x4.yml
python basicsr/test.py -opt options/test/test_EFMSRv2_MGSFB_Detach_AID_x4.yml
python basicsr/test.py -opt options/test/test_EFMSRv2_MGSFB_GateOnly_AID_x4.yml
python basicsr/test.py -opt options/test/test_EFMSRv2_MGSFB_ContributionOnly_AID_x4.yml
```

正式结构验证使用 Python 3.10.16、PyTorch 2.5.1+cu121 和 NVIDIA GeForce RTX 4060 Laptop GPU；核心命令为：

```powershell
C:\ProgramData\anaconda3\envs\resshift\python.exe -m py_compile basicsr/archs/efmsr_arch.py basicsr/archs/sfb.py
C:\ProgramData\anaconda3\envs\resshift\python.exe -m pytest tests/test_efmsrv2_mepa_guided_sfb.py tests/test_efmsrv2_sfb.py -q
C:\ProgramData\anaconda3\envs\resshift\python.exe -m pytest -q
```

## 验证结果

- PASS：Python syntax 检查退出 0；focused compatibility suite 为 **40 passed**。
- PASS：正式 Full 配置构造出六个控制器，六个 `output.weight` 和 `output.bias` 均为零；SFB-only 参数量 14,757,819，Full MG-SFB 参数量 14,785,083，增加 27,264（0.184743%），低于 1% 门槛。
- PASS：CUDA FP32、batch 1、LR `[1,3,64,64]`、20 次 warm-up + 100 次测量中，两模型输出有限且无 OOM。MG-SFB 相对 SFB 的 median latency +4.040520%、p95 +4.784778%、peak allocated memory +0.082131%，均低于 15% 门槛。
- PASS：本地真实 `smm_cuda` 扩展的 SMM_AmV 与 SMM_QmK forward/backward operator checks 通过。
- PRE-EXISTING FAILURE：加载本地真实扩展后，repository suite 为 **54 passed, 1 failed**；唯一失败是旧测试 `tests/test_efmsr_all_mepa.py::test_all_mepa_configs_change_only_ablation_fields`，源于未在本版本修改的旧 YAML 配对差异。
- COLLECTION ERROR：未编译/未加入 `smm_cuda` 扩展路径时，根目录 `python -m pytest -q` 在收集 `ops_smm/test_smm_AmV.py` 与 `ops_smm/test_smm_QmK.py` 时因 `smm_cuda` 不可导入而退出 2。
- **AMP GATE FAIL**：SFB 与 Full MG-SFB 均在 AMP warm-up 1 触发 `RuntimeError: B must be float32`；未获得 AMP median、p95、throughput 或显存数据，也没有将其记为通过。
- 因 AMP 协议失败，完整结构验收**未通过**。尚未运行四组 420k AID 训练、独立 checkpoint 评估或统一外部 LPIPS 评估，因此不能声称质量提升、训练稳定性或最终实验胜出。

## 服务器交接

只读 handoff 分析基于隔离基线到实现提交的 Git 差异；分析时状态为 `READY`，唯一未提交项是本地 `.codex-isolation.json`。以下只是同步清单，**没有执行上传、连接、同步或远端删除**。

- 必须上传：`basicsr/archs/efmsr_arch.py`、`basicsr/archs/sfb.py`、`options/train/train_EFMSRv2_MGSFB_AID_x4.yml`、`options/train/train_EFMSRv2_MGSFB_Detach_AID_x4.yml`、`options/train/train_EFMSRv2_MGSFB_GateOnly_AID_x4.yml`、`options/train/train_EFMSRv2_MGSFB_ContributionOnly_AID_x4.yml`。
- 建议上传：`options/test/test_EFMSRv2_MGSFB_AID_x4.yml`、`options/test/test_EFMSRv2_MGSFB_Detach_AID_x4.yml`、`options/test/test_EFMSRv2_MGSFB_GateOnly_AID_x4.yml`、`options/test/test_EFMSRv2_MGSFB_ContributionOnly_AID_x4.yml`、`tests/test_efmsrv2_mepa_guided_sfb.py`，用于服务器冒烟、回归与训练后评估。
- 本地专用：`README.md`、`.codex-isolation.json`、`docs/innovation/mepa-guided-sfb/acceptance-criteria.md`、`docs/innovation/mepa-guided-sfb/baseline-architecture.md`、`docs/innovation/mepa-guided-sfb/design-brief.json`、`docs/innovation/mepa-guided-sfb/experiment-matrix.yaml`、`docs/innovation/mepa-guided-sfb/implementation-plan.md`、`docs/innovation/mepa-guided-sfb/ranked-survivors.json`、`docs/superpowers/plans/2026-08-01-efmsrv2-mepa-guided-sfb.md`、`docs/superpowers/specs/2026-08-01-efmsrv2-mepa-guided-sfb-design.md`、`planning-evidence/MG-SFB-FULL/structural-verification.md`；它们提供版本、隔离、设计与验证记录，不参与服务器训练。
- 服务器需删除：无。
- 依赖与构建变化：无；本地测量使用的编译扩展及临时 build 目录未进入 Git，也不在上传清单中。

## 已知限制与回退

- 质量限制：所有 PSNR、SSIM、LPIPS、视觉质量和收敛收益均未测量；四组 AID x4 实验目前只是已配好的候选，不是实验结论。
- 运行限制：现有 `ops_smm` CUDA 算子要求值张量为 float32，使 SFB 基线与 MG-SFB 都无法完成要求的 AMP protocol；服务器必须先以 FP32 运行，或另行修复并重新验证 AMP，不能沿用这里的 FP32 结果推断 AMP。
- 测试限制：根测试套件依赖本地构建的 `smm_cuda`；即使扩展可用，仍保留一个与本修改无关的旧 YAML parity failure。
- 前一版本与 provenance：隔离基线 `9c1fa616bf2b33d50f3426e17f3e90865f2aa7f5` 和原工作树 `C:\Users\64867\Documents\GitHub\RS-wrok\research\EFMSR-codeandpaper\EFMSR-main (1)\EFMSR-main-worktrees\20260728-142736-sfb-group-tail-aid-x4` 保持不动；本隔离工作树的稳定实现点是 `05da742b6671da997d2f663825067e2c1ec04f63`。
- 代码级回退：配置可立即改回显式 `all_mepa_group_tail: sfb` 使用旧 SFB 路径；要回到修改前版本，以隔离基线 commit 创建/检出独立工作树。移除当前 worktree 或删除分支是破坏性操作，必须另行明确批准；本任务未执行任何回退、移除或删除。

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
