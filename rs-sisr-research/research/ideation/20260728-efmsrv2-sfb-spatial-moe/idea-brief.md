# EFMSRv2 遥感超分改进 Idea Brief

## 1. 讨论目标

在不改变 x4 遥感超分任务和首轮 `L1-only` 结构消融协议的前提下，改进由 30 个 MEPA 组成的 EFMSRv2，优先提升 PSNR、SSIM，并观察 LPIPS 是否下降，同时增强小目标、规则纹理、道路、建筑轮廓和高频细节的恢复能力。

用户已批准按以下顺序推进：

1. `SFB Group Tail`
2. `Spatially-Adaptive MoE Gate`

本文件只固化已批准的研究结论，不授权修改代码、训练、部署或宣称未测量的收益。

## 2. 基线与约束

- 仓库根目录：`C:\Users\64867\Documents\GitHub\RS-wrok`
- EFMSRv2 代码：`research/EFMSR-codeandpaper/EFMSR-main (1)/EFMSR-main`
- 架构入口：`basicsr/archs/efmsr_arch.py::EFMSR`
- EFMSRv2 配置目标：`depths=[4,4,4,6,6,6]`、`all_mepa=true`，共 30 个 MEPA。
- 放大倍率：x4。
- 首轮正式比较：保持数据集、划分、退化、patch、batch、迭代数、优化器、学习率、EMA、随机种子、GPU 和评价实现一致。
- 首轮损失：仅 L1。感知损失、频域损失和 GAN 损失均属于 `protocol-changing`，不得混入结构消融。
- 指标优先级：PSNR、SSIM、LPIPS、Params、FLOPs、VRAM、median latency、p95 latency。
- LPIPS 方向为越低越好；当前训练日志未记录 LPIPS。
- 不改变 30 个 MEPA 的 W-MSA/SW-MSA 交替、PFA 传递、自定义 SMM CUDA、ConvFFN 和 x4 PixelShuffle，除非后续单独立项。

## 3. 证据快照

### 3.1 code_fact

- `AllMEPAGroup` 将每个原 FDWA/MEPA 对替换为两个 `MEPAOnlyBlock`，偶数位置使用 W-MSA，奇数位置使用 SW-MSA。
- `depths=[4,4,4,6,6,6]` 的总和为 30；每两个 MEPA 共享一个 progressive attention `layer_id`。
- All-MEPA 路径不再调用 `FourierDynamicWindowAttention`、`DynamicFilter` 或 R-IDFM。显式 FFT 频域分支从主干中完全移除。
- 每个 `AllMEPAGroup` 在 `PatchUnEmbed` 后只使用一个 `3×3 Conv`，随后 `PatchEmbed` 并加 group residual。该位置与 SwinFIR 的 SFB group-tail 用法张量接口同构。
- `MultiScaleMoEBlock.gate` 使用 `AdaptiveAvgPool2d(1)`，为每张图产生三个 `[B,3,1,1]` 权重；同一幅图内所有空间位置共用相同专家比例。
- 三个 MEPA 专家使用 3×3、5×5、7×7 BSConv，输出均为 `[B,C,H,W]`，具备直接施加 `[B,3,H,W]` 空间门控的张量条件。
- PFA 的窗口 token 数为 256，后期 top-k 逐步减小至 64、32 和 16；小目标相关性被过早剪枝目前只是分析假设，没有注意力可视化或目标级测量证据。

### 3.2 paper_claim

- EFMSR 论文 Table 4 的轻量消融中，MEPA-only 在 Urban100/Manga109 上为 26.58/31.07 dB，FDWA+MEPA 为 27.01/31.58 dB。该结果支持“MEPA 有效但需要频域互补”，但不能直接当作当前 AID EFMSRv2 的测量结果。DOI：`10.1007/s00371-026-04401-5`。
- SwinFIR 使用 Spatial Frequency Block（SFB）替换 residual group 尾部卷积，空间分支保留局部信息，频域分支提供 image-wide receptive field。论文同时报告纯频域块不如空间+频域组合，支持采用双分支而非纯 FFT。arXiv：`2208.11247`。
- MSDAN 的 EMSSA 使用多尺度池化和不同卷积核生成空间注意力，目标是获得逐位置、多尺度空间信息。DOI：`10.1016/j.knosys.2024.112807`。
- HAM 的 SFIIM/DFSE 面向 RSISR，通过空间分支与幅度-相位频域分支融合恢复高频细节。DOI：`10.1109/TGRS.2025.3605861`。
- FreqFormer 的 FDM/HFRB 使用 DTCWT 分离高低频并恢复高频信息，但依赖 `pytorch_wavelets` 且改动面明显大于 group-tail SFB。DOI：`10.24963/ijcai.2024/81`。
- Rep-Mamba 的 RepConv/LPFM 面向 RSISR 的局部结构与跨尺度融合，但其消融建立在 Mamba/CSSP/LPFM 框架内，不能直接外推到 EFMSRv2。DOI：`10.1109/TGRS.2025.3597745`。

### 3.3 measured_result

- 当前提供的 AID x4 日志在 190k iter 记录最佳 PSNR 31.2090、SSIM 0.8234，200k iter 为 31.2066/0.8234。
- 该日志对应的 YAML 为 `depths=[2,2,2,3,3,3]` 且未设置 `all_mepa=true`，因此它是原始 EFMSR 训练记录，不是 EFMSRv2 的实测 baseline。
- 当前没有可追溯的 EFMSRv2 PSNR、SSIM、LPIPS、Params、FLOPs、VRAM 或 latency 结果。

## 4. 已诊断瓶颈

### B01：All-MEPA 删除了显式频域互补

- 症状：30 个 MEPA 全部在空间域和窗口注意力域工作，原 FDWA 中的 R-IDFM 不再执行。
- 证据：代码路径和 EFMSR 论文 MEPA-only 消融。
- 可能机制：窗口注意力和局部卷积存在低频偏好，规则纹理、重复结构和细边缘缺少稳定的全局频率校正。
- 可能影响：PSNR、SSIM、LPIPS、小目标轮廓和纹理连续性。
- 置信度：高。

### B02：MoE 门控缺少空间选择性

- 症状：每张图只有三个专家权重，背景面积远大于小目标时，小目标不能单独选择更合适的卷积尺度。
- 证据：`MultiScaleMoEBlock.gate` 的 `AdaptiveAvgPool2d(1)` 和 `[B,3,1,1]` 广播路径。
- 可能机制：全局平均将稀疏的小目标响应稀释，导致专家选择主要由大面积背景决定。
- 可能影响：小飞机、车辆、船舶、屋顶边缘等局部结构的 PSNR、SSIM 和 LPIPS。
- 置信度：高。

### B03：progressive top-k 可能过度聚焦

- 症状：后期每个查询只保留少量相关 token，并继续乘以前层 PFA 权重。
- 证据：PFA 源码和 top-k 配置。
- 可能机制：弱但有用的小目标相关性可能被早期剪除后无法恢复。
- 可能影响：小目标完整性与复杂重复纹理。
- 置信度：低到中；缺少注意力可视化和目标级评估，当前不建议优先修改自定义 CUDA/PFA。

## 5. 候选概览

| ID | 候选 | 方向 | 状态 | 一句话机制 |
|---|---|---|---|---|
| I01 | SFB Group Tail | frequency / information flow | survivor | 用局部残差分支和 FFT 全局分支替换 6 个 group-tail 普通卷积。 |
| I02 | Spatially-Adaptive MoE Gate | detail / small target / module refinement | survivor | 将整图三个标量权重改为全局先验与逐像素多尺度 logits 的联合门控。 |
| I03 | HAM SFIIM/DFSE | RSISR frequency | deferred | 通过幅度-相位解耦和空间分支进行遥感空间-频率融合。 |
| I04 | FreqFormer FDM/HFRB | wavelet frequency | killed for first iteration | 使用 DTCWT 分离高低频并注入高频残差。 |
| I05 | Rep-Mamba RepConv/LPFM | local detail / reparameterization | killed for first iteration | 使用重参数卷积和跨尺度状态传播增强局部结构。 |

## 6. 淘汰、合并与延后

### I03：延后

SFIIM 与 I01 都解决频域缺失，但 SFIIM 需要直接学习相位角并在更深位置融合，存在相位环绕、FFT 成本和训练稳定性风险。HAM 的证据与 AID/RSISR 高度匹配，因此不永久淘汰；如果低风险 SFB 能通过消融，可在后续独立比较 `SFB` 与 `DFSE-style frequency branch`。

### I04：首轮淘汰

FDM/HFRB 需要 DTCWT 与额外依赖，并将高低频分解、DFFN 和 attention 组织方式一起引入，难以把收益归因到一个清晰接口。其改动面和训练风险明显高于 I01，不符合首轮最小可证伪改动原则。

### I05：首轮淘汰

本地只有 Rep-Mamba 论文，没有对应可复用代码；RepConv 的收益与 Mamba/CSSP/LPFM 联合结构相关。EFMSRv2 已包含 3/5/7 BSConv、7×7 ConvFFN 和 group-tail 3×3 Conv，直接加入 RepConv 的新增机制较弱且容易重复现有局部建模。

### 合并决策

不在首轮把 I01 和 I02 合成一个模型。只有两者分别相对真正的 EFMSRv2 baseline 独立通过后，才允许测试组合模型，以避免无法归因。

## 7. Survivor I01：SFB Group Tail

### 观察问题与证据

All-MEPA 删除 FDWA/R-IDFM 后缺少显式频域分支；当前 6 个 group-tail 仅用 `3×3 Conv`。EFMSR 论文的 MEPA-only 消融和 SwinFIR 的 group-tail SFB 设计共同支持在该位置恢复空间-频率互补。

### 机制与插入点

保持 30 个 MEPA 不变，将 `AllMEPAGroup.conv` 从普通 `3×3 Conv` 替换为 SFB：

```text
MEPA blocks
  -> PatchUnEmbed [B,C,H,W]
  -> Spatial branch: ResB
  -> Frequency branch: rFFT -> real/imag 1x1 Conv -> iFFT
  -> concat -> 1x1 fusion
  -> PatchEmbed [B,HW,C]
  -> group residual
```

第一版只替换 6 个 `AllMEPAGroup.conv`，不替换 `conv_after_body`，避免同时改变两级残差路径。

### RSISR 相关性

- FFT 分支具备整图感受野，可联系跨区域重复纹理和规则结构。
- 空间 ResB 分支保留小目标轮廓和局部边缘，避免纯频域模块忽略局部贡献。
- 仅在每个 group 尾部执行一次，共 6 次，较适合 180 通道主干。

### 适配差异

该方案不是整段复制 SwinFIR；它把 SFB 适配到 EFMSRv2 的 `PatchUnEmbed/PatchEmbed` group residual 接口，同时保留 PFA 和 30 个 MEPA。这是结构适配，不是名称替换。

### 分析假设

- 质量：PSNR、SSIM 可能上升；若高频误差和过平滑减少，LPIPS 可能下降。
- 效率：Params 小幅增加；FFT 会增加延迟和显存，增长幅度必须实测。
- 新颖性：中等。基础 SFB 已有先例，但其与 All-MEPA/PFA 的组合尚需检索后才能提出正式新颖性结论。

### 风险

- FFT 分支可能放大噪声或伪纹理。
- `rFFT/iFFT` 的 dtype、AMP 和非规则输入尺寸需要单元测试。
- 六个 180 通道 SFB 可能使延迟和 VRAM 增加超过质量收益。

### 隔离消融与证伪条件

- 唯一结构变量：`AllMEPAGroup.conv = Conv3x3` 对比 `SFB`。
- 若固定协议下 PSNR/SSIM 无一致改善，LPIPS 不降或明显恶化，或效率成本超过预设预算，则淘汰。
- 若仅晚期 group 有效，应缩减为后 3 个 group，而不是无条件保留全部 6 个。

### 证据置信度

高：存在直接代码接口、原论文消融和 SwinFIR 同位置先例；具体收益仍未测量。

## 8. Survivor I02：Spatially-Adaptive MoE Gate

### 观察问题与证据

当前 MEPA 的 3/5/7 专家对整幅图只使用三个全局权重。该门控不能区分背景、大结构与稀疏小目标，是当前 MEPA 最直接的结构性限制。

### 机制与插入点

保留三个专家，仅替换 `MultiScaleMoEBlock.gate`：

```text
x [B,C,H,W]
  -> global gate -> global_logits [B,3,1,1]
  -> C/4 projection
       -> native-scale DWConv
       -> 1/2-scale pool + DWConv
       -> 1/4-scale pool + DWConv
       -> 1/8-scale pool + DWConv
     -> upsample + fusion -> spatial_logits [B,3,H,W]

weights = softmax(global_logits + alpha * spatial_logits, dim=1)
output  = x + out_scale * sum_i(weights_i * expert_i(x))
```

`alpha` 建议零初始化，使初始网络退化为接近现有全局 gate 的行为。空间分支借鉴 EMSSA 的多尺度池化思想，但输出改为三个专家 logits，而不是直接生成整通道注意力。

### RSISR 相关性

- 小目标像素可偏向局部 3×3 专家。
- 道路、长边缘和较大建筑可在相应位置偏向 5×5/7×7 专家。
- 全局 logits 保留场景级先验，空间 logits 提供位置级修正，避免完全局部门控产生噪声。

### 适配差异

不是把 EMSSA 直接堆叠到 MEPA 后面，而是把其多尺度空间选择机制改造成 MoE routing logits。改动改变了专家的信息流和选择粒度，具有清晰的可测试差异。

### 分析假设

- 质量：更可能改善小目标区域的 SSIM 和局部结构；若减少局部模糊，LPIPS 可能下降。
- 效率：30 个空间 gate 会增加计算；首个实验可只作用于后三个 group，再根据结果决定是否扩展。
- 新颖性：中到高，但需在正式论文新颖性声明前继续检索 spatially routed multi-scale MoE for RSISR。

### 风险

- 空间 gate 可能塌缩到一个专家或趋近均匀。
- 低分辨率多尺度池化可能损失极小目标。
- 同时修改全部 30 个 gate 会扩大参数和归因难度。
- 插值方式可能引入块状权重边界。

### 隔离消融与证伪条件

- 唯一结构变量：global-only gate 对比 global+spatial gate。
- 必须记录三个专家的平均占用率、空间熵和目标/背景区域权重差异。
- 若 gate 塌缩、训练不稳定、目标区域没有差异化选择，或全图指标与小目标裁剪均无改善，则淘汰。
- 首轮不同时修改 top-k、专家卷积核或损失函数。

### 证据置信度

中高：瓶颈由代码直接确认，EMSSA 提供合理先例；该路由适配本身尚未训练验证。

## 9. 可行性与权衡

| 维度 | I01 SFB Group Tail | I02 Spatially-Adaptive MoE Gate |
|---|---|---|
| 机制强度 | 高：直接补回缺失的空间-频率互补 | 高：直接修复整图统一门控 |
| 证据强度 | 高：EFMSR 消融 + SwinFIR 同位置接口 | 中高：代码瓶颈 + EMSSA 多尺度空间先例 |
| 新颖性潜力 | 中：模块已有，组合与适配需进一步检索 | 中高：EMSSA 到 MoE routing 的实质适配 |
| 实现可行性 | 高：`[B,C,H,W] -> [B,C,H,W]` | 中高：专家输出兼容，但要处理 30 个 gate |
| 质量潜力 | 高，偏频域和纹理 | 高，偏小目标和局部结构 |
| 效率兼容 | 中：6 次全特征 FFT | 中：空间 gate 可能被复制 30 次 |
| 消融清晰度 | 高 | 高，只要不同时改专家和 top-k |

## 10. 基线比较条件

当前不能进行定量 EFMSRv2 对比，原因如下：

- 已提供日志对应原始 EFMSR，而非 `all_mepa=true`。
- 本地 All-MEPA 配置与当前 AID baseline 的数据集、patch、batch 和总迭代数不完全一致。
- 没有 EFMSRv2 LPIPS、复杂度和速度记录。
- 训练仍未完成学习率里程碑后的完整阶段，现有 190k 最佳点不能代表最终性能。

正式比较前必须从同一修复版 SMM CUDA、同一随机种子和同一 AID 配置，从 iter 0 训练真正的 EFMSRv2 baseline。

## 11. 未解决问题

- 需要真正的 EFMSRv2 AID x4 完整训练日志和 checkpoint。
- 需要固定 LPIPS 实现、RGB 范围和评估设备。
- 需要预先设定 Params、FLOPs、VRAM 和 latency 的可接受上限。
- 需要明确小目标评估：目标标注、人工裁剪集或固定 ROI 清单。
- 需要在实施前决定 I01 默认测试全部 6 个 group，还是先测试后 3 个 group；当前推荐先全部 6 个以保持单一、清晰的模块替换。
- I02 的首轮作用范围建议在 I01 完成后单独设计，不在本 brief 中提前固化代码接口。

## 12. 推荐下一动作

进入一个独立的实现设计流程，但只设计 I01 `SFB Group Tail`：

1. 对齐真正的 EFMSRv2 AID x4 baseline 配置。
2. 明确 SFB 的本地实现、初始化、dtype、FFT 和残差接口。
3. 设计 shape、梯度、配置等价性和前向冒烟测试。
4. 设计单变量消融和效率测量。
5. I01 经用户审核和实测后，再为 I02 建立新的实现设计。

## 13. 证据限制

- 所有预期指标方向都是 `analysis_hypothesis`，没有宣称数值提升。
- EFMSR、HAM、SwinFIR、FreqFormer、MSDAN 和 Rep-Mamba 的论文结果来自不同数据集、训练时长和模型规模，不能横向当作 EFMSRv2 的收益估计。
- 当前没有 EFMSRv2 实测日志，限制了瓶颈与训练动态的置信度。
- 当前没有 LPIPS 和小目标专门指标，不能确认原模型的感知质量或小目标恢复程度。
- 未完成全面的新颖性检索，因此只能讨论新颖性潜力，不能作论文新颖性声明。
