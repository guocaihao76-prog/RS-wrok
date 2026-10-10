# EFMSR 全 MEPA 消融模型设计

## 目标

在 classical EFMSR 的主干中，仅将全部 FDWA 模块替换为 MEPA 模块，形成全 MEPA 消融模型。模型保留 6 个 EFM Residual Group，每组的 MEPA 深度依次为 `(4, 4, 4, 6, 6, 6)`，总计 30 个 MEPA。

该改动用于与原始 `FDWA + MEPA` 架构进行受控消融对比。除被替换的模块类型以及由此产生的显式深度表示外，其余网络结构、超参数和数据流均保持一致。

## 原始架构口径

仓库中的 classical EFMSR 使用 6 个 EFM Residual Group，原始 `depths=(2, 2, 2, 3, 3, 3)`。代码里的每个 `FMBlock` 由以下两个连续子模块组成：

1. FDWA，使用 `shift_size=0`，即普通 Window Multi-Head Self-Attention（W-MSA）。
2. MEPA，使用 `shift_size=window_size // 2`，即 Shifted Window Multi-Head Self-Attention（SW-MSA）。

因此，原模型共有 15 个 FDWA 和 15 个 MEPA，共 30 个注意力子模块。

## 目标架构

目标模型将上述 30 个注意力位置全部实现为 MEPA：

- 原 FDWA 位置替换为 MEPA，并继续使用 `shift_size=0`。
- 原 MEPA 位置仍为 MEPA，并继续使用 `shift_size=window_size // 2`。
- 每组内部严格交替排列非移位 MEPA 与移位 MEPA。
- 六组的显式 MEPA 数量分别为 `4、4、4、6、6、6`。
- 全模型共有 15 个带 W-MSA 的 MEPA 和 15 个带 SW-MSA 的 MEPA。

组内序列为：

```text
MEPA(W-MSA) -> MEPA(SW-MSA) -> MEPA(W-MSA) -> MEPA(SW-MSA) -> ...
```

## 必须保持不变的细节

- 输入浅层 `3x3` 卷积、深层特征提取后的 `3x3` 卷积与图像重建模块不变。
- 6 个 EFM Residual Group 的组边界不变。
- 每组末尾的 patch unembed、`3x3` 卷积、patch embed 和组级残差连接不变。
- 每个注意力位置的可学习 layer scale 初始值保持 `1e-4`。
- 原两个子模块位置各自的残差计算顺序保持不变。
- 两条 Progressive Focused Attention 状态链保持独立：非移位 MEPA 使用第一条状态链，移位 MEPA 使用第二条状态链。
- `embed_dim=180`、`window_size=16`、每组 `num_heads=6`、`mlp_ratio=2`、`conv_ffn_kernel_size=7`、`qkv_bias=True` 等 classical EFMSR 参数不变。
- MEPA 内部的 MS-MoE、QKV、LePE、WindowAttention、ConvFFN、归一化层和残差计算不变。
- `num_topk` 保持原始 15 级筛选计划，不扩展为 30 级。每一对相邻的非移位 MEPA 与移位 MEPA共享同一个 `layer_id` 和同一个 `topk` 值，严格复现原 `FDWA + MEPA` 对的编号关系。
- 上采样倍率、PixelShuffle 重建路径、RGB 均值、图像 padding 与裁剪逻辑不变。
- 数据集、损失函数、优化器、学习率调度、随机种子和验证指标不因本次架构消融而改变。

## 配置与实验隔离

新增独立的全 MEPA x4 训练和测试配置，不覆盖原始 EFMSR 配置。新配置使用能够明确标识消融模型的实验名，并将 `depths` 设置为 `[4, 4, 4, 6, 6, 6]`。

训练配置不得加载原 EFMSR 的预训练主干，因为模块类型和参数键已改变。训练从随机初始化开始，避免部分加载导致消融条件不透明。测试配置指向全 MEPA 实验产生的 checkpoint，并严格加载该模型权重。

## 实现边界

架构类应通过一个明确的模型变体参数或独立注册名称选择全 MEPA 路径，使原始 EFMSR 仍可按现有配置构造。不得直接破坏原始模型，以便同一仓库能复现实验组和对照组。

全 MEPA 路径中的 `depths` 表示单个 MEPA 子模块数量；原始 EFMSR 路径中的 `depths` 仍表示 `FMBlock` 数量。实现中必须清楚记录这一区别，并验证每组数量。

全 MEPA 路径的每组深度必须为偶数。组内第 `i` 个 MEPA 的窗口位移由 `i % 2` 决定，而 PFA 层号按 `i // 2` 递增。跨组的全局 `layer_id` 增量为该组 MEPA 深度的一半，因此 `(4, 4, 4, 6, 6, 6)` 仍对应原始的 15 级 `num_topk`。

## 验证标准

1. 使用全 MEPA 配置构造模型后，6 组模块数量精确等于 `(4, 4, 4, 6, 6, 6)`。
2. 模型中 `MoEPreAttention` 实例总数为 30，主干中 `FourierDynamicWindowAttention` 实例数为 0。
3. 30 个 MEPA 的 `shift_size` 严格交替为 `0, 8, 0, 8, ...`，总计 15 个 W-MSA 和 15 个 SW-MSA。
4. 两条 attention state 链仍分别贯穿对应奇偶位置，前向传播接口无状态错配。
5. 每对相邻 MEPA 共享同一 `layer_id/topk`，30 个 MEPA 映射到原始 15 级 `num_topk`，每组的编号跨度分别为 `(2, 2, 2, 3, 3, 3)`。
6. 固定随机种子后，CPU 或可用设备上的小尺寸输入可完成一次前向传播，输出空间尺寸等于输入尺寸乘以上采样倍率。
7. 原始 EFMSR 配置仍能成功构造，模块数量与修改前一致。
8. YAML 能被 BasicSR 配置解析器读取，训练配置不引用原始预训练权重，测试配置引用全 MEPA checkpoint。

## 非目标

- 不调整 MS-MoE 专家结构或专家数量。
- 不改变通道数、窗口大小、注意力头数或 `num_topk` 策略。
- 不调整训练数据、训练轮数、损失或优化器。
- 不声称该消融模型会提升 PSNR、SSIM、LPIPS、参数量或速度；这些结论只能由后续可复现实验产生。
