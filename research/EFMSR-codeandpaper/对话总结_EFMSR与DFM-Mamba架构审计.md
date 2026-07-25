# 对话总结：EFMSR 与 DFM-Mamba 架构审计

> 更新时间：2026-07-25  
> 工作目录：`C:\Users\64867\Documents\超分论文`  
> 说明：本文档汇总当前对话中已经核验的代码事实、论文结论、实验建议和待办事项。架构判断以实际代码为准；尚未完成的实验不作为性能结论。

## 1. 核心结论

- EFMSR 不是基于 MambaIR 开发的。其工程框架来自 BasicSR，网络主体属于窗口 Transformer，渐进聚焦注意力直接采用 PFT-SR；MambaIR 仅用于其分块测试代码。
- EFMSR 的 `depths=[2,2,2,3,3,3]` 不能与 MambaIR 的 `[6,6,6,6,6,6]` 直接按数组求和比较。一个 EFMSR `FMBlock` 内含 FDWA 和 MEPA 两个完整子块，15 个 FMBlock 实际包含 30 个窗口注意力单元。
- 用户当前模型保留 MambaIR 的 SS2D/VSSBlock 主干，主要创新是仅对 Mamba 主路径新生成的细节残差进行 Haar DWT 高频调制，再以近零、门控形式注回主干。
- EFMSR 处理的是 Transformer 块内的完整窗口特征；用户模型处理的是 `Mamba输出−组输入` 的细节残差，这是两种方法最重要的结构区别。
- 当前用户代码尚未显式实现“LL 低频引导高频调制”，且频率分支的 IDWT 输出并非严格的纯高频修正，论文表述需要与代码对齐。

## 2. 当前涉及的主要文件

### 2.1 EFMSR

- 论文：`C:\Users\64867\Downloads\EFMSR.pdf`
- 仓库：`C:\Users\64867\Downloads\EFMSR-main (1)\EFMSR-main`
- 主架构：`C:\Users\64867\Downloads\EFMSR-main (1)\EFMSR-main\basicsr\archs\efmsr_arch.py`
- PFA 注意力：`C:\Users\64867\Downloads\EFMSR-main (1)\EFMSR-main\basicsr\archs\pfa.py`
- BasicSR 模型封装：`C:\Users\64867\Downloads\EFMSR-main (1)\EFMSR-main\basicsr\models\efmsr_model.py`
- ×4 训练配置：`C:\Users\64867\Downloads\EFMSR-main (1)\EFMSR-main\options\train\train_EFMSR_x4.yml`

### 2.2 用户当前模型

- 当前最终候选架构：
  `C:\Users\64867\Desktop\实验结果最新\真实对比\ours6_all_dwt_fullfuture\mambair_arch_ours6new.py`
- 对应训练配置：
  `C:\Users\64867\Desktop\实验结果最新\真实对比\ours6_all_dwt_fullfuture\train_MambaIR_SR_x4_all_dwt1 - 副本.yml`
- 原始 MambaIR 对照代码：
  `C:\Users\64867\Documents\超分论文\paper_results\benchmark\sources\mambair_arch.py`

> 注意：目录名包含 `fullfuture`，但当前 `ours6new` 代码实际采用的是 detail-residual 路径。最终论文和实验记录应以 checkpoint 真正加载的架构文件为准。


### 3.3 论文第二章

用户已要求在第二章“遥感图像超分辨率方法”中加入 VDSR 叙述，并尽量不改变其他内容。当前尚未提供或修改具体论文源文件。

## 4. EFMSR 的开发基础

### 4.1 工程基础

EFMSR 仓库明确说明其代码建立在 BasicSR 上。训练流程、数据集、损失、指标、模型注册和 checkpoint 管理均采用 BasicSR。

### 4.2 网络基础

EFMSR 论文明确称其基于 Transformer framework。其技术来源包括：

| 组成 | 技术来源或谱系 |
|---|---|
| 训练框架 | BasicSR |
| 浅层卷积—深层残差组—PixelShuffle | SwinIR 等经典 SR Transformer 范式 |
| 窗口与移位窗口注意力 | Swin Transformer / SwinIR |
| Progressive Focused Attention | PFT-SR |
| CAB 通道注意力 | RCAN / HAT 技术谱系 |
| ConvFFN、LePE | 卷积增强 Transformer |
| StarReLU | MetaFormer 系列 |
| BSConvU | BSConv |
| 分块测试 | 发布代码注明 modified from MambaIR |

EFMSR 不使用 SS2D、Selective Scan、VSSBlock 或 Mamba 状态空间主干。

## 5. EFMSR 整体架构

EFMSR ×4 配置为：

```text
embed_dim = 180
depths = [2,2,2,3,3,3]
总 FMBlock = 15
window_size = 16
训练数据 = DF2K
训练迭代 = 250000
损失 = L1
×4 模型从 ×2 checkpoint 初始化
```

整体路径：

```text
LR RGB image
     |
     v
+--------------+
| 3x3 Conv     |  浅层特征 F0
+--------------+
     |
     v
+===============================================+
| EFMGroup 1, depth=2                           |
|   FMBlock -> FMBlock -> 3x3 Conv -> Group Skip|
+===============================================+
     |
     v
   EFMGroup 2, depth=2
     |
     v
   EFMGroup 3, depth=2
     |
     v
   EFMGroup 4, depth=3
     |
     v
   EFMGroup 5, depth=3
     |
     v
   EFMGroup 6, depth=3
     |
     v
  LayerNorm
     |
     v
  3x3 Conv
     |
     +-------- shallow feature skip
     |
     +-------- 代码中额外注入重复扩展的原始 RGB 特征
     |
     v
Conv + PixelShuffle
     |
     v
  SR image
```

## 6. EFMSR 的 FMBlock

一个 FMBlock 包含 FDWA 和 MEPA 两个完整子块：

```text
输入 X
  |
  v
+-------------------------------------------------------+
|                       FDWA                            |
|                                                       |
|  LayerNorm                                            |
|      |                                                |
|      +-----------> CAB --------------------+           |
|      |                                      | ×0.01   |
|      v                                      |           |
|  Window Partition                          |           |
|      |                                      |           |
|  rFFT2 -> Dynamic Complex Filter            |           |
|      |                                      |           |
|  Real-Imag Interaction -> irFFT2            |           |
|      |                                      |           |
|  Q,K,V + LePE                               |           |
|      |                                      |           |
|  Progressive Focused Window Attention       |           |
|      |                                      |           |
|      +---------------------> (+) <-----------+           |
|                               ^                       |
|                               | shortcut X            |
|                               v                       |
|                            ConvFFN                    |
+-------------------------------------------------------+
  |
  | + scale1 × X，scale1 初始值约 1e-4
  v
中间特征 Y
  |
  v
+-------------------------------------------------------+
|                       MEPA                            |
|                                                       |
|  LayerNorm                                            |
|      |                                                |
|      v                                                |
|   MS-MoE                                              |
|      +--> Expert 3x3 --×w1--+                        |
|      +--> Expert 5x5 --×w2--+--> 加权融合            |
|      +--> Expert 7x7 --×w3--+                        |
|      |                                                |
|      +--> Y + 0.001 × MoE(Y)                          |
|      |                                                |
|      v                                                |
|  Q,K,V + LePE                                         |
|      |                                                |
|  Shifted-Window Progressive Attention                 |
|      |                                                |
|  Residual + ConvFFN                                   |
+-------------------------------------------------------+
  |
  | + scale2 × Y，scale2 初始值约 1e-4
  v
输出 Z
```

因此：

```text
15 个 FMBlock
= 15 个 FDWA
+ 15 个 MEPA
= 30 个窗口注意力单元
+ 30 个 ConvFFN
+ 15 次 Fourier 动态滤波
+ 15 次 MS-MoE
```

## 7. EFMSR 的巧妙设计

### 7.1 单个块的信息密度高

EFMSR 将功能明确拆分：

```text
Dynamic Fourier Filter
    └── 处理频谱和纹理分布

Window Attention
    └── 处理窗口内 token 关系

Progressive Focused Attention
    └── 复用前层注意力并逐步缩小候选集合

CAB
    └── 选择重要通道

MS-MoE
    └── 选择 3x3 / 5x5 / 7x7 感受野

ConvFFN
    └── 补充局部空间变换
```

### 7.2 非移位与移位窗口交替

FDWA 使用非移位窗口，MEPA 使用半窗口移位。这使网络在少量 FMBlock 内即可建立跨窗口联系。

### 7.3 PFA 跨层聚焦

PFA 保存当前注意力值和 Top-k 索引，下一层只在保留位置上继续计算，并逐层缩小候选集合：

```text
第1层: [1 2 3 4 5 6 7 8]
                    |
                    v
第2层: [1   3 4     7 8]
                    |
                    v
第3层: [    3       7  ]
```

### 7.4 多尺度专家位于注意力之前

MS-MoE 先根据输入选择 3×3、5×5、7×7 局部感受野，再将增强后的特征送入注意力。

### 7.5 后半部分更深

`[2,2,2,3,3,3]` 将更多计算分配到后半部分细节重建阶段，而不是平均分配。

### 7.6 训练条件更有利

EFMSR 使用 DF2K，并从 ×2 checkpoint 初始化 ×4 模型。因此其性能不能只归因于结构：

```text
EFMSR 结果
= 网络结构
+ 更大训练数据
+ ×2 到 ×4 迁移学习
+ 训练协议
```

## 8. 用户当前模型架构

主要配置：

```text
embed_dim = 180
depths = [6,6,6,6,6,6]
总 VSSBlock = 36
d_state = 16
freq_mode = dwt
freq_layers = all
训练数据 = AID
训练迭代 = 420000
损失 = L1
无预训练网络
```

一个 VSSBlock：

```text
输入 X
  |
  v
LayerNorm
  |
  v
+--------------------------------------+
|                SS2D                  |
|                                      |
|   水平正向 Scan ----------------+    |
|   水平反向 Scan ----------------+    |
|   垂直正向 Scan ----------------+--> 融合
|   垂直反向 Scan ----------------+    |
+--------------------------------------+
  |
  v
SS2D输出 + skip_scale1 × X
  |
  v
LayerNorm
  |
  v
CAB
  |
  v
CAB输出 + skip_scale2 × 中间特征
  |
  v
输出
```

一个 ResidualGroup：

```text
组输入 X
  |
  v
+-----------------------------------+
| VSSBlock 1                        |
| VSSBlock 2                        |
| VSSBlock 3                        |
| VSSBlock 4                        |
| VSSBlock 5                        |
| VSSBlock 6                        |
+-----------------------------------+
  |
  v
Mamba 主路径输出 S
  |
  +---------------------------+
  | detail = S - X            |
  |        |                  |
  |        v                  |
  |      Haar DWT             |
  |        |                  |
  |   +----+----------------+ |
  |   |    |      |         | |
  |  LL   LH     HL        HH |
  |   |    |      |         | |
  |   |    +------v---------+ |
  |   |       高频卷积处理    |
  |   |          |            |
  |   |       三级门控         |
  |   |          |            |
  |   +-------> IDWT           |
  |              |             |
  |       enhanced_detail      |
  |              |             |
  +---------> S + enhanced_detail
                 |
                 v
              3x3 Conv
                 |
                 v
              (+) X
                 |
                 v
              组输出
```

## 9. 用户模型相对原始 MambaIR 的改动

1. 新增 `DetailFrequencyEnhance`。
2. 计算 Mamba/VSS 主路径新生成的细节残差：

   \[
   D=F_{\mathrm{Mamba}}-F_{\mathrm{input}}.
   \]

3. 对细节残差执行 Haar DWT。
4. 对 `LH/HL/HH` 高频子带进行深度卷积处理。
5. 使用标量、通道和空间三级门控。
6. 在组尾卷积之前注入增强细节。
7. 使用 Bicubic ×4 作为全局输出基底。
8. 对重建相关卷积进行近零初始化。

## 10. EFMSR 与用户模型的本质区别

```text
EFMSR：
完整 Transformer 窗口特征
→ FFT 动态复数滤波
→ 窗口注意力
→ 更新完整特征

用户模型：
Mamba 主路径新增细节残差
→ Haar DWT
→ 高频子带调制
→ 低扰动注回主路径
```

| 对比项 | EFMSR | 用户模型 |
|---|---|---|
| 主干 | Transformer | Mamba / SSM |
| 长程算子 | 窗口注意力与 PFA | 四方向 Selective Scan |
| 频率变换 | 窗口 rFFT2 / irFFT2 | Haar DWT / IDWT |
| 处理对象 | 完整窗口特征 | 主路径新增细节残差 |
| 自适应机制 | 动态复数滤波器路由 | 标量、通道、空间门控 |
| 频率模块次数 | 15 | 6 |
| 方向性 | 无显式 LH/HL/HH 语义 | 显式方向子带 |
| 输出基底 | 浅层特征及额外 RGB 注入 | Bicubic 全局残差 |

## 11. 已发现的代码与论文差异

### 11.1 EFMSR 的 MoE Softmax 未执行

论文和结构图中的 Gate 包含 Softmax，但发布代码将其放进了注释：

```python
nn.Conv2d(hidden_dim, 3, 1),  # ... nn.Softmax(dim=1)
```

因此实际三个专家权重：

- 不保证为正；
- 不保证总和为 1；
- 与论文公式不完全一致。

参考位置：
`C:\Users\64867\Downloads\EFMSR-main (1)\EFMSR-main\basicsr\archs\efmsr_arch.py:495`

### 11.2 EFMSR 额外注入 RGB 特征

论文主要描述浅层特征与深层特征相加，但代码在重建前还执行：

```python
x = x + torch.repeat_interleave(
    skip,
    repeats=self.embed_dim // 3,
    dim=1
)
```

即把归一化 RGB 输入重复扩展到 180 通道后再次加入。

### 11.3 用户代码“不降采样”的说法不准确

Haar DWT 生成 \(H/2\times W/2\) 子带。更准确的说法是：

> 不采用可学习的跨尺度降采样路径，而使用可逆、临界采样的 Haar 小波分解。

### 11.4 当前代码没有显式 LL 引导高频

当前实现中：

- LL 不进入高频卷积；
- LL 不参与空间门生成；
- LL 不参与专家权重生成；
- LL 只原样参与 IDWT；
- 通道门来自完整 detail；
- 空间门来自 `LH/HL/HH`。

因此当前适合表述为：

> 保留 LL，仅调制 LH、HL、HH 高频子带并联合重建。

不宜直接写：

> 使用低频上下文引导高频子带调制。

### 11.5 当前注入不是严格纯高频

当前代码采用：

```text
IDWT(LL, LH', HL', HH')
```

频率分支输出仍含保留的 LL 和原始高频成分。严格纯高频修正应使用：

```text
IDWT(0, ΔLH, ΔHL, ΔHH)
```

## 12. 深度消融建议

当前 `[6,6,6,6,6,6]` 是继承 MambaIR 的经典配置，尚无实验表明用户方法必须使用 36 个 VSSBlock。

建议保持其他训练条件完全一致，测试：

| 版本 | depths | 总 VSSBlock | 目的 |
|---|---|---:|---|
| 当前基准 | `[6,6,6,6,6,6]` | 36 | 完整模型 |
| 均匀缩减 | `[4,4,4,4,4,4]` | 24 | 检查整体冗余 |
| 后深前浅 | `[3,3,4,4,5,5]` | 24 | 模仿后期容量倾斜 |
| 更轻量 | `[2,2,3,3,4,4]` | 18 | 检查效率下界 |
| 保守缩减 | `[4,4,5,5,6,6]` | 30 | 小幅降低深度 |

优先建议测试：

```text
[3,3,4,4,5,5]
```

控制变量包括：

- `embed_dim=180`；
- 相同随机种子；
- 相同数据集；
- 相同 batch size；
- 相同总迭代；
- 相同优化器和学习率；
- 相同 DWT 位置；
- 相同验证脚本；
- 相同 PSNR、SSIM、LPIPS 计算协议。

## 13. 推荐的结构改进

不建议将 EFMSR 的 FFT 或窗口注意力直接复制进 Mamba 主干。更适合当前论文主线的是“LL 条件化的多尺度高频专家”：

```text
detail = Mamba_out - group_input
                  |
                  v
               Haar DWT
                  |
       +----------+----------+
       |                     |
      LL              H = [LH,HL,HH]
       |                     |
       |          +----------+----------+
       |          |          |          |
       |       DWConv3x3  DWConv5x5  Dilated3x3
       |          |          |          |
       |          +-----+----+----------+
       |                |
       |       Softmax expert gate
       |                |
       |                v
       |             Delta-HF
       |                |
       +--------------> IDWT
                        |
                        v
              pure detail correction
```

门控可由 LL 和高频统计共同生成：

\[
w=\operatorname{Softmax}
\left(
\operatorname{MLP}
\left[
\operatorname{GAP}(LL),
\operatorname{GAP}(|H|)
\right]
\right),
\]

\[
\Delta H=w_1E_{3\times3}(H)
+w_2E_{5\times5}(H)
+w_3E_{\mathrm{dilated}}(H),
\]

\[
\Delta D=\operatorname{IDWT}(0,\Delta LH,\Delta HL,\Delta HH),
\]

\[
Y=S+\alpha\Delta D.
\]

这一设计可以同时实现：

- LL 条件化高频调制；
- 多尺度高频专家；
- 纯高频注入；
- 低扰动残差级设计；
- 与 EFMSR 完整特征 Fourier 融合的明确区别。

## 14. 建议的实验顺序

```text
当前模型 [6,6,6,6,6,6]
          |
          +-------------------------------+
          |                               |
          v                               v
深度消融                         模块消融
[4,4,4,4,4,4]                  当前深度 + 纯高频 IDWT
[3,3,4,4,5,5]                  当前深度 + LL 引导门控
[2,2,3,3,4,4]                  当前深度 + HF-MoE
          |                               |
          +---------------+---------------+
                          |
                          v
             选择性能/计算量最优组合
                          |
                          v
        例如 [3,3,4,4,5,5] + 轻量 HF-MoE
                          |
                          v
       完整训练 + PSNR/SSIM/LPIPS/FLOPs/延迟
```

推荐严格按以下顺序控制变量：

1. 只做深度消融；
2. 只测试纯高频 IDWT；
3. 只加入 LL 引导门控；
4. 只加入轻量多尺度高频专家；
5. 最后组合各项最优设计。

## 15. 不建议直接照搬的设计

### 15.1 不建议在完整 Mamba 特征上加入 FFT DynamicFilter

这会削弱论文的核心区别：

> 频率模块只作用于主干新增细节残差，而不是完整特征。

### 15.2 不建议在 Mamba 主干中加入窗口注意力

SS2D 已具备四方向长程传播。加入窗口注意力会增加显存、延迟和方法复杂度，并使模型定位转向 Mamba–Transformer 混合结构。

### 15.3 不建议同时减少深度并增加多个新模块

如果同时减少深度、增加 MoE、修改门控并加入跨组传播，将无法确定性能变化来源。



