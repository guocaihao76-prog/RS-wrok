# EBSFFormer 方法章节（优化稿 v1）

> 本稿依据当前最终配置、模型代码与 Figure 1–3 规划编写。公式编号在转入 Word 或 LaTeX 时统一更新；文中的 `[待编号]` 与 `[AUTHOR]` 为投稿前核验标记。

## 3 方法

### 3.1 问题定义

给定低分辨率遥感图像 $\mathbf{x}\in\mathbb{R}^{B\times3\times H\times W}$，单图像超分辨率模型学习从 $\mathbf{x}$ 到高分辨率图像 $\mathbf{y}\in\mathbb{R}^{B\times3\times sH\times sW}$ 的映射。本文研究固定放大倍率 $s=4$ 的非盲重建任务，其退化过程可写为

$$
\mathbf{x}=\mathcal{D}_{4}(\mathbf{y}),
\qquad
\widehat{\mathbf{y}}=\mathcal{F}_{\theta}(\mathbf{x}),
\tag{1}
$$

其中，$\mathcal{D}_{4}(\cdot)$ 表示实验协议规定的 $\times4$ 下采样过程，$\mathcal{F}_{\theta}(\cdot)$ 表示参数为 $\theta$ 的 EBSFFormer。模型需要在相同特征流中处理局部方向边缘、跨区域结构关系和下采样后衰减的频率成分。本文不把这三类信息分配给相同形式、不同核尺寸的并行分支，而是先以职责分化专家形成结构来源不同的响应，再将专家行为传递给组尾空间—频率模块。

### 3.2 总体架构

EBSFFormer 的总体结构如图 1 所示。模型沿用 SwinIR 式浅层特征提取、六组深层 Transformer 主干和 PixelShuffle 重建框架 [9]，通道维度设为 $C=180$。给定经过均值归一化的输入 $\bar{\mathbf{x}}$，首先使用 $3\times3$ 卷积提取浅层特征：

$$
\mathbf{F}_{0}=\mathcal{H}_{\mathrm{shallow}}(\bar{\mathbf{x}}).
\tag{2}
$$

随后，$\mathbf{F}_{0}$ 经 patch embedding 转换为 token 表示 $\mathbf{X}_{0}$，并依次送入六个深层特征组。各组深度为

$$
[D_1,D_2,D_3,D_4,D_5,D_6]=[4,4,4,6,6,6],
\tag{3}
$$

全网共包含 30 个 RDEM–PFA–ConvFFN 单元。令第 $g$ 组的输入为 $\mathbf{X}_{g-1}$，并令 $\mathbf{X}_{g,0}=\mathbf{X}_{g-1}$。第 $i$ 个单元按以下顺序计算：

$$
(\widetilde{\mathbf{X}}_{g,i},\mathbf{t}_{g,i})
=\operatorname{RDEM}\!\left(\operatorname{LN}(\mathbf{X}_{g,i-1})\right),
\tag{4}
$$

$$
\mathbf{X}^{a}_{g,i}
=\mathbf{X}_{g,i-1}
+\operatorname{PFA}_{g,i}(\widetilde{\mathbf{X}}_{g,i}),
\tag{5}
$$

$$
\mathbf{X}_{g,i}
=\mathbf{X}^{a}_{g,i}
+\operatorname{ConvFFN}\!\left(\operatorname{LN}(\mathbf{X}^{a}_{g,i})\right).
\tag{6}
$$

RDEM 位于窗口注意力之前，同时输出增强特征 $\widetilde{\mathbf{X}}_{g,i}$ 和六维专家行为 $\mathbf{t}_{g,i}$。PFA 交替采用常规窗口和移位窗口计算，并保留局部位置增强；ConvFFN 完成后续通道变换。PFA、局部位置增强和 ConvFFN 沿用现有骨干设计，本文不将其作为新增机制。`[AUTHOR：补充并核验 PFA 的原始出处及引用编号。]`

完成 $D_g$ 个单元后，记组尾处理前的特征为

$$
\mathbf{F}^{\mathrm{pre}}_{g}
=\mathcal{P}^{-1}(\mathbf{X}_{g,D_g}),
\tag{7}
$$

其中，$\mathcal{P}(\cdot)$ 和 $\mathcal{P}^{-1}(\cdot)$ 分别表示 patch embedding 与 patch unembedding。组内 RDEM 行为经组级专家行为描述符（Group-level Expert Behavior Descriptor，GEBD）聚合为 $\mathbf{b}_{g}$。专家行为引导的空间—频率协同块（Expert-Behavior-Guided Spatial–Frequency Collaboration Block，EB-SFCB）联合 $\mathbf{F}^{\mathrm{pre}}_{g}$、组残差和 $\mathbf{b}_{g}$ 产生组尾特征，最终通过组级残差得到

$$
\mathbf{X}_{g}
=\mathbf{X}_{g-1}
+\mathcal{P}\!\left(
\operatorname{EB\text{-}SFCB}
(\mathbf{F}^{\mathrm{pre}}_{g},\boldsymbol{\Delta}_{g},\mathbf{b}_{g})
\right),
\tag{8}
$$

$$
\boldsymbol{\Delta}_{g}
=\mathcal{P}^{-1}(\mathbf{X}_{g,D_g}-\mathbf{X}_{g-1}).
\tag{9}
$$

式（9）的 $\boldsymbol{\Delta}_{g}$ 用于描述当前组在 EB-SFCB 之前已经产生的特征变化，它与式（8）直接连接组输入和组输出的残差旁路含义不同。

经过六个深层特征组后，模型对 token 特征执行层归一化和 patch unembedding，并通过 $3\times3$ body 卷积与浅层特征相加：

$$
\mathbf{F}_{\mathrm{body}}
=\mathcal{H}_{\mathrm{body}}
\!\left[\mathcal{P}^{-1}(\operatorname{LN}(\mathbf{X}_{6}))\right]
+\mathbf{F}_{0}.
\tag{10}
$$

重建前，模型将归一化 LR 图像的三个通道各重复 $C/3=60$ 次，形成无参数的通道扩展 $\mathcal{R}(\bar{\mathbf{x}})\in\mathbb{R}^{B\times C\times H\times W}$，并加入 body 特征：

$$
\mathbf{F}_{\mathrm{rec}}
=\mathbf{F}_{\mathrm{body}}+\mathcal{R}(\bar{\mathbf{x}}).
\tag{11}
$$

最后，重建头先将 180 通道特征映射到 64 通道，再通过两级 PixelShuffle $\times2$ 完成总倍率为 $\times4$ 的上采样，并使用末端 $3\times3$ 卷积输出 RGB 图像：

$$
\widehat{\mathbf{y}}
=\mathcal{H}_{\mathrm{rec}}(\mathbf{F}_{\mathrm{rec}}).
\tag{12}
$$

图 1 中的实线表示参与重建的特征流，虚线表示由 RDEM 输出、经 GEBD 和 EBGC 传递的专家行为指导流。两类箭头对应不同张量，不能把虚线理解为另一条图像重建分支。

### 3.3 职责分化专家混合器

常见多分支专家仅通过卷积核尺度区分路径，算子机制仍然相近。RDEM 从处理方式而非单纯核尺寸出发设置方向细节专家（Directional Detail Expert，DDE）、低秩上下文专家（Low-Rank Context Expert，LRCE）和多尺度结构专家（Multi-Scale Structure Expert，MSSE）。三种名称表示预先设定的结构职责，不代表网络已经通过语义分析证明了专家专门化。RDEM 的结构及其行为输出如图 2 所示。

令 $\mathbf{M}\in\mathbb{R}^{B\times C\times H\times W}$ 为层归一化后并恢复为空间布局的输入特征。全局内容路由器（Global Content Router，GCR）只根据当前内容特征生成样本级路由概率：

$$
\boldsymbol{\pi}
=\operatorname{Softmax}
\left[
\mathbf{W}_{2}^{r}
\,\delta\!\left(
\mathbf{W}_{1}^{r}\operatorname{GAP}(\mathbf{M})
\right)
\right],
\qquad
\boldsymbol{\pi}=[\pi_d,\pi_c,\pi_s]\in\mathbb{R}^{B\times3},
\tag{13}
$$

其中，$\mathbf{W}_{1}^{r}$ 和 $\mathbf{W}_{2}^{r}$ 为 $1\times1$ 投影，通道变化为 $180\rightarrow22\rightarrow3$，$\delta(\cdot)$ 表示 ReLU。最终模型的 GCR 不读取组恢复进度，也不使用 Top-$k$、稀疏分发或负载均衡损失。三个专家在每次前向传播中均参与计算，$\boldsymbol{\pi}$ 只控制稠密融合比例。

为简化表达，记 $\phi(\cdot)$ 为 GELU，$\mathcal{C}^{\Omega}_{d}(\cdot)$ 为卷积核形状为 $\Omega$、膨胀率为 $d$ 的深度卷积，$[\cdot\|\cdot]$ 为通道拼接，$\mathcal{P}^{\mathrm{in}}_{k}$ 和 $\mathcal{P}^{\mathrm{out}}_{k}$ 分别为第 $k$ 个专家的 $1\times1$ 降维与恢复投影。省略下标 $d$ 时，膨胀率取 1。三个专家均先将通道数由 180 压缩到 22，再恢复到 180。

DDE 使用相互正交的条带深度卷积处理横向和纵向连续结构。其计算为

$$
\mathbf{Z}_{d}=\phi(\mathcal{P}^{\mathrm{in}}_{d}(\mathbf{M})),
\tag{14}
$$

$$
\mathbf{E}_{d}(\mathbf{M})
=\mathcal{P}^{\mathrm{out}}_{d}
\left\{
\mathbf{Z}_{d}
+\phi\!\left[
\mathcal{P}^{\mathrm{mix}}_{d}
\left(
\mathcal{C}^{1\times7}(\mathbf{Z}_{d})
\,\|\,
\mathcal{C}^{7\times1}(\mathbf{Z}_{d})
\right)
\right]
\right\}.
\tag{15}
$$

条带卷积不依赖具体地物标签，其设计作用是为细长边缘和方向连续结构提供区别于方形卷积的处理路径。

LRCE 先对压缩特征执行全局平均池化，再通过 $22\rightarrow8\rightarrow22$ 的低秩瓶颈产生通道门控：

$$
\mathbf{Z}_{c}=\phi(\mathcal{P}^{\mathrm{in}}_{c}(\mathbf{M})),
\qquad
\mathbf{a}_{c}
=\operatorname{Sigmoid}
\left[
\mathbf{W}^{c}_{\mathrm{up}}
\phi\!\left(
\mathbf{W}^{c}_{\mathrm{down}}
\operatorname{GAP}(\mathbf{Z}_{c})
\right)
\right],
\tag{16}
$$

$$
\mathbf{E}_{c}(\mathbf{M})
=\mathcal{P}^{\mathrm{out}}_{c}
\left[\mathbf{Z}_{c}\odot(1+\mathbf{a}_{c})\right].
\tag{17}
$$

由于 $\mathbf{a}_{c}$ 由整幅特征汇聚得到并广播到所有位置，该路径提供样本级全局通道调制；低秩瓶颈控制其附加参数量。

MSSE 使用三条 $3\times3$ 深度卷积分支，并将膨胀率设置为 1、2 和 3：

$$
\mathbf{Z}_{s}=\phi(\mathcal{P}^{\mathrm{in}}_{s}(\mathbf{M})),
\tag{18}
$$

$$
\mathbf{E}_{s}(\mathbf{M})
=\mathcal{P}^{\mathrm{out}}_{s}
\left\{
\mathbf{Z}_{s}
+\phi\!\left[
\mathcal{P}^{\mathrm{mix}}_{s}
\left(
\operatorname{Concat}_{d\in\{1,2,3\}}
\mathcal{C}^{3\times3}_{d}(\mathbf{Z}_{s})
\right)
\right]
\right\}.
\tag{19}
$$

三条路径通过不同采样间隔覆盖局部到较大邻域的结构信息。与只改变卷积核大小的同构专家相比，DDE、LRCE 和 MSSE 分别采用条带卷积、全局低秩调制和多膨胀率卷积，使专家差异具有明确的算子来源。

GCR 生成的概率用于稠密加权求和：

$$
\mathbf{U}
=\pi_{d}\mathbf{E}_{d}(\mathbf{M})
+\pi_{c}\mathbf{E}_{c}(\mathbf{M})
+\pi_{s}\mathbf{E}_{s}(\mathbf{M}),
\tag{20}
$$

$$
\mathbf{M}'=\mathbf{M}+\alpha\mathbf{U},
\tag{21}
$$

其中，$\alpha$ 是可训练标量，初始化为 0.001。该小尺度残差使新增专家路径在训练初期以接近恒等映射的方式接入注意力模块。

路由概率只能表示 GCR 对三条路径的选择偏好，不能反映专家在当前样本上产生的响应幅值。为同时记录这两类信息，本文计算第 $k$ 个专家的平均绝对响应能量：

$$
e_k
=\frac{1}{CHW}
\sum_{c=1}^{C}\sum_{h=1}^{H}\sum_{w=1}^{W}
\left|\mathbf{E}_{k}(\mathbf{M})_{c,h,w}\right|,
\qquad k\in\{d,c,s\}.
\tag{22}
$$

随后，以 $e_k$ 修正路由概率并归一化，得到响应感知贡献描述：

$$
\rho_k
=\frac{\pi_k e_k+\varepsilon\pi_k}
{\sum_{j\in\{d,c,s\}}\pi_j e_j+\varepsilon},
\tag{23}
$$

其中，$\varepsilon$ 为数值稳定项。RDEM 的六维行为向量定义为

$$
\mathbf{t}
=[\boldsymbol{\pi}\,\|\,\boldsymbol{\rho}]
\in\mathbb{R}^{B\times6}.
\tag{24}
$$

$\boldsymbol{\pi}$ 记录内容路由偏好，$\boldsymbol{\rho}$ 记录经专家响应幅值修正后的相对贡献估计。二者均来自本次前向传播中已经计算的路由和专家输出，不需要重复执行专家。

### 3.4 专家行为引导的空间—频率协同

RDEM 解决专家路径如何形成结构差异的问题，但若组尾空间—频率模块仍以固定方式融合两条分支，专家建模和频率处理之间仍缺少显式接口。为此，本文将每个 RDEM 的行为沿组深度聚合，再联合组残差生成空间与频率通道组增益。完整的 GEBD—EBGC—EB-SFCB 指导链如图 3 所示。

#### 3.4.1 组级专家行为描述

第 $g$ 个深层特征组包含 $D_g$ 个 RDEM。将各单元输出的行为向量按深度堆叠为

$$
\mathbf{T}_{g}
=[\mathbf{t}_{g,1},\mathbf{t}_{g,2},\ldots,\mathbf{t}_{g,D_g}]
\in\mathbb{R}^{B\times D_g\times6}.
\tag{25}
$$

GEBD 沿组深度计算均值与总体标准差：

$$
\boldsymbol{\mu}_{g}
=\frac{1}{D_g}\sum_{i=1}^{D_g}\mathbf{t}_{g,i},
\tag{26}
$$

$$
\boldsymbol{\sigma}_{g}
=\sqrt{
\frac{1}{D_g}
\sum_{i=1}^{D_g}
(\mathbf{t}_{g,i}-\boldsymbol{\mu}_{g})^{2}
+\varepsilon
},
\tag{27}
$$

$$
\mathbf{b}_{g}
=[\boldsymbol{\mu}_{g}\,\|\,\boldsymbol{\sigma}_{g}]
\in\mathbb{R}^{B\times12}.
\tag{28}
$$

均值描述该组中三类专家的整体使用情况，标准差描述行为随组内深度的变化。式（27）采用分母为 $D_g$ 的总体标准差，不使用自由度校正。固定的 12 维输出使深度为 4 和 6 的特征组可以共享同一种控制接口。

#### 3.4.2 专家行为指导控制器

仅使用专家行为不能判断当前组已经对输入特征产生了多大变化，因此专家行为指导控制器（Expert-Behavior Guidance Controller，EBGC）同时读取 GEBD 与组残差。先对式（9）的组残差计算空间绝对值均值：

$$
\mathbf{r}_{g}
=\frac{1}{HW}
\sum_{h=1}^{H}\sum_{w=1}^{W}
|\boldsymbol{\Delta}_{g}(:,:,h,w)|
\in\mathbb{R}^{B\times180}.
\tag{29}
$$

这里使用 $|\boldsymbol{\Delta}_{g}|$ 而不是带符号的全局平均，避免正负残差在池化时相互抵消。EBGC 分别投影残差幅值描述和专家行为描述：

$$
\mathbf{h}_{g}
=\phi\!\left(
\mathbf{W}_{r}\mathbf{r}_{g}
+\mathbf{W}_{b}\mathbf{b}_{g}
\right),
\tag{30}
$$

$$
\mathbf{a}_{g}
=1+\tanh(\mathbf{W}_{o}\mathbf{h}_{g})
\in\mathbb{R}^{B\times12},
\tag{31}
$$

其中，$\mathbf{W}_{r}:180\rightarrow22$，$\mathbf{W}_{b}:12\rightarrow22$，$\mathbf{W}_{o}:22\rightarrow12$。将 $\mathbf{a}_{g}$ 等分为六维空间增益 $\boldsymbol{\gamma}^{s}_{g}$ 和六维频率增益 $\boldsymbol{\gamma}^{f}_{g}$：

$$
[\boldsymbol{\gamma}^{s}_{g},\boldsymbol{\gamma}^{f}_{g}]
=\operatorname{Split}(\mathbf{a}_{g}),
\qquad
\boldsymbol{\gamma}^{s}_{g},\boldsymbol{\gamma}^{f}_{g}\in\mathbb{R}^{B\times6}.
\tag{32}
$$

每个标量增益连续广播到 $180/6=30$ 个通道，得到 $\boldsymbol{\Gamma}^{s}_{g},\boldsymbol{\Gamma}^{f}_{g}\in\mathbb{R}^{B\times180\times1\times1}$。这些通道组不预设具体语义或频带对应关系。$\mathbf{W}_{o}$ 的权重和偏置均初始化为零，因此两个分支的初始增益严格为 1；训练开始时，行为控制器不会改变基础空间—频率块的输出尺度。最终模型采用完整指导模式，且不截断指导链梯度，RDEM、GEBD、EBGC 与 EB-SFCB 由重建目标联合优化。

#### 3.4.3 行为引导的空间—频率协同块

EB-SFCB 以 $\mathbf{F}^{\mathrm{pre}}_{g}$ 为输入。空间分支使用两层 $3\times3$ 卷积和局部残差：

$$
\mathbf{S}_{g}
=\mathbf{F}^{\mathrm{pre}}_{g}
+\mathcal{C}^{3\times3}_{s,2}
\left[
\operatorname{LReLU}
\left(
\mathcal{C}^{3\times3}_{s,1}(\mathbf{F}^{\mathrm{pre}}_{g})
\right)
\right].
\tag{33}
$$

频率分支先以 $1\times1$ 卷积将通道数由 $C$ 降至 $C/2$：

$$
\mathbf{Z}_{g}
=\operatorname{LReLU}
\left(
\mathcal{C}_{\downarrow}^{1\times1}(\mathbf{F}^{\mathrm{pre}}_{g})
\right).
\tag{34}
$$

随后，在空间维度上执行采用正交归一化的二维实数快速傅里叶变换：

$$
\mathbf{Q}_{g}=\operatorname{rFFT2}(\mathbf{Z}_{g}).
\tag{35}
$$

将 $\mathbf{Q}_{g}$ 的实部与虚部沿通道维打包，经 $1\times1$ 卷积和 LeakyReLU 混合后再恢复为复数表示：

$$
\widehat{\mathbf{Q}}_{g}
=\operatorname{Unpack}
\left\{
\operatorname{LReLU}
\left[
\mathcal{C}^{1\times1}_{\mathrm{fft}}
\left(
\operatorname{Pack}(\Re(\mathbf{Q}_{g}),\Im(\mathbf{Q}_{g}))
\right)
\right]
\right\}.
\tag{36}
$$

频域混合结果经逆变换返回空间域，并与降维特征形成残差：

$$
\mathbf{F}^{f}_{g}
=\mathcal{C}_{\uparrow}^{1\times1}
\left[
\mathbf{Z}_{g}
+\operatorname{irFFT2}(\widehat{\mathbf{Q}}_{g})
\right].
\tag{37}
$$

EBGC 生成的两组增益分别作用于对应分支：

$$
\widetilde{\mathbf{S}}_{g}
=\boldsymbol{\Gamma}^{s}_{g}\odot\mathbf{S}_{g},
\qquad
\widetilde{\mathbf{F}}^{f}_{g}
=\boldsymbol{\Gamma}^{f}_{g}\odot\mathbf{F}^{f}_{g}.
\tag{38}
$$

最后，将两条分支沿通道维拼接，并通过 $1\times1$ 卷积恢复到 $C$ 个通道：

$$
\operatorname{EB\text{-}SFCB}
(\mathbf{F}^{\mathrm{pre}}_{g},\boldsymbol{\Delta}_{g},\mathbf{b}_{g})
=\mathcal{C}^{1\times1}_{\mathrm{fuse}}
\left[
\widetilde{\mathbf{S}}_{g}
\,\|\,
\widetilde{\mathbf{F}}^{f}_{g}
\right].
\tag{39}
$$

基础空间残差分支、FFT 变换和拼接融合沿用已有 SFB 的基本组织 `[待编号：SwinFIR/基础 SFB 原始出处]`。本文新增的是由 $[\boldsymbol{\pi},\boldsymbol{\rho}]$ 构成的专家行为、组级聚合方式，以及 GEBD 和组残差共同驱动空间/频率通道组增益的跨模块接口。该接口是从专家到空间—频率分支的单向前向指导，不应写成双向交互；由于最终配置不进行梯度截断，整条链仍可端到端训练。

### 3.5 优化目标

EBSFFormer 使用像素级 $L_1$ 损失进行端到端训练。对包含 $N$ 对 LR–HR 图像的训练批次，重建损失为

$$
\mathcal{L}_{\mathrm{rec}}(\theta)
=\frac{1}{3Ns^{2}HW}
\sum_{n=1}^{N}
\sum_{c=1}^{3}
\sum_{h=1}^{sH}
\sum_{w=1}^{sW}
\left|
\mathcal{F}_{\theta}(\mathbf{x}_{n})_{c,h,w}
-\mathbf{y}_{n,c,h,w}
\right|.
\tag{40}
$$

训练过程不使用感知损失、对抗损失、频率损失、专家负载均衡损失或额外的行为监督。GCR 的路由概率、响应感知贡献与 EBGC 分支增益均由最终重建误差共同学习。优化器、学习率、训练轮数、数据增强和评估设置在第 4 节给出。

## 图注建议

**图 1. EBSFFormer 的总体架构及单个深层特征组。** 模型首先提取浅层特征，随后依次经过六个深层特征组和 $\times4$ PixelShuffle 重建头。第 $g$ 个组包含 $D_g$ 个 RDEM–PFA–ConvFFN 单元；各 RDEM 产生的路由偏好与响应感知贡献经 GEBD 聚合，并由 EBGC 调节组尾 EB-SFCB 的空间和频率分支。实线表示特征流，虚线表示专家行为指导流。

**图 2. 职责分化专家混合器 RDEM 的结构与专家行为生成过程。** GCR 根据输入特征产生三路稠密 Softmax 权重；DDE、LRCE 和 MSSE 分别采用方向卷积、低秩全局调制和多膨胀率卷积形成结构不同的处理路径。三条专家路径均参与加权融合，融合响应经初始化为 0.001 的可训练残差尺度注入主特征。路由偏好 $\boldsymbol{\pi}$ 与响应能量修正后的贡献 $\boldsymbol{\rho}$ 共同构成专家行为。专家名称表示结构设计角色，不代表已经通过语义分析验证的专家专门化。

**图 3. GEBD—EBGC—EB-SFCB 专家行为指导链。** 一个深层特征组首先堆叠各 RDEM 输出的六维行为向量，并沿组深度计算均值和总体标准差，形成十二维 GEBD。EBGC 联合 GEBD 与组残差的空间绝对值均值生成六组空间增益和六组频率增益；每组增益广播到 30 个通道后，分别调节 EB-SFCB 的空间残差分支与 FFT 频率分支。两分支经拼接和 $1\times1$ 卷积融合，并通过组尾残差得到输出。实线表示特征流，虚线表示专家行为指导流。

## 投稿前核验项（不进入论文正文）

1. 核验式（1）的 $\mathcal{D}_{4}$ 与实际 LR 生成脚本完全一致；确认后在问题定义中写明具体双三次实现。
2. 补充 PFA、PixelShuffle 与基础 SFB 的准确来源和引用编号；EFMSR 只作工程演化来源说明，不作为方法主线。
3. 转入 Word 时确认公式（8）、（9）中的 token/空间特征符号与 Figure 1 的最终标签一致。
4. Figure 2 不绘制被否定的恢复进度 Router，也不加入 Top-$k$、稀疏分发或负载均衡机制。
5. Figure 3 将残差描述写为 $\operatorname{mean}(|\boldsymbol{\Delta}_{g}|)$，将标准差写为总体标准差，并明确每个增益广播到 30 个连续通道。
6. 若未补充专家响应可视化，不把 DDE、LRCE 和 MSSE 表述为已经得到语义证据支持的专家专门化。
