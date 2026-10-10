# EBSFFormer 方法章节 v0.3 修订规范

## 0. 文档定位

本文档是方法章节正式重写前的 Checkpoint A，用于统一方法抽象层级、数学符号、实验配置迁移边界，以及图 1—图 3 的符号。它不是可直接投稿的方法正文，也不覆盖已有 Word v0.1/v0.2。

本规范依据当前论文写作分支、最终模型实现与正式训练配置整理：

- 代码与材料提交：`490147d31bf6cfc3906247bc73d3816da6d22fb6`
- 最终模型类：`HMEPAEGSFBSR`
- 正式配置：`options/train/train_HMEPAEGSFBSR_LegacyRouter_AID_x4.yml`
- 事实依据：`model-facts.md`、`version-and-ablation-index.md`、当前 `README.md`

后续正文按“任务定义 → 总体框架 → 核心模块 → 训练目标”的顺序组织。方法部分解释可复用的结构关系和信息流；某次实验采用的网络宽度、组数、每组深度等实例化参数，统一放入第 4.2 节“实现细节”。

---

## 1. 修订原则与方法边界

### 1.1 从“固定模型清单”改为“受约束的可配置架构”

EBSFFormer 不应被写成“固定 180 通道、固定 6 组、固定 30 个块”的单一网络，而应定义为由下列参数实例化的遥感图像超分辨率 Transformer：

- 主干通道宽度为 \(C\)；
- 深层特征提取阶段包含 \(G\) 个深层组；
- 第 \(g\) 个深层组包含 \(D_g\) 个恢复单元；
- 上采样倍率记为 \(s\)。

这种抽象并不意味着所有参数都可任意取值。依据当前实现，需要保留以下结构约束：

1. \(D_g\) 为偶数，以成对组织窗口注意力与移位窗口注意力；
2. \(C\) 与注意力头划分兼容；
3. \(C\) 为偶数，以便频率分支采用 \(C_f=C/2\) 的降维表示；
4. 通道组数 \(K\) 满足 \(K\mid C\)；
5. 当前低分辨率全局跳连采用 RGB 通道重复扩展，因此现有实现要求 \(3mid C\)；
6. 当前上采样实现支持 \(s=2^n\) 或 \(s=3\)，本文实验仅验证 \(s=4\)。

### 1.2 不应被泛化掉的核心方法定义

以下内容决定本文方法身份，应保留在方法章节，而不能作为普通实验超参数弱化：

- 三类职责不同的专家，即方向细节专家、低秩上下文专家和多尺度结构专家；
- 三个专家全部执行，由稠密 Softmax 路由进行内容自适应融合；
- 路由偏好 \(\boldsymbol\pi\) 与响应能量修正后的有效贡献 \(\boldsymbol\rho\) 共同描述专家行为；
- 组内专家行为经均值和标准差聚合为 GEBD；
- GEBD 与组残差描述共同产生空间、频率通道组增益；
- 频率分支对完整特征执行实数二维傅里叶变换，不虚构低频/高频手工分带；
- 专家行为指导路径参与端到端训练，而非离线统计或仅用于可视化。

### 1.3 方法表述的证据边界

- 可写“可配置架构”，但不可写“已验证任意网络规模或任意放大倍率”。
- 可写“适用于遥感超分辨率的通用专家—频率协同机制”，但不可写“已经在自然图像或其他恢复任务上验证通用性”。
- 可解释近恒等初始化如何稳定模块接入，但其具体初始化数值属于实现细节。
- PFA、窗口注意力和 ConvFFN 是整体恢复单元的一部分；本文新增性重点仍是 RDEM 与专家行为指导的空间—频率接口。

---

## 2. 统一符号表

| 符号 | 含义 | 结构关系或约束 | 正式 ×4 实例值放置位置 |
|---|---|---|---|
| \(I_{\mathrm{LR}}\) | 低分辨率 RGB 输入 | \(\mathbb{R}^{3\times H\times W}\) | 方法 3.1 |
| \(I_{\mathrm{SR}}\) | 超分辨率输出 | \(\mathbb{R}^{3\times sH\times sW}\) | 方法 3.1 |
| \(I_{\mathrm{HR}}\) | 训练对应的高分辨率真值 | 与 \(I_{\mathrm{SR}}\) 同尺寸 | 方法 3.4 |
| \(s\) | 上采样倍率 | 当前实现支持 \(2^n\) 或 3；本文验证 ×4 | 4.2 给出 \(s=4\) |
| \(C\) | 主干特征通道宽度 | 偶数；\(K\mid C\)；当前实现还要求 \(3\mid C\) | 4.2 给出 180 |
| \(G\) | 深层组数量 | 正整数 | 4.2 给出 6 |
| \(D_g\) | 第 \(g\) 组的恢复单元数量 | 当前实现要求偶数 | 4.2 给出具体序列 |
| \(E\) | 专家数量 | 方法固定为 3 | 方法 3.2 |
| \(C_e\) | 三类专家的内部特征宽度 | 正整数 | 4.2 给出 22 |
| \(R_e\) | LRCE 的低秩瓶颈宽度 | \(1\le R_e\le C_e\) | 4.2 给出 8 |
| \(C_r\) | GCR 的隐藏通道宽度 | 正整数 | 4.2 给出 22 |
| \(K\) | 空间/频率分支的通道组数 | \(K\mid C\) | 4.2 给出 6 |
| \(R_c\) | EBGC 的通道降维比 | \(C_h=\max(\lfloor C/R_c\rfloor,1)\) | 4.2 给出 8 |
| \(C_h\) | EBGC 隐藏宽度 | 由 \(C\) 和 \(R_c\) 决定 | 4.2 给出 22 |
| \(C_f\) | 频率分支的降维宽度 | 当前结构固定 \(C_f=C/2\)，不是独立超参数 | 方法 3.3 |
| \(C_u\) | 重建头的中间通道宽度 | 正整数 | 4.2 给出 64 |
| \(\alpha\) | RDEM 输出残差尺度 | 可学习标量，近零初始化 | 方法讲作用；4.2 给初值 |
| \(\boldsymbol\pi\) | GCR 给出的专家路由偏好 | \(\mathbb{R}^{E}\)，元素和为 1 | 方法 3.2 |
| \(\boldsymbol\rho\) | 响应能量修正后的专家有效贡献 | \(\mathbb{R}^{E}\)，元素和为 1 | 方法 3.2 |
| \(\mathbf t\) | 单个恢复单元的专家行为向量 | \([\boldsymbol\pi;\boldsymbol\rho]\in\mathbb{R}^{2E}\) | 方法 3.2 |
| \(\mathbf b_g\) | 第 \(g\) 组的 GEBD | \(\mathbb{R}^{4E}\)；当 \(E=3\) 时为 12 维 | 方法 3.3 |
| \(\mathbf a_g^s,\mathbf a_g^f\) | 空间、频率通道组增益 | 各属于 \(\mathbb{R}^{K}\) | 方法 3.3 |

### 2.1 必须避免的符号冲突

旧稿把“LRCE 的低秩宽度”和“EBGC 的降维设置”都写成 \(r=8\)，容易造成二者共享同一结构参数的误解。v0.3 必须分别使用：

- \(R_e\)：低秩上下文专家的瓶颈宽度；
- \(R_c\)：专家行为指导控制器的降维比。

此外，\(C_f\) 在当前实现中由 \(C_f=C/2\) 决定，不应写成任意可调的独立频率宽度。

---

## 3. 方法内容与实验配置的迁移表

| 内容 | 方法章节保留方式 | 第 4.2 节给出的正式实例 |
|---|---|---|
| 主干规模 | 使用 \(C,G,\{D_g\}\) 描述可配置层级 | \(C=180\)、\(G=6\)、具体 \(D_g\) 序列 |
| 恢复单元 | RDEM → PFA → ConvFFN 的一般信息流 | 窗口大小、注意力头数、PFA Top-k 计划、MLP 比例、ConvFFN 核大小 |
| 三类专家 | 保留各自算子职责与结构关系 | \(C_e=22\)、\(R_e=8\) |
| GCR | GAP—两层映射—Softmax 的稠密路由 | \(C_r=22\) |
| RDEM 残差 | 说明 \(\alpha\) 近零初始化以平稳接入 | \(\alpha_0=0.001\) |
| GEBD | 保留 \(2E\) 行为输入和 \(4E\) 统计输出 | \(E=3\)，因此为 6 维输入、12 维 GEBD |
| EBGC | 保留双源描述、\(1+\tanh\) 增益及分组调制 | \(K=6\)、\(R_c=8\)、\(C_h=22\)、输出层零初始化、不断开梯度 |
| EB-SFCB | 保留空间/FFT 双分支、\(C_f=C/2\)、调制与融合 | \(C_f=90\)，每个增益覆盖 30 个主干通道 |
| 重建阶段 | 一般描述 LR 跳连、上采样和输出映射 | \(s=4\)、\(C_u=64\)、两级 PixelShuffle ×2 |
| 训练目标 | 保留像素域 \(L_1\) 目标 | 优化器、学习率、迭代数、批大小、裁剪尺寸等 |

迁移后，方法章节不再出现“网络共有 30 个恢复块”“每组固定为 4/4/4/6/6/6 层”“主干通道固定为 180”等限定句。它们只作为本文实验模型的实例化配置出现。

---

## 4. 方法章节重写结构

### 3.1 任务定义与总体架构

回答四个问题：输入和输出是什么；超分映射如何定义；浅层、深层和重建阶段如何连接；组级残差和低分辨率全局跳连分别位于何处。图 1 与本节配合，正文不逐层枚举代码。

### 3.2 职责分化专家混合器

先指出同构多尺度专家容易产生功能重叠，再依次说明 DDE、LRCE 和 MSSE 的职责来源；随后说明 GCR 的稠密路由、三专家加权融合，以及 \(\boldsymbol\pi\) 与 \(\boldsymbol\rho\) 的区别。图 2 与本节配合。

### 3.3 专家行为引导的空间—频率协同

先说明仅把频率模块静态串接在骨干之后的不足，再按“单元行为 → 组级 GEBD → EBGC 增益 → 空间/频率分组调制 → 融合与组残差”的顺序展开。图 3 与本节配合。

### 3.4 重建目标

定义训练样本和像素域 \(L_1\) 损失。优化器、调度器、训练轮数和数据裁剪属于实验设置，不在本节展开。

---

## 5. 核心公式组规划

以下 15 组公式构成 v0.3 方法正文的数学主线。最终排版可以将同组中的子式合并编号，但不应再额外堆叠实现层面的逐行公式。

### 公式组 1：超分辨率任务

给定低分辨率输入 \(I_{\mathrm{LR}}\in\mathbb{R}^{3\times H\times W}\)，网络学习参数化映射

\[
I_{\mathrm{SR}}=\mathcal F_{\theta}(I_{\mathrm{LR}}),
\qquad
I_{\mathrm{SR}}\in\mathbb{R}^{3\times sH\times sW}.
\]

### 公式组 2：浅层特征提取

\[
F_0=\mathcal H_{\mathrm{shallow}}(I_{\mathrm{LR}}),
\qquad
F_0\in\mathbb{R}^{C\times H\times W},
\]

其中 \(\mathcal H_{\mathrm{shallow}}\) 为 \(3\times3\) 卷积。

### 公式组 3：深层组级联与主体残差

\[
F_g=\mathcal H_g(F_{g-1}),\quad g=1,\ldots,G,
\qquad
F_{\mathrm{body}}=F_0+\mathcal H_{\mathrm{body}}(F_G).
\]

该式只定义组级信息流；\(G\) 和 \(D_g\) 的具体取值移至第 4.2 节。

### 公式组 4：组内恢复单元

令 \(X_{g,\ell-1}\) 为第 \(g\) 组第 \(\ell\) 个单元的输入，则

\[
(\widetilde X_{g,\ell},\mathbf t_{g,\ell})
=\mathcal R_{\mathrm{RDEM}}(X_{g,\ell-1}),
\qquad
X_{g,\ell}
=\mathcal C_{\mathrm{FFN}}
\!\left(\mathcal A_{\mathrm{PFA}}(\widetilde X_{g,\ell})\right),
\]

其中 \(\mathcal A_{\mathrm{PFA}}\) 与 \(\mathcal C_{\mathrm{FFN}}\) 分别概括带残差连接的 PFA 和 ConvFFN 子层。正式正文用文字说明窗口/移位窗口交替，不在公式中固定层数。

### 公式组 5：组尾行为指导与组残差

\[
\Delta_g=\operatorname{Unembed}(X_{g,D_g}-X_{g,0}),
\qquad
F_g=F_{g-1}+\mathcal H_{\mathrm{EBSFCB}}
\!\left(\operatorname{Unembed}(X_{g,D_g}),\Delta_g,\mathbf b_g\right).
\]

其中 \(\Delta_g\) 是 EBGC 使用的组进展/残差特征，\(\mathbf b_g\) 是组级专家行为描述符。

### 公式组 6：低分辨率跳连与重建

\[
I_{\mathrm{SR}}
=\mathcal H_{\mathrm{rec}}
\!\left(F_{\mathrm{body}}+\mathcal R_C(I_{\mathrm{LR}});s\right),
\]

其中 \(\mathcal R_C\) 表示把 RGB 输入扩展到 \(C\) 通道的低分辨率跳连，\(\mathcal H_{\mathrm{rec}}\) 表示卷积、PixelShuffle 上采样与输出映射。正文说明本文当前实现采用固定通道重复，而不把它误写为新增可学习投影。

### 公式组 7：全局内容路由

对 RDEM 输入 \(M\in\mathbb{R}^{C\times H\times W}\)，GCR 生成

\[
\boldsymbol\pi
=\operatorname{Softmax}
\!\left(W_2\,\sigma\!\left(W_1\operatorname{GAP}(M)\right)\right),
\qquad
\sum_{k=1}^{E}\pi_k=1,quad E=3,
\]

其中 \(W_1:C\rightarrow C_r\)，\(W_2:C_r\rightarrow E\)，\(\sigma\) 为 ReLU。

### 公式组 8：三类异构专家

先用 \(P_{\mathrm{in}}^k\) 和 \(P_{\mathrm{out}}^k\) 表示专家的输入/输出投影，再定义三条职责分化路径：

\[
\mathcal E_d(M)=P_{\mathrm{out}}^d
\!\left[Z_d+\phi_d\!\left(
[\operatorname{DWConv}_{1\times7}(Z_d),
\operatorname{DWConv}_{7\times1}(Z_d)]
\right)\right],
\]

\[
\mathcal E_c(M)=P_{\mathrm{out}}^c
\!\left[Z_c\odot
\left(1+\operatorname{Sigmoid}
\!\left(W_{\uparrow}\,\operatorname{GELU}
\!\left(W_{\downarrow}\operatorname{GAP}(Z_c)\right)\right)\right)
\right],
\]

\[
\mathcal E_s(M)=P_{\mathrm{out}}^s
\!\left[Z_s+\phi_s\!\left(
[\operatorname{DWConv}_{3\times3}^{d=1}(Z_s),
\operatorname{DWConv}_{3\times3}^{d=2}(Z_s),
\operatorname{DWConv}_{3\times3}^{d=3}(Z_s)]
\right)\right],
\]

其中 \(Z_k=P_{\mathrm{in}}^k(M)\in\mathbb{R}^{C_e\times H\times W}\)，且 \(W_{\downarrow}:C_e\rightarrow R_e\)、\(W_{\uparrow}:R_e\rightarrow C_e\)。\(\phi_d\) 与 \(\phi_s\) 表示拼接后的 \(1\times1\) 混合。

### 公式组 9：稠密专家融合

\[
U=\sum_{k\in\{d,c,s\}}\pi_k\mathcal E_k(M),
\qquad
M'=M+\alpha U.
\]

三位专家始终全部计算；该机制不是 Top-k 稀疏 MoE。

### 公式组 10：路由偏好与有效贡献

\[
e_k=\frac{1}{CHW}\left\|\mathcal E_k(M)\right\|_1,
\qquad
\rho_k=\frac{\pi_k e_k+\varepsilon\pi_k}
{\sum_j\pi_j e_j+\varepsilon},
\qquad
\mathbf t=[\boldsymbol\pi;\boldsymbol\rho]\in\mathbb{R}^{2E}.
\]

\(\boldsymbol\pi\) 描述路由器的选择倾向，\(\boldsymbol\rho\) 同时考虑专家实际响应幅值。分母使用一次稳定项 \(\varepsilon\)，与当前实现一致。

### 公式组 11：组级专家行为描述符

堆叠第 \(g\) 组全部 \(D_g\) 个行为向量后，计算

\[
\boldsymbol\mu_g=\frac{1}{D_g}\sum_{\ell=1}^{D_g}\mathbf t_{g,\ell},
\qquad
\boldsymbol\sigma_g=sqrt{
\frac{1}{D_g}\sum_{\ell=1}^{D_g}
(\mathbf t_{g,\ell}-\boldsymbol\mu_g)^2+\varepsilon},
\]

\[
\mathbf b_g=[\boldsymbol\mu_g;\boldsymbol\sigma_g]
\in\mathbb{R}^{4E}.
\]

这里使用总体标准差而非无偏样本标准差。当 \(E=3\) 时，\(\mathbf b_g\) 为 12 维。

### 公式组 12：专家行为指导控制器

由组残差幅值和 GEBD 共同生成增益：

\[
\mathbf r_g=\operatorname{GAP}(|\Delta_g|),
\qquad
\mathbf z_g=\operatorname{GELU}
\!\left(W_r\mathbf r_g+W_b\mathbf b_g\right),
\]

\[
[\mathbf a_g^s;\mathbf a_g^f]
=1+\tanh(W_o\mathbf z_g),
\qquad
\mathbf a_g^s,\mathbf a_g^f\in\mathbb{R}^{K},
\]

其中 \(W_r:C\rightarrow C_h\)、\(W_b:4E\rightarrow C_h\)、\(W_o:C_h\rightarrow2K\)，且 \(C_h=\max(\lfloor C/R_c\rfloor,1)\)。

### 公式组 13：空间与频率双分支

空间分支使用局部卷积残差：

\[
S(X)=X+\operatorname{Conv}_{3\times3}^{(2)}
\!\left(\delta\!\left(\operatorname{Conv}_{3\times3}^{(1)}(X)\right)\right).
\]

频率分支先降至 \(C_f=C/2\)，再在实数二维傅里叶域联合处理实部和虚部：

\[
Z=P_f(X),\quad \widehat Z=\operatorname{rFFT2}(Z),
\]

\[
F(X)=P_o\!\left[Z+\operatorname{irFFT2}
\!\left(\Psi([\Re(\widehat Z),\Im(\widehat Z)])\right)\right].
\]

\(\Psi\) 表示频域 \(1\times1\) 混合与激活。正文明确该分支处理完整 rFFT 表示，不宣称显式划分高、低频带。

### 公式组 14：通道组调制、融合与组输出

将每个 \(K\) 维增益扩展到对应的 \(C/K\) 个通道，记作 \(\operatorname{Expand}_K(\cdot)\)，则

\[
\widetilde S_g=S(X_g)\odot\operatorname{Expand}_K(\mathbf a_g^s),
\qquad
\widetilde F_g=F(X_g)\odot\operatorname{Expand}_K(\mathbf a_g^f),
\]

\[
Y_g=\operatorname{Conv}_{1\times1}([\widetilde S_g,\widetilde F_g]),
\qquad
F_g=F_{g-1}+Y_g.
\]

该公式与公式组 5 表达同一组尾过程：公式组 5 强调整体位置，公式组 14 展开 EB-SFCB 内部计算；正文排版时通过前后引用避免重复解释。

### 公式组 15：训练目标

对包含 \(N\) 个 LR–HR 样本对的训练集，采用像素域 \(L_1\) 损失：

\[
\mathcal L_{\mathrm{rec}}(\theta)
=\frac{1}{N}\sum_{i=1}^{N}
\left\|\mathcal F_{\theta}(I_{\mathrm{LR}}^{(i)})
-I_{\mathrm{HR}}^{(i)}\right\|_1.
\]

当前证据不支持在方法中额外引入频率损失、感知损失或专家负载均衡损失。

---

## 6. 图 1—图 3 的符号同步

| 图 | 现有图形内容 | v0.3 统一标注 | 必须移除或迁移的固定值 |
|---|---|---|---|
| 图 1 总体架构 | LR → shallow conv → deep groups → body residual → PixelShuffle → SR | 用 \(G\) 表示深层组数、\(D_g\) 表示组深度、\(C\) 表示主干宽度、\(s\) 表示倍率；组内写为 `D_g × [RDEM → PFA → ConvFFN]` | 图主体不写“6×”“180”“30 blocks”；图注可说明本文 ×4 实例在实验节给出 |
| 图 2 RDEM | M → GCR → 三专家 → 稠密加权和；同时输出行为 | 路由使用 \(\boldsymbol\pi\)；专家输出 \(\mathcal E_d,\mathcal E_c,\mathcal E_s\)；有效贡献使用 \(\boldsymbol\rho\)；内部宽度写 \(C_e,R_e,C_r\) | 将 `22→8→22` 改为 `C_e→R_e→C_e`；将固定 22 改为 \(C_e\) 或 \(C_r\)；\(\alpha_0=0.001\) 移至 4.2 |
| 图 3 指导链 | 每层 [π,ρ] → Mean/Std → GEBD → EBGC → 双分支增益 | 用 \(D_g\times2E\)、\(4E\)-D GEBD、\(K\) spatial gains、\(K\) frequency gains；组残差记为 \(\Delta_g\) | 将“12-D”“6+6 gains”改为一般式，并在括号或图注注明本文 \(E=3,K=6\) 的实例 |

绘图约定保持不变：实线表示主特征流，虚线表示专家行为指导流。图中文字应优先呈现语义关系，具体实例值由第 4.2 节和图注补充，避免让图形把架构误写成不可调的固定网络。

---

## 7. 对现有 v0.2 方法稿的具体处理

### 7.1 保留并优化

- “任务定义—总体框架—RDEM—行为指导空间频率协同—训练目标”的主顺序；
- 对三类专家职责的动机解释；
- \(\boldsymbol\pi\) 与 \(\boldsymbol\rho\) 的区分；
- 从恢复单元到组尾 EB-SFCB 的跨模块指导链；
- 频率分支基于 FFT 的真实结构及完整频谱处理边界。

### 7.2 从方法正文迁至第 4.2 节

- 主干固定宽度 180；
- 固定 6 个深层组和 `[4,4,4,6,6,6]` 深度序列；
- “共 30 个恢复单元”；
- GCR 的 `180→22→3`；
- 三专家的 `180→22` 与 LRCE 的 `22→8→22`；
- EBGC 的 `180→22`、6+6 个增益及每组覆盖 30 通道；
- 频率分支的 90 通道与重建头的 64 通道；
- \(\alpha_0=0.001\)、EBGC 输出层零初始化；
- 窗口大小、注意力头数、PFA Top-k 计划、MLP 比例与 ConvFFN 卷积核；
- ×4 实例的两级 PixelShuffle ×2 组织。

### 7.3 删除或改写

- 删除类似“网络只能由六组构成”的固定化措辞；
- 删除逐行转述代码张量变换的段落；
- 不把低分辨率 RGB 通道重复写成本文创新；
- 不把 PFA、窗口注意力、基础空间—频率双分支写成本文独创；
- 不把 \(C_f\) 误写为可任意设置的频率宽度；
- 不把 \(R_e\) 与 \(R_c\) 合并为同一个 \(r\)；
- 不声称 FFT 分支显式分离低频与高频；
- 不引入当前训练中不存在的频率、感知或负载均衡损失。

---

## 8. Checkpoint A：请作者确认的四项决策

1. **专家数量的抽象边界**：建议把 \(E=3\) 作为 RDEM 的方法定义保留，而不是把专家数量泛化为任意值；公式中的 \(E\) 主要用于清楚说明 6 维行为向量和 12 维 GEBD 的来源。
2. **放大倍率的抽象边界**：建议总体公式使用 \(s\)，同时在方法和实验中明确本文只对 \(s=4\) 提供实验结论，不宣称多倍率验证。
3. **初始化信息的位置**：建议方法章节说明“近恒等初始化/近零残差接入”的设计目的，把 \(\alpha_0=0.001\) 和 EBGC 输出层零初始化的具体数值与做法放在第 4.2 节。
4. **继承模块的配置位置**：建议方法章节只说明窗口/移位窗口 PFA 与 ConvFFN 的作用和信息流，把窗口大小、头数、Top-k 计划、MLP 比例、卷积核大小全部放到第 4.2 节。

作者确认后，下一阶段再依据本规范重写方法正文，并生成新的 Word v0.3；旧版文档保持不变。
