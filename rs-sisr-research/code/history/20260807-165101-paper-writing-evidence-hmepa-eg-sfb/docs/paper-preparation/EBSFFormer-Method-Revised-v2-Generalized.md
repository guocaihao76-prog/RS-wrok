# 3 方法

## 3.1 问题定义与总体框架

本文研究经典 Bicubic 退化下的遥感单图像超分辨率。给定低分辨率 RGB 图像 \(I_{\mathrm{LR}}\in\mathbb R^{B\times3\times H\times W}\) 及其对应的高分辨率图像 \(I_{\mathrm{HR}}\in\mathbb R^{B\times3\times sH\times sW}\)，目标是学习参数为 \(\theta\) 的映射 \(\mathcal F_\theta\)，得到超分辨率结果 \(I_{\mathrm{SR}}\)：

\[
I_{\mathrm{LR}}=\mathcal D_s(I_{\mathrm{HR}}),\qquad
I_{\mathrm{SR}}=\mathcal F_\theta(I_{\mathrm{LR}}).
\tag{1}
\]

其中，\(\mathcal D_s\) 表示倍率为 \(s\) 的 Bicubic 下采样。式（1）使用一般倍率描述任务，但本文只在 \(s=4\) 下进行训练与评估，不据此主张多倍率性能。

EBSFFormer 延续 SwinIR 的三阶段组织方式[9]，包括浅层特征提取、深层特征提取和图像重建。区别在于，本文在深层恢复过程中引入职责分化专家建模，并把组内专家行为传递给组尾空间—频率模块。图1给出整体数据流。网络首先通过 \(3\times3\) 卷积把输入映射到 \(C\) 维浅层特征空间：

\[
F_0=\mathcal H_{\mathrm{shallow}}(I_{\mathrm{LR}}),qquad
F_0\in\mathbb R^{B\times C\times H\times W}.
\tag{2}
\]

浅层卷积保留局部连续性，并为后续 token 表示建立统一的通道宽度。令 \(\mathcal P(\cdot)\) 和 \(\mathcal P^{-1}(\cdot)\) 分别表示 patch embedding 与 patch unembedding。深层阶段由 \(G\) 个组串联构成，第 \(g\) 个组记为 \(\mathcal G_g\)，其内部深度为 \(D_g\)。组级传递和主体长残差写为

\[
X_0=\mathcal P(F_0),\qquad
X_g=\mathcal G_g(X_{g-1}),\quad g=1,\ldots,G,
\]
\[
F_{\mathrm{body}}=F_0+\mathcal H_{\mathrm{body}}
\!\left(\mathcal P^{-1}(\operatorname{LN}(X_G))\right).
\tag{3}
\]

该表示把主干宽度、组数和组深度视为架构配置，而不是方法定义中的固定常数。当前实现要求 \(D_g\) 为偶数，以成对组织窗口注意力与移位窗口注意力；\(C\) 还需与注意力头、频率降维和通道分组兼容。本文采用的具体实例在第4.2节给出。

每个深层组包含 \(D_g\) 个恢复单元。令 \(X_{g,0}=X_{g-1}\)，第 \(\ell\) 个单元首先对归一化特征执行 RDEM，得到更新后的空间特征及专家行为 \(\mathbf t_{g,\ell}\)。随后，特征依次经过 PFA 与 ConvFFN：

\[
(\widetilde M_{g,\ell},\mathbf t_{g,\ell})
=\operatorname{RDEM}\!\left(\mathcal S(\operatorname{LN}(X_{g,\ell-1}))\right),
\]
\[
X^A_{g,\ell}=X_{g,\ell-1}
+\operatorname{PFA}_{g,\ell}\!\left(\mathcal S^{-1}(\widetilde M_{g,\ell})\right),
\]
\[
X_{g,\ell}=X^A_{g,\ell}
+\operatorname{ConvFFN}\!\left(\operatorname{LN}(X^A_{g,\ell})\right).
\tag{4}
\]

其中，\(\mathcal S\) 和 \(\mathcal S^{-1}\) 表示 token 与二维特征布局之间的无参数重排。相邻单元交替使用窗口和移位窗口 PFA，以完成局部注意和跨窗口交互；ConvFFN 在注意力之后补充局部通道变换。这些组件继承既有骨干，本文不把其注意力形式作为新增贡献。

组内恢复结束后，网络将组尾 token 还原为空间特征 \(F_g^{\mathrm{pre}}\)，并计算该组相对输入所产生的特征变化 \(\Delta_g\)。组内全部专家行为经 GEBD 聚合为 \(\mathbf b_g\)，用于控制 EB-SFCB：

\[
F_g^{\mathrm{pre}}=\mathcal P^{-1}(X_{g,D_g}),\qquad
\Delta_g=\mathcal P^{-1}(X_{g,D_g}-X_{g,0}),
\]
\[
\mathbf b_g=\operatorname{GEBD}
\!\left(\{\mathbf t_{g,\ell}\}_{\ell=1}^{D_g}\right),\qquad
X_g=X_{g,0}+\mathcal P
\!\left(\operatorname{EB\text{-}SFCB}(F_g^{\mathrm{pre}},\Delta_g,\mathbf b_g)\right).
\tag{5}
\]

\(\Delta_g\) 只作为控制器描述当前组处理幅度的输入；直接连接 \(X_{g,0}\) 与 \(X_g\) 的组级残差负责传递主特征。图1用实线区分组主链和残差路径，用虚线表示从专家行为到组尾调制的指导路径。

深层特征与浅层特征融合后，网络在低分辨率特征域加入输入跳连，并通过重建头输出图像：

\[
F_{\mathrm{rec}}=F_{\mathrm{body}}+\mathcal R_C(I_{\mathrm{LR}}),\qquad
I_{\mathrm{SR}}=\mathcal H_{\mathrm{rec}}(F_{\mathrm{rec}};s).
\tag{6}
\]

其中，\(\mathcal R_C\) 把 RGB 输入扩展到 \(C\) 个通道。当前实现采用无参数的通道重复，它属于重建前的全局跳连，而不是本文的创新模块。\(\mathcal H_{\mathrm{rec}}\) 由卷积、PixelShuffle 和输出卷积组成[23]；具体的中间宽度与 ×4 上采样实现放在第4.2节说明。

## 3.2 职责分化专家混合器

常见多分支设计主要用不同尺寸的方形卷积核区分专家。此类分支共享相近的局部滤波机制，容易形成高度相关的响应。RDEM 不再只改变感受野大小，而是把方向连续性、全局通道关系和多尺度结构分别映射到三种算子路径。三类专家接收同一输入 \(M\in\mathbb R^{B\times C\times H\times W}\)，并由全局内容路由器 GCR 进行样本级稠密融合，如图2所示。

GCR 对输入执行全局平均池化，随后使用隐藏宽度为 \(C_r\) 的两层映射产生三个 logit。Softmax 输出路由偏好 \(\boldsymbol\pi=[\pi_d,\pi_c,\pi_s]\)：

\[
\boldsymbol\pi=\operatorname{Softmax}
\!\left(W_2^r\operatorname{ReLU}
\!\left(W_1^r\operatorname{GAP}(M)\right)\right),
\quad W_1^r:C\rightarrow C_r,\quad W_2^r:C_r\rightarrow3.
\tag{7}
\]

三个专家在训练和推理时均参与计算。RDEM 不使用 Top-k、稀疏 dispatch 或负载均衡损失，因此 \(\boldsymbol\pi\) 表示稠密特征组合比例，而不是稀疏专家激活结果。

方向细节专家 DDE 先把特征投影到 \(C_e\) 维空间，再通过 \(1\times7\) 与 \(7\times1\) 深度卷积形成正交方向采样。低秩上下文专家 LRCE 从全局池化描述中构造 \(C_e\rightarrow R_e\rightarrow C_e\) 的通道门控。多尺度结构专家 MSSE 则并行采用膨胀率为1、2和3的 \(3\times3\) 深度卷积。三条路径可概括为

\[
\mathcal E_d(M)=P_d^{\mathrm{out}}
\!\left[Z_d+\phi_d
\!\left(\operatorname{DW}_{1\times7}(Z_d),\|\,
\operatorname{DW}_{7\times1}(Z_d)\right)\right],
\]
\[
\mathcal E_c(M)=P_c^{\mathrm{out}}
\!\left[Z_c\odot\left(1+operatorname{Sigmoid}
\!\left(W_{\uparrow}\operatorname{GELU}
\!\left(W_{\downarrow}\operatorname{GAP}(Z_c)\right)\right)\right)\right],
\]
\[
\mathcal E_s(M)=P_s^{\mathrm{out}}
\!\left[Z_s+\phi_s
\!\left(\mathop{\|}_{d\in\{1,2,3\}}
\operatorname{DW}_{3\times3}^{d}(Z_s)\right)\right].
\tag{8}
\]

其中，\(Z_k=\operatorname{GELU}(P_k^{\mathrm{in}}(M))\in\mathbb R^{B\times C_e\times H\times W}\)，\(P_k^{\mathrm{in}}\) 和 \(P_k^{\mathrm{out}}\) 分别完成 \(C\rightarrow C_e\) 与 \(C_e\rightarrow C\) 的投影；\(W_{\downarrow}:C_e\rightarrow R_e\)，\(W_{\uparrow}:R_e\rightarrow C_e\)；\(\phi_d\) 和 \(\phi_s\) 表示分支拼接后的 \(1\times1\) 混合与激活。DDE 的条带卷积、LRCE 的全局低秩调制和 MSSE 的多膨胀率采样构成结构上的职责差异。遥感图像中的方向边缘、重复地物和尺度变化解释了这些职责的设计动机，但专家不读取类别或目标标注，本文也不把职责名称当作已经由响应分析证明的语义专门化。

GCR 权重对三类专家输出执行稠密加权，融合结果经可学习尺度 \(\alpha\) 注入主特征：

\[
U=\pi_d\mathcal E_d(M)+\pi_c\mathcal E_c(M)+\pi_s\mathcal E_s(M),
\qquad M'=M+\alpha U.
\tag{9}
\]

\(\alpha\) 采用近零初始化，使新专家路径在训练开始时接近恒等接入。具体初值属于本文实验实例，列于第4.2节。

路由概率只记录 GCR 的选择倾向，不能反映专家输出在当前样本上的实际幅值。为此，RDEM 对三个专家响应计算平均绝对能量，并据此修正路由权重：

\[
e_k=\operatorname{Mean}_{C,H,W}(|\mathcal E_k(M)|),qquad
\rho_k=\frac{\pi_ke_k+\varepsilon\pi_k}
{\sum_j\pi_je_j+\varepsilon},
\]
\[
\mathbf t=[\boldsymbol\pi;\boldsymbol\rho]
\in\mathbb R^{B\times2E},\qquad E=3.
\tag{10}
\]

其中，\(\varepsilon\) 为数值稳定项。\(\boldsymbol\pi\) 表示路由偏好，\(\boldsymbol\rho\) 表示结合路由与实际响应幅值后的相对贡献。二者均来自本次前向计算，不需要重复执行专家。行为向量 \(\mathbf t\) 作为 RDEM 的第二个输出传递到组尾，而不参与当前单元的 PFA 特征加权。

## 3.3 专家行为引导的空间—频率协同

RDEM 使每个恢复单元能够根据内容组合三类专家，但静态空间—频率模块仍无法获知一个深层组已经采用了何种专家组合，也无法判断该组对输入产生了多大改变。EBSFFormer 因此在组尾建立 GEBD—EBGC—EB-SFCB 接口，把组内专家行为转化为空间和频率分支的通道组增益。该过程是从前序专家到后续空间—频率恢复的单向指导，不是两个模块之间的循环反馈。图3给出了完整信息链。

第 \(g\) 组包含 \(D_g\) 个行为向量。GEBD 首先沿深度维堆叠这些向量，再计算逐维均值和总体标准差：

\[
T_g=\operatorname{Stack}(\mathbf t_{g,1},\ldots,\mathbf t_{g,D_g}),
\qquad
\boldsymbol\mu_g=\frac{1}{D_g}\sum_{\ell=1}^{D_g}\mathbf t_{g,\ell},
\]
\[
\boldsymbol\sigma_g=\sqrt{\frac{1}{D_g}
\sum_{\ell=1}^{D_g}(\mathbf t_{g,\ell}-\boldsymbol\mu_g)^2+\varepsilon},
\qquad
\mathbf b_g=[\boldsymbol\mu_g;\boldsymbol\sigma_g]
\in\mathbb R^{B\times4E}.
\tag{11}
\]

均值描述该组平均采用的路由与响应状态，标准差记录这些状态随组内深度的变化。式（11）使用分母 \(D_g\) 计算总体标准差，不进行自由度校正。因为聚合结果的维度只由专家数 \(E\) 决定，不同深度的组可以共享同一种控制接口。本文固定 \(E=3\)，因此单元行为为6维，GEBD为12维。

GEBD 描述专家行为，却不直接表示当前组对输入特征的总体改变量。EBGC 同时读取式（5）中的组残差 \(\Delta_g\)，通过绝对值空间平均避免正负响应相互抵消。令控制器降维比为 \(R_c\)，隐藏宽度为 \(C_h=\max(\lfloor C/R_c\rfloor,1)\)，则

\[
\mathbf r_g=\operatorname{Mean}_{H,W}(|\Delta_g|),qquad
\mathbf h_g=\operatorname{GELU}(W_r\mathbf r_g+W_b\mathbf b_g),
\]
\[
[\boldsymbol\gamma_g^s;\boldsymbol\gamma_g^f]
=1+\tanh(W_o\mathbf h_g),
\quad W_r:C\rightarrow C_h,\quad W_b:4E\rightarrow C_h,
\quad W_o:C_h\rightarrow2K.
\tag{12}
\]

\(\boldsymbol\gamma_g^s,\boldsymbol\gamma_g^f\in\mathbb R^{B\times K}\) 分别为空间和频率通道组增益，\(K\) 必须整除 \(C\)。每个增益广播到连续的 \(C/K\) 个通道。输出采用 \(1+\tanh(\cdot)\) 形式，并通过零初始化输出映射使模块从单位增益开始训练。这里的 \(R_c\) 是 EBGC 的降维比，与 LRCE 的低秩瓶颈宽度 \(R_e\) 是两个独立参数。最终模型保留行为指导链的梯度，使重建误差能够经 EBGC 和 GEBD 传回 RDEM。

EB-SFCB 接收组尾特征 \(X=F_g^{\mathrm{pre}}\)。空间分支用两层 \(3\times3\) 卷积构造局部残差；频率分支先把通道降至 \(C_f=C/2\)，再对完整特征执行正交归一化 rFFT2。实现把复数频率特征的实部和虚部沿通道打包，通过 \(1\times1\) 卷积进行逐频率位置混合，再经 irFFT2 回到空间域：

\[
S(X)=X+\mathcal C_{s,2}^{3\times3}
\!\left(\delta\!\left(\mathcal C_{s,1}^{3\times3}(X)\right)\right),
\]
\[
Z=\delta(\mathcal C_{\downarrow}^{1\times1}(X)),\qquad
Q=\operatorname{rFFT2}(Z),
\]
\[
F(X)=\mathcal C_{\uparrow}^{1\times1}
\!\left[Z+\operatorname{irFFT2}
\!\left(\Psi([\operatorname{Re}(Q),\operatorname{Im}(Q)])\right)\right],
\quad Z\in\mathbb R^{B\times C/2\times H\times W}.
\tag{13}
\]

其中，\(\delta\) 为 LeakyReLU，\(\Psi\) 表示频域实虚部的 \(1\times1\) 混合和激活。该分支处理完整 rFFT2 表示，没有人工设置高低频阈值，也没有把通道组预先对应到特定频带。因此，本文把它表述为频率域特征混合，而不声称显式分离高频和低频。

EBGC 生成的两类增益分别作用于空间和频率分支。记 \(\operatorname{Expand}_K\) 为从 \(K\) 个组增益到 \(C\) 个通道的重复扩展，则

\[
\widetilde S_g=S(F_g^{\mathrm{pre}})\odot
\operatorname{Expand}_K(\boldsymbol\gamma_g^s),qquad
\widetilde F_g=F(F_g^{\mathrm{pre}})\odot
\operatorname{Expand}_K(\boldsymbol\gamma_g^f),
\]
\[
Y_g=\mathcal C_{\mathrm{fuse}}^{1\times1}
\!\left(\widetilde S_g\,\|\,\widetilde F_g\right),qquad
X_g=X_{g,0}+\mathcal P(Y_g).
\tag{14}
\]

基础空间残差分支、傅里叶变换与拼接融合沿用已有 SFB 的双分支组织。本文新增的关系位于跨模块接口：RDEM 显式输出专家行为，GEBD 汇总组内状态，EBGC 再联合专家行为和组残差调节两条恢复分支。这样，频率建模不再以固定融合规则处理所有样本，而是根据前序专家实际处理状态改变各通道组的响应尺度。

## 3.4 训练目标

EBSFFormer 使用像素域 \(L_1\) 损失进行端到端训练。对包含 \(N\) 对 LR—HR 图像的训练批次，重建目标为

\[
\mathcal L_{\mathrm{rec}}(\theta)
=\frac{1}{N}\sum_{n=1}^{N}
\left\|\mathcal F_\theta(I_{\mathrm{LR}}^{(n)})
-I_{\mathrm{HR}}^{(n)}\right\|_1.
\tag{15}
\]

训练不引入感知损失、对抗损失、额外频率损失或专家负载均衡损失。GCR 路由、专家响应描述和 EBGC 增益均由同一重建目标联合学习。优化器、学习率、训练迭代、数据增强以及网络实例化参数在第4.2节统一说明。
