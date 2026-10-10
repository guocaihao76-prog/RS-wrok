# EBSFFormer 修改意见中立评估

**评估对象：** `EBSFFormer_JSTARS_English_final.pdf`（2026-09-04 版本）与 `论文修改意见.txt`  
**目标期刊：** IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing（JSTARS）  
**评估日期：** 2026-09-05

## 一、结论先行

“方法部分追求数学闭合，而不是扩写成配置说明书”这一原则是正确的。SwinIR 在方法中定义主干特征、块间传播和关键注意力运算，将网络深度、通道数、窗口大小等放在实验设置或补充材料；HAT采用相同分工，并把固定宽度、头数、窗口大小和模块超参数放入 Implementation Details；MFG-HMoE 在方法中给出路由输入、权重尺寸和输出关系，而把 $N,M,K$ 放在实验设置中。IEEE 的作者指南也强调方法应支持复现，但没有要求把所有工程参数都写进方法正文。

因此，本稿不需要机械接受“补充所有尺寸、参数量、MACs、感受野配置”的建议。真正必须补的是：决定网络输出的运算、张量布局、归一化维度、广播方式、初始化方式和实验数据生成规则。


我的总体判断是：

- **应接收且必须修改：** 代码—论文一致性、核心张量关系、数据生成与划分、checkpoint 规则、Full-detach 定义、可视化解释边界、效率结论强度。
- **部分接收：** 通道/参数说明、路由统计、专家容量对照、参数匹配对照。这些可以精简写入实验设置、表注或补充材料，不必全部进入方法正文。
- **不建议接收：** 在方法中详细写 LR 数据制作流程、为每个专家强制报告 MACs、重复解释已经闭合的 $t_{g,l}$/GEBD/频域公式，或在没有消融证据时声称分组增益在稳定性和表达能力上更优。

## 二、投稿前的 P0 一致性问题
先忽略
这些问题高于普通润色，建议先处理，再决定其余意见。

## 三、逐项评估：摘要、引言与相关工作

| 建议 | 判断 | 中立分析与推荐改法 |
|---|---|---|
| 1. `significantly better` 改为 `numerically highest` | **接收，且当前已完成** | 最新 PDF 已使用 “numerically highest … among the compared methods”。建议保留 `among the compared methods` 和统一协议限定，避免把单次小差异写成统计显著。 |
| 2. 贡献按“核心机制—实现模块—实验证据”重排 | **部分接收** | 当前贡献已大致按机制、RDEM/CPR、实验排列，但拆成 RDEM、GEBD、EBGC 三个平行创新会削弱主线。建议压成三点：①跨模块行为引导；②RDEM 产生 $\pi,\rho$，GEBD/EBGC 将其与组级变化转为双分支增益；③统一协议下的精度、参数量和消融证据。不要单列四个模块制造“模块堆叠”印象。 |
| 3. 给 processing state 操作性定义 | **接收其边界意识，但需改写对象** | PDF 已给出定义，但它围绕已删除的 CPR。最终模型宜少用 `processing state`，直接称 `expert-behavior statistics`，即 routing preference $\pi$ 与 response-weighted routing proportion $\rho$。$\Delta_g$ 是独立的 group-level feature change，不是 Router 状态，也不代表单调进度或因果贡献。 |
| 4. 增加与 MFG-HMoE、MoE、状态空间和频域方法的机制级比较 | **小幅接收，当前已基本满足** | 相关工作已说明 MFG-HMoE 用多级特征进行两级路由，并指出其路由用于当前上采样专家选择；随后又区分状态空间网络传播的潜特征状态。不要再堆一段文献。只需在最终模型改为内容 Router 后同步修正一句：本文传递的是组内专家路由/响应统计，而非累计变化 Router。避免“all existing methods”式绝对判断。 |

## 四、逐项评估：图片

| 建议 | 判断 | 中立分析与推荐改法 |
|---|---|---|
| 1. Fig. 2 强化“前部产生行为、后部使用行为” | **接收，但只加关键接口** | 图中实线/虚线和 $\Delta_g$ 已较清楚。建议在虚线输出处标 $t_{g,l}\in\mathbb R^{B\times 2E}$，GEBD 输出处标 $b_g\in\mathbb R^{B\times4E}$，并让 $b_g$ 与 $\Delta_g$ 两条输入明确汇入 EBGC。不要再把所有中间尺寸塞进总图。Fig. 3 则必须删除 group anchor/CPR 路径。 |
| 2. Fig. 5 将 Ours 改为 EBSFFormer | **接收，低成本格式修正** | 图内方法名统一为 `EBSFFormer`；若表格需要强调作者方法，可保留 `EBSFFormer (Ours)`。同一篇稿件不要在图中混用 `Ours`、`Our` 和模型全名。 |

## 五、逐项评估：方法部分

### 1. 式 (1)--(10) 集中列出全部张量维度

**判断：部分接收。**

当前稿件已经定义 $F_0\in\mathbb R^{B\times C\times H\times W}$、token 化算子 $\mathcal S$、$X_g$ 和组深度 $D_g$。不建议再集中堆一张符号表，也不应加入正文中未实际使用的 $\mathcal P/\mathcal P^{-1}$。应在变量首次出现处补齐以下最小闭环：

\[
X_{g,0}=X_{g-1}\in\mathbb R^{B\times HW\times C},
\qquad
F_{g-1}=\mathcal S^{-1}(X_{g,0}),
\]

\[
F_g^{\mathrm{pre}}=\mathcal S^{-1}(X_{g,D_g}),
\qquad
\Delta_g=F_g^{\mathrm{pre}}-F_{g-1}
\in\mathbb R^{B\times C\times H\times W}.
\]

这样即可唯一追踪组输入、组尾特征和组残差，无需逐式重复 $B,C,H,W$。

### 2. 说明 LN、$\mathcal S$ 和累计变化为何不采用相同归一化

**判断：因代码变化而部分接收。**

建议保留一句：LN 沿 token 的通道维 $C$ 计算，并使用可学习仿射参数；$\mathcal S$ 与 $\mathcal S^{-1}$ 只重排布局，不含参数或归一化。删除“为何 Router 的累计变化不归一化”，因为最终 Router 不再接收累计变化。对组尾 $\Delta_g$ 可说明 EBGC 使用 (operatorname{Mean}_{H,W}(|\Delta_g|))，保留其作为组级净变化幅值的含义。

### 3. 在式 (1) 补 LR 生成、颜色空间、边界、裁剪顺序

**判断：不接收放置位置，接收实验可复现性要求。**

式 (1) 只需定义退化算子 $D_s$。具体 `MATLAB imresize`、antialias 设置、HR/LR 生成顺序、测试边界裁剪和 Y 通道转换应放在 Section IV-A/B/C。把这些写进方法开头会打断网络叙述。正文用 2--3 句即可，完整脚本放代码仓库。

### 4. 区分 PFA/ConvFFN/窗口配置与新增模块

**判断：必须接收，但重点不是再做一张庞大配置表。**

先核定真实骨干来源。建议在 III-A 用一段话明确：哪些来自已引用骨干，哪些只替换专家，哪些是新增跨模块接口。固定的 $C=180$、头数、窗口大小、组深度继续放 IV-B。参数归因可由 Table III 的 A--E 路径承担，不必另做逐层参数表；但 Model A 必须与实际代码一致。

### 5. Softmax 维度、矩阵尺寸、独立 Router 与路由塌缩

**判断：描述部分接收；统计实验为推荐项而非硬性要求。**

旧稿对 Softmax 维度、矩阵尺寸、每 EBRU 独立生成以及 dense participation 已写清楚，但公式对应旧 CPR。改成最终内容 Router 后，应重新给出 $W_1\in\mathbb R^{C_h\times C}$、$W_2\in\mathbb R^{E\times C_h}$ 和沿专家维归一化。

由于三个专家全部 dense 执行，不存在稀疏 MoE 常见的计算负载失衡；但可能出现权重长期偏向某个专家。若篇幅允许，建议在补充材料报告数据集级 $\pi$ 的均值、标准差或直方图。它能增强“输入自适应”证据，但不是方法数学闭合的必需条件。

### 6. 继续补充 CPR 新增分支、参数和绝对值丢失符号问题

**判断：不接收；应删除 CPR。**

该建议针对已经删除的机制。最终 Router 没有累计变化的绝对值分支，因此不应再讨论其方向信息损失、额外参数或训练方式。真正需要回答的是：为什么保留 $\pi$ 与 $\rho$ 并跨模块传递，而不是为何 Router 需要 processing state。

### 7. 强调专家是预定义算子角色，并报告通道数、参数量和 MACs

**判断：前半接收且当前基本完成；后半仅部分接收。**

方法第 5 页已明确名称表示预定义算子角色，不代表网络自动发现稳定语义，Fig. 8 也称 exploratory。内部宽度 22 与 rank 8 已放 IV-B，位置合理。可以在补充材料给每个分支的参数量，但没有必要在方法正文逐个列 MACs，特别是在当前 FFT/SMM 计数尚未闭合时。专家移除后的整网参数量已在 Table IV 提供容量信息。

### 8. 补充 $\alpha$ 的独立性、形状和训练后统计

**判断：接收最小定义，不要求新增统计。**

代码中每个 EBRU 有一个独立可学习标量 $\alpha_{g,l}$，它在通道和空间位置上广播，初值为 $10^{-3}$。方法中补这一句即可。除非论文要声称“训练后自动形成阶段规律”，否则不必报告所有 $\alpha$ 的最终范围，也不需要为初值单独做消融。HAT 对关键缩放因子做消融，是因为该因子直接支撑其设计结论；这不构成所有论文都必须消融每个初始化常数的规则。

### 9. 补充 EBGC 增益形状、(K)、初始化和分组取舍

**判断：大部分已满足；补初始化即可。**

式 (27) 后已说明 $K\mid C$、连续通道组、广播方式和增益范围；IV-B 已给 $K=6$。应再补一句：EBGC 最后一层的权重与偏置初始化为零，因此训练开始时 $\gamma_g^s=\gamma_g^f=1$。这比泛泛声称“更稳定”更有信息量。

没有标量/分组/逐通道消融时，不宜宣称 $K=6$ 在稳定性、参数量和表达能力之间最优。可仅称其为固定的 grouped-gain implementation，并将选择依据放实验设置。

### 10. 再核对式 (22) 的 $\epsilon$、范围和零响应

**判断：当前公式基本正确，只建议补零响应说明。**

与代码一致的形式为

\[
e_{g,l,k}=\operatorname{Mean}_{C,H,W}
\left(|\mathcal E_k(M_{g,l})|\right),
\]

\[
\rho_{g,l,k}=
\frac{\pi_{g,l,k}e_{g,l,k}+\epsilon\pi_{g,l,k}}
{\sum_{j=1}^{E}\pi_{g,l,j}e_{g,l,j}+\epsilon}.
\]

因为 $\sum_k\pi_{g,l,k}=1$，所以 $\sum_k\rho_{g,l,k}=1$，且 $0\le\rho_{g,l,k}\le1$。$\epsilon$ 是当前浮点类型的 machine epsilon，不应硬写成固定数值。所有专家响应为零时，$\rho=\pi$。当前稿件已经正确说明 $\rho$ 不是因果贡献，应保留。

### 11. 强调式 (31)--(32) 是特征级调制，并增加对照

**判断：文字接收；新增实验不必重复。**

建议补一句：EBGC 在分支融合前对空间和频率特征逐通道组缩放，不是对 SR 输出做后处理。Model D 的 Static SFB 已等价于固定增益为 1，Model D→E 已是最直接的“无调制→行为调制”对照。无需再增加一个同义的 fixed-gain 实验。若要比较普通拼接，Static SFB 也已经保留了普通拼接融合。

### 12. 补充频域输出尺寸、复数重组、共轭对称、归一化和边界

**判断：当前基本闭合，部分接收为一处尺寸澄清。**

现稿已给 one-sided rFFT2 尺寸、实虚部拆分/重组、`norm=ortho`、目标空间尺寸、无额外 padding/windowing，并明确不是严格高低频分解。建议只再明确 packed tensor 为

\[
[\operatorname{Re}(Q),\operatorname{Im}(Q)]
\in\mathbb R^{B\times 2C_f\times H\times(\lfloor W/2\rfloor+1)},
\]

混合后沿通道拆回两个 $C_f$ 张量。`irFFT2` 按 one-sided 表示重建实值输出，不必展开一整段共轭对称理论。

### 13. 明确 (t) 的顺序、形状及非像素级属性

**判断：不需再扩写，当前已满足。**

式 (23) 已给

\[
t_{g,l}=[\pi_d,\pi_c,\pi_s,\rho_d,\rho_c,\rho_s]
\in\mathbb R^{B\times2E},
\]

并说明 DDE--LRCE--MSSE 顺序在所有 EBRU/EBRG 中固定，$\pi,\rho$ 是样本级而非像素级量。只需在删除 CPR 后把“由 CPR 产生”改成“由 content router 产生”。

### 14. 补充 GEBD 形状、统计维度、$\epsilon$ 和不同深度接口

**判断：不需新增，当前已满足。**

式 (24)--(25) 已给 $T_g\in\mathbb R^{B\times D_g\times2E}$、沿 $D_g$ 的均值和总体标准差、$\epsilon_{\mathrm{std}}=10^{-8}$，以及 $b_g\in\mathbb R^{B\times4E}$。文本也说明不同 $D_g$ 下输出宽度固定。这部分已达到甚至高于同类论文常见细度。

### 15. 把跨模块接口提升为方法核心总结

**判断：观点接收，但当前已有重复，不建议再加一段。**

III-A 末尾和 III-C 末尾已经两次总结“专家路由/响应→组级行为→双分支增益”，结论又重复一次。应保留 III-C 末尾最完整的一段，压缩 III-A 的重复文字。最终表述应与新代码一致：

> The cross-module interface aggregates routing preferences and response-weighted proportions from preceding expert units, combines them with the group-level feature change, and predicts grouped gains before spatial--frequency fusion.

不要再称 CPR 是接口的一部分。

## 六、逐项评估：实验部分

| 建议 | 判断 | 中立分析与推荐改法 |
|---|---|---|
| 1. 补 DIOR/DOTA 900 个 crop 的来源、重叠、边界和 HR/LR 顺序 | **接收，属于最低限度复现信息** | 当前只写 “900 randomly extracted 512×512 crops”。建议再用 1--2 句给出：从哪个官方 split/多少幅原图抽取、随机种子或固定文件清单、是否允许同一原图多个 crop/是否重叠、边界不足时舍弃还是填充、先裁 HR 再下采样还是整图下采样后配对裁剪。若正文拥挤，可把文件清单和脚本放仓库。DOTA 的具体规则目前仍需作者核对，不能照搬 DIOR。 |
| 2. 补 AID 划分、随机种子、图像级不重叠和派生样本泄漏 | **接收，但无需长篇** | 当前已写 3000 张训练、900 张测试、每类 100/30 且 nonoverlapping。再说明该划分是沿用哪篇论文/公开协议，或由本文自行构造；若随机划分则给 seed，若无可追溯 seed 则发布文件名列表。训练 patch 是在线随机裁剪，不必虚构“固定裁剪数量”。明确同一原始图像不会同时进入训练和测试即可。 |
| 3. 为 rank 8 做依据并建专家配置表 | **通常不接收** | rank 8、内部宽度 22 已在 IV-B 报告；LRCE 的门控形状和广播已在方法给出。除非声称三个专家容量严格可比，或审稿人专门质疑 rank，没必要新增配置表。可将 “lightweight implementation setting” 保留为中性说明，不写“optimal”。 |
| 4. 补 patch、batch、迭代、调度、预训练、增强和 checkpoint 规则 | **部分已完成，缺项必须补** | 当前已有 batch 6、420k、学习率及里程碑、增强、L1、seed、EMA/AMP 状态。还需补 GT training patch $192\times192$（对应 LR $48\times48$）、是否从头训练/是否加载预训练权重、验证频率、最终 checkpoint 选择规则及是否使用早停。若按最佳 AID 验证值选模型，应明确这会用 in-domain validation 进行选择，DIOR/DOTA 不参与选择。 |
| 5. 将 unified 具体化并给基线版本 | **接收，但适合表注/补充材料** | 正文一句概括相同 AID split、MATLAB bicubic 脚本、420k 迭代、增强、损失、评估脚本和 checkpoint 规则；另在补充表列基线代码仓库、commit/tag、必要适配和参数量。不能只写 “all models are retrained” 而不说明例外。相同训练预算是一种透明政策，但不等同于每个架构都获得最优调参，结论应限定为统一预算下比较。 |
| 6. 增加多样本 $\pi,\rho$、增益统计并弱化专家语义 | **弱化结论应接收；新增统计为推荐项** | 当前 Fig. 8 已称 exploratory，但正文仍用两个样例解释 LRCE/DDE 角色。若不增加数据集级统计，就把“consistent with predefined roles”改为“provides a possible operator-level interpretation”。若能低成本从最终 checkpoint 导出数据集均值/分布，建议放补充材料，不必挤占正文。 |
| 7. Table III 不能证明 RDEM 优于 HoEM；建议匹配参数/MACs | **接收结论边界，不强制新增对照** | 当前稿件已承认 B/C 精度相近，方向正确。把 B→C 定位为“结构角色替换”，不要称 RDEM 更优；将 D→E 作为跨模块引导的主证据。只有要主张 RDEM 本身优于 HoEM 时，才需要参数/MACs 匹配的直接实验。 |
| 8. 弱化 DDE/LRCE 语义归因 | **接收** | 单次专家移除和两个可视化样例只能表明各分支在当前设置下非完全冗余，不能推出道路、建筑等稳定语义分工。建议把现句改成可能解释，并明确角色来自算子设计。 |
| 9. 补 LAM/DI 与 ERF 的生成和归一化规则 | **接收最小协议；不必在正文展开算法推导** | Fig. 6 已说明 DI 不等于质量，做得正确。仍应在 caption、实验设置或补充材料说明 LAM 的目标区域、baseline/path、积分步数、通道聚合和归一化；ERF 说明目标输出、梯度/响应聚合、样例、归一化范围和随机性。若每个模型独立归一化，应明确只能比较空间分布，不能比较绝对强度。 |
| 10. 明确 Full-detach 截断位置和小差异 | **必须接收，当前文字不准确** | 当前代码同时对 `residual_descriptor` 和 `expert_descriptor` 执行 detach；它切断控制分支回到前序特征、Router/专家的附加梯度，但不冻结主干，也不改变前向数值或参数量。正文只说 “from the behavior descriptor to RDEM” 不完整。0.0030 dB/0.0001 是单种子小差异，只能作为当前协议下观察；若要主张端到端梯度有稳定收益，需多种子。 |

## 七、逐项评估：表格

### 11. Table VI 的参数量差异与参数匹配对照

**判断：解释参数来源必须接收；新对照部分接收。**

GEBD 描述符只有 (4E=12) 维，而组残差描述符为 $C=180$ 维，两者投影到同一隐藏维时，输入投影参数量自然不同。因此 Table VI 不能把两行的精度差异完全解释为“信息源更有效”。建议在表注说明参数差异来自 `expert_projection` 与 `residual_projection` 的输入维度。

Static SFB 已经是固定增益为 1 的对照，不必再重复做 fixed-gain。若论文要比较 GEBD 与 GR 谁更有信息量，最好增加参数匹配 MLP；若不增加，则把结论限定为“各输入单独启用时均优于 Static SFB，组合取得当前最高值”，不比较二者的纯信息效率。

此外，当前正式仓库没有发现 Table VI 各行对应的完整训练 YAML。投稿前应归档每行配置、checkpoint 和日志，否则即使文字解释正确，仍缺少证据链。

### 12. Table VII 的参数差异和累计变化结论

**判断：不接收“继续完善表格”，应删除整表。**

原因不是篇幅或参数匹配，而是最终 14.8 M 代码没有累计变化 Router。若未来恢复历史对照，它也只能说明某个旧实现和单次训练下的数值差异，不能作为最终模型组成或核心证据。

## 八、逐项评估：结论

**建议：模型在参数量、MACs 与指标之间有竞争力，但运行效率并非全面优于 FAT。**  
**判断：接收，但先解决 MACs 计数可信度。**

最新结论已经使用 “competitive trade-off between parameter count and reconstruction accuracy”，方向正确。建议在 Table II 讨论末尾补一句：EBSFFormer 的 P95 latency 低于 FAT，但 median latency、吞吐率和峰值显存没有优势，因此本文不主张全面运行效率提升。JSTARS 不要求单列“Limitations”小节，把这句话放在效率结果附近比塞进结论更自然。

若 MACs 尚不能完整计数，结论暂时不要写“parameters, MACs, and accuracy”三者折中，只写经验证的参数量—重建精度折中和实测延迟现象。

## 九、建议的修改优先级

### 第一优先级：不解决就不建议投稿

1. 选择并锁定真实模型。按当前决定，应以 14,800,503 参数全局内容 Router 为准。
2. 删除 CPR、$A_g$、单元级 $R_{g,l}$、$W_p$、Table VII，并重画 Fig. 3。
3. 核对 Fig. 8、Table III--VI 的 checkpoint/config/log 是否属于同一最终模型。
4. 回查 MFG-HMoE 的 DOTA `31.3524`。
5. 核对 PFA/ConvFFN/MEPA 的真实来源及 Model A 是否确为标准 SwinIR。
6. 解决 66.00 G MACs/132.00 G FLOPs 的计数证据。

### 第二优先级：建议正文内最小补充

1. 局部补齐 $F_{g-1}$、$F_g^{\mathrm{pre}}$、$\Delta_g$ 的关系和形状。
2. 用最终内容 Router 的真实公式替换式 (11)--(14)。
3. 说明每个 EBRU 的 $\alpha_{g,l}$ 是独立标量；说明 EBGC 输出层零初始化、初始增益为 1。
4. 在 IV-A/B/C 补训练 patch、LR 生成顺序、AID/DIOR/DOTA 固定划分与 checkpoint 选择。
5. 修正 Full-detach 的梯度截断描述。
6. 弱化专家语义和 LAM/ERF 的解释强度。

### 第三优先级：有篇幅或补充材料时再做

1. 数据集级 $\pi,\rho$ 和增益分布。
2. GEBD/GR 参数匹配控制器。
3. 每个专家的独立参数量；不建议在 MACs 未闭合前报告分支 MACs。
4. LAM/ERF 完整生成参数和 baseline 代码版本表。

## 十、建议的最终方法结构

为了避免继续膨胀，方法部分可保持三节：

1. **Network Architecture：** 输入/输出、空间—token 变换、EBRG 主干、组残差和跨模块接口。
2. **Role-Differentiated Expert Mixer：** 全局内容 Router、DDE/LRCE/MSSE、dense fusion、$\alpha$、$\pi/\rho$ 行为向量。
3. **Expert-Behavior-Guided Spatial--Frequency Collaboration：** GEBD、EBGC、增益广播、空间/频率分支和融合。

固定的 $C=180$、六个头、组深度、内部宽度 22、rank 8、$K=6$、训练 patch、batch、迭代和学习率均保留在 IV-B。数据划分和 LR 制作放 IV-A，指标与边界裁剪放 IV-C。这样既满足数学闭合，也不会把方法写成配置文件说明。

## 十一、参考依据

- [IEEE Author Center: Structure Your Article](https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/create-the-text-of-your-article/structure-your-article/)：方法应直观说明做了什么以及如何完成，并支持复现；未要求所有工程配置进入方法正文。
- [SwinIR: Image Restoration Using Swin Transformer](https://arxiv.org/html/2108.10257)：方法部分定义主干特征、块级传播和注意力张量；网络宽度、深度、窗口与训练细节集中在实验设置或补充材料。
- [HAT: Hybrid Attention Transformer for Image Restoration](https://arxiv.org/html/2309.05239v3)：方法定义关键模块和运算，把 $C$、头数、窗口大小、$\alpha,\beta,\gamma$ 放在 Implementation Details，并只对直接支撑设计选择的超参数做消融。
- [MFG-HMoE: Heterogeneous Mixture of Experts for Remote Sensing Image Super-Resolution](https://arxiv.org/html/2502.09654v2)：方法给出 MFA、两级路由、权重尺寸与输出关系；$N,M,K$ 和训练预算放在实验设置。正式发表版本 DOI：[10.1109/LGRS.2025.3557928](https://doi.org/10.1109/LGRS.2025.3557928)。

## 十二、仍需作者核对的信息

以下内容不能从当前 PDF 和正式代码唯一确定，不应自行补写：

1. DIOR/DOTA 900 个 crop 分别来自哪些官方 split、多少幅原图，以及 DOTA 的具体裁剪规则。
2. 512×512 HR crop 与 LR 的确切生成顺序、边界不足处理和是否允许重叠。
3. AID 划分的来源论文/公开文件列表或生成 seed。
4. 最终 checkpoint 的选择规则、验证频率以及是否从头训练。
5. Table III--VI 和 Fig. 8 对应的最终 14.8 M checkpoint、配置、日志与生成脚本。
6. MFG-HMoE 的 DOTA 原始 PSNR。
7. SMM/FFT 的完整 MACs 计数规则。

在这些事实确认前，建议只先完成不依赖未知信息的结构性修改，不要凭同类论文惯例填入具体数值。
