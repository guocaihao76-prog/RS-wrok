# EBSFFormer 的 Remote Sensing / MDPI 引用更新候选

日期：2026-09-09  
范围：本轮只形成候选和替换映射，不修改 `EBSFFormer.tex` 或 `references.bib`。

## 现状与原则

当前参考文献共 65 条，其中 DOI 前缀为 IEEE 的文献 42 条，`Remote Sensing` 文献只有 1 条，即 `Yu2022`。这不会自动构成投稿问题，但 Related Work 对 `Remote Sensing` 中与本文高度相近的工作覆盖不足，尤其缺少遥感 Transformer、条带注意力、空间--频率协同和 Mamba 类工作。

Remote Sensing 官方要求 Introduction 仔细回顾研究现状并引用关键文献，但 MDPI 的引用政策同时禁止为了期刊、作者或关系而进行偏好性引用。因此，下列文献按“支持当前论断的直接程度”筛选，不建议设置本刊引用数量配额，也不建议替换数据集原始论文、基础算法论文或实际参加实验比较的方法论文。

## A 级：建议本轮实际采用

| 候选 | 官方来源 | 与本文关系 | 建议替换或加入位置 |
|---|---|---|---|
| **A Review of Image Super-Resolution Approaches Based on Deep Learning and Applications in Remote Sensing** (2022) | *Remote Sens.* 14, 5423. DOI: [10.3390/rs14215423](https://doi.org/10.3390/rs14215423) | 遥感 SR 专门综述，覆盖任务定义、数据集、指标、CNN/Transformer 和遥感应用 | **替换 `Hoque2019`**：第 70 行第一句保留通用综述 `Wang2021`，将会议论文 `Hoque2019` 换成本综述；第 98 行也可用它支撑遥感 SISR 演进概述 |
| **Single-Image Super Resolution of Remote Sensing Images with Real-World Degradation Modeling** (2022) | *Remote Sens.* 14, 2895. DOI: [10.3390/rs14122895](https://doi.org/10.3390/rs14122895) | 直接讨论传感器、模糊、噪声及 bicubic 与真实退化之间的差距，并使用 AID | **新增**：第 70 行 “Imaging distance, sensor resolution...” 之后；第 748 行 bicubic 局限与未来真实退化评价之后。不要替换数据集或基础退化引用 |
| **Remote Sensing Image Super-Resolution Based on Dense Channel Attention Network** (2021) | *Remote Sens.* 13, 2966. DOI: [10.3390/rs13152966](https://doi.org/10.3390/rs13152966) | 遥感 SISR、密集特征复用、通道与空间注意力，和第 98 行的 CNN/attention 综述完全对应 | **替换 `Li2021`**：第 98 行遥感多尺度注意力和残差通道建模的引用组中，用本论文替换 LNCS 论文 `Li2021`；`Haut2019`、`Zhang2020` 应保留 |
| **Enhanced Window-Based Self-Attention with Global and Multi-Scale Representations for Remote Sensing Image Super-Resolution** (MSGFormer, 2024) | *Remote Sens.* 16, 2837. DOI: [10.3390/rs16152837](https://doi.org/10.3390/rs16152837) | 针对遥感图像大范围、远距离相似像素和多尺度目标，设计全局/局部窗口注意力与多尺度卷积分支 | **新增或替换 `Xiao2023`**：第 101 行遥感 Transformer 句。建议保留早期 `Lei2022`，用 MSGFormer 替换同类跨尺度层次 Transformer `Xiao2023`，或将两者并列但控制总引用数 |
| **DESAT: A Distance-Enhanced Strip Attention Transformer for Remote Sensing Image Super-Resolution** (2024) | *Remote Sens.* 16, 4251. DOI: [10.3390/rs16224251](https://doi.org/10.3390/rs16224251) | 使用水平/垂直条带窗口、距离先验和 AID ×4；与本文方向边缘、条带算子和扩大感受野高度相关 | **新增**：第 101 行遥感 Transformer 综述句；也应在第 216--279 行介绍 RDEM 条带专家之前增加一句差异说明。它不是卷积条带专家，不能写成本文算子的直接来源 |
| **Multi-Window Fusion Spatial-Frequency Joint Self-Attention for Remote-Sensing Image Super-Resolution** (MWSFA, 2024) | *Remote Sens.* 16, 3695. DOI: [10.3390/rs16193695](https://doi.org/10.3390/rs16193695) | 在遥感 SISR 中并行空间/频率注意力并融合相似纹理窗口，是本文 EB-SFCB 最直接的相邻工作之一 | **优先新增**：第 79、110 和 112 行的空间--频率段落。可在第 79/110 行**替换自然图像去模糊论文 `Kong2023`**，但要相应把 “frequency-domain feature interaction” 改成遥感空间--频率联合建模 |
| **DFSMamba: A Spatial--Frequency Collaborative Modeling Framework for Remote Sensing Image Super-Resolution** (2026) | *Remote Sens.* 18, 1910. DOI: [10.3390/rs18121910](https://doi.org/10.3390/rs18121910) | Mamba + 双向长程建模 + DFT 空间--频率协同；使用 AID、DOTA 等数据集，和本文题目及技术主线极为接近 | **必须新增并讨论差异**：第 110--112 行。建议明确 DFSMamba 从当前特征进行 Mamba/DFT 联合建模，而 EBSFFormer 使用前序专家行为统计调制后续双分支。不能只列出题目而不比较机制 |
| **ConvMambaSR: Leveraging State-Space Models and CNNs in a Dual-Branch Architecture for Remote Sensing Imagery Super-Resolution** (2024) | *Remote Sens.* 16, 3254. DOI: [10.3390/rs16173254](https://doi.org/10.3390/rs16173254) | 遥感 SISR 中 CNN 与状态空间双分支，直接支持长程依赖和遥感结构复杂性论述 | **新增**：第 112 行第一句 state-space restoration 概述。保留实际对比模型 `MambaIR`、`MaIR`、`MambaIRv2`，不要为了换刊物而从表格引用中删除它们 |
| **AERO: Arbitrary-Scale Equivariant Resolution Operator for Remote Sensing Image Super-Resolution** (2026) | *Remote Sens.* 18, 2823. DOI: [10.3390/rs18162823](https://doi.org/10.3390/rs18162823) | 直接对应遥感任意尺度、方向/旋转等变和高频结构保持 | **替换 `Hu2019` 或作为第三篇加入**：第 107 行 arbitrary-scale 句。建议保留基础方法 `Chen2021b`，用 AERO 替换较早的通用 Meta-SR `Hu2019`，从而同时保留基础与遥感最新进展 |

采用上述 9 篇后，`Remote Sensing` 文献可由 1 篇增加到约 10 篇；其中 4 篇是替换，5 篇是新增，参考文献总量约从 65 增至 70。最终数量取决于是否同时保留 `Xiao2023` 与 `Hu2019`。

## B 级：根据段落长度择优加入

| 候选 | 官方来源 | 适合的位置与限制 |
|---|---|---|
| **An Efficient Hybrid CNN-Transformer Approach for Remote Sensing Super-Resolution** (EHNet, 2024) | *Remote Sens.* 16, 880. DOI: [10.3390/rs16050880](https://doi.org/10.3390/rs16050880) | 第 101 行或第 98 行结尾，用于遥感 CNN--Transformer 混合与效率；若已加入 MSGFormer、DESAT，不必三篇全部堆在同一句 |
| **Activated Sparsely Sub-Pixel Transformer for Remote Sensing Image Super-Resolution** (SSTNet, 2024) | *Remote Sens.* 16, 1895. DOI: [10.3390/rs16111895](https://doi.org/10.3390/rs16111895) | 第 101 行 Transformer RSISR；使用 AID/UCMerced。与本文专家行为和空间--频率机制距离较远，优先级低于 MSGFormer/MWSFA |
| **SRBPSwin: Single-Image Super-Resolution for Remote Sensing Images Using a Global Residual Multi-Attention Hybrid Back-Projection Network Based on the Swin Transformer** (2024) | *Remote Sens.* 16, 2252. DOI: [10.3390/rs16122252](https://doi.org/10.3390/rs16122252) | 第 98 行 back-projection 后或第 101 行 Swin Transformer 后。应保留 back-projection 奠基论文 `Haris2018`，本篇作为遥感专门发展补充 |
| **A Multi-Scale Windowed Spatial and Channel Attention Network for High-Fidelity Remote Sensing Image Super-Resolution** (MSWSCAN, 2025) | *Remote Sens.* 17, 3653. DOI: [10.3390/rs17213653](https://doi.org/10.3390/rs17213653) | 第 98 行多尺度/空间/通道注意力；可作为 DCAN 的更新替代，但两篇不必同时加入 |
| **Mamba for Remote Sensing: Architectures, Hybrid Paradigms, and Future Directions** (2026) | *Remote Sens.* 18, 243. DOI: [10.3390/rs18020243](https://doi.org/10.3390/rs18020243) | 第 112 行 Mamba 遥感背景；属于广泛综述，若正文空间有限，DFSMamba 与 ConvMambaSR 两篇原始研究优先 |
| **Transformers in Remote Sensing: A Survey** (2023) | *Remote Sens.* 15, 1860. DOI: [10.3390/rs15071860](https://doi.org/10.3390/rs15071860) | 第 101 行 Transformer 遥感背景；它覆盖多种遥感任务，针对 RSISR 的直接性不如 MSGFormer/DESAT，因此作为补充而非核心引用 |
| **TESR: Two-Stage Approach for Enhancement and Super-Resolution of Remote Sensing Images** (2023) | *Remote Sens.* 15, 2346. DOI: [10.3390/rs15092346](https://doi.org/10.3390/rs15092346) | 适合第 110 行 perceptual/generative restoration 或 Introduction 的遥感 Transformer 进展。本文采用像素保真协议，与两阶段 diffusion 目标不同，需明确这种差异 |

## 不建议替换的现有引用

- `Xia2017`、`Li2020`、`Xia2018`：AID、DIOR、DOTA 的原始数据集论文，必须保留，不能用引用这些数据集的 RS 二手文章替代。
- `Kim2016`、`Lim2017`、`Zhang2018a`、`Liang2021`：实际比较方法或关键架构的原始论文，必须保留。
- `Wang2004`：SSIM 原始论文，必须保留。
- `Shi2016`：PixelShuffle/亚像素卷积的原始论文，方法定义处应保留。
- `Shazeer2017`、`Fedus2022`：MoE 基础工作。Remote Sensing 中暂未找到与本文同等直接的“遥感图像超分辨率 MoE 路由”论文，不能用仅仅包含 expert 一词的非 SR 文章替代。
- `Chen2025`：当前最接近本文的遥感 MoE 超分辨率工作，也是实验对比方法，必须保留。
- `Yan2025`、`Xiao2025`：频率与遥感 Mamba 的直接相关论文，应与 MWSFA、DFSMamba 并列形成更完整的技术谱系，而不是全部换成 MDPI。

## 推荐的正文调整框架

更新引用时不要只改 `\cite{}`。建议同步调整四处论述：

1. **第 70 行**：用遥感 SISR 综述和真实退化论文支撑遥感应用、传感器和退化特征。
2. **第 98--101 行**：把遥感 CNN 与 Transformer 的发展单独写清楚，加入 DCAN、MSGFormer、DESAT，避免全部依赖自然图像 SR 文献。
3. **第 110--112 行**：将 MWSFA 和 DFSMamba 写成本文最直接的相邻工作，明确它们使用当前特征进行空间--频率处理，而本文传递并聚合前序专家行为作为跨模块控制信号。
4. **第 107、748 行**：分别用 AERO 和真实退化论文支撑 arbitrary-scale 与 bicubic 局限，避免只在结尾无引用地列未来方向。

## 与本任务相关的 Remote Sensing 官方要求

- [x] Introduction 应仔细回顾当前研究状态并引用关键论文。
- [x] 参考文献按正文首次出现顺序编号，正文中使用方括号数字形式。
- [x] 参考文献必须真实阅读和核验；不应从其他文章机械复制参考文献。
- [x] 不应为了期刊、作者或机构而进行偏好性或过量引用。
- [ ] 实施阶段应逐篇读候选论文的 Abstract、Related Work、Method 和实验设置，确认正文论断与来源真正对应后再写入 `.bib`。
- [ ] 实施后重新编译，检查编号顺序、重复 DOI、孤立 BibTeX 条目和正文中未定义引用键。

官方依据：

- Remote Sensing Instructions for Authors: <https://www.mdpi.com/journal/remotesensing/instructions>
- MDPI Research and Publication Ethics: <https://www.mdpi.com/ethics>
- MDPI Reference List and Citations Style Guide: <https://www.mdpi.com/authors/references>
