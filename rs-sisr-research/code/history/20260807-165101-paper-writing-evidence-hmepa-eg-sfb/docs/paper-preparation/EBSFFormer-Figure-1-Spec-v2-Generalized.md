# Figure 1：EBSFFormer 总体架构（v2 通用符号版）

## 目的

- 读者结论：EBSFFormer 由浅层特征提取、可配置的深层组、主体残差和重建头构成；每个深层组把组内专家行为聚合后用于调节组尾空间—频率恢复。
- 放置位置：方法 3.1 节。
- 形式：IEEE 双栏通栏矢量图；SVG 为可编辑源，PDF/PNG 为导出物。

## 证据与范围

- 实现依据：`basicsr/archs/efmsr_arch.py`、`basicsr/archs/h_mepa.py`、`basicsr/archs/sfb.py`，commit `490147d31bf6cfc3906247bc73d3816da6d22fb6`。
- 网络规模采用通用符号：主干宽度 \(C\)、深层组数 \(G\)、第 \(g\) 组深度 \(D_g\)、倍率 \(s\)。
- 三专家 RDEM 是方法定义；组数、深度、宽度和 ×4 实例值不写入图主体。
- 图中不展开 PFA 内部注意力、RDEM 三专家细节或 FFT 实虚部计算。

## 内容与视觉语法

1. 总体主链：`LR → Shallow 3×3 Conv → G_1 … G_G → Body 3×3 Conv → body residual → LR skip → Reconstruction Head (PixelShuffle ×s) → SR`。
2. 组内主链：`F_{g-1} → D_g × [RDEM → PFA(W/SW) → ConvFFN] → F_g^pre → EB-SFCB → group skip → F_g`。
3. 行为链：各 RDEM 输出 `[π,ρ]`，经 GEBD 聚合后进入 EBGC，产生空间与频率分支增益。
4. 深灰实线表示特征流；橙色虚线表示专家行为指导流；细灰实线表示由特征派生的组残差描述。

## 图注草案

**图1 EBSFFormer总体架构及深层组结构。** 网络由浅层特征提取、\(G\) 个深层组、主体残差和倍率为 \(s\) 的重建头构成。第 \(g\) 组串联 \(D_g\) 个 RDEM—PFA—ConvFFN 恢复单元，并将组内专家行为聚合后用于调节组尾 EB-SFCB。实线表示特征流，虚线表示专家行为指导流。本文使用的具体规模和 ×4 实例在第4.2节给出。

## QA

- [x] 图主体不固定为六组、180通道或×4。
- [x] RDEM、PFA、ConvFFN、GEBD、EBGC 和 EB-SFCB 的顺序与代码一致。
- [x] group skip 与组残差控制输入分开绘制。
- [x] 未把专家设计职责写成已被行为分析证明的语义专门化。

