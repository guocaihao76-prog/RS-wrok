# AID x4 局部归因图对比规范

## Purpose

- Reader takeaway：对于相同遥感局部结构，不同 SR 模型利用 LR 输入信息的空间分布存在差异。
- Paper claim supported：LAM/DI 行为分析；该图不单独证明重建性能提升或模块因果性。
- Figure type：定量行为分析与归因密度图。
- Final placement and format：实验分析章节，双栏横向图；PDF/SVG 为正式版本，PNG 为预览。

## Evidence and scope

- 公式来源：Gu and Dong, CVPR 2021，https://arxiv.org/abs/2011.11036 。
- 官方实现来源：https://github.com/X-Lowlevel-Vision/LAM_Demo 。
- 数据：AID validation HR 的 `airport_102.png`、`parking_104.png`、`playground_104.png`。
- 模型：SwinIR、RGT、FAT、Ours SFB-only；全部严格加载 AID x4 checkpoint。
- Not shown：注意力权重、理论感受野、PSNR/SSIM/LPIPS 和最终异构专家模型。

## Panels and content

| Panel | Message | Verified elements | Labels |
| --- | --- | --- | --- |
| 每行 HR | 固定目标区域 | 原始 HR 与 32×32 红框 | 图像名 / HR |
| 每模型上行 | 平滑后的贡献区域 | KDE 使用白至红色图并与共享 Bicubic LR 混合 | Area of Contribution、模型名与该 ROI 的 DI |
| 每模型下行 | 未平滑的局部归因 | 原始绝对归因按各自最大值归一化，白至红色、最近邻显示 | LAM Attribution |

模型顺序固定为 `SwinIR → RGT → FAT → Ours`。三行分别对应 airport、parking 和 playground；实验来源部分继续注明 Ours 使用 SFB-only checkpoint。

## Visual grammar

- Reading order：每张图左侧为跨两行的 HR 定位图，右侧从左到右为四个模型；上行为贡献区域，下行为原始 LAM。
- Color meaning：遵循官方 Demo 的 `seismic` 白至红色半区，白色表示低归因、深红表示高归因；每个图按自身最大值归一化，只比较空间形态而不比较绝对幅值。
- Blend：Area of Contribution 遵循官方 Demo，采用 60% KDE 图与 40% Bicubic LR 输入混合。
- Shape meaning：红框只表示 SR 高频目标 ROI，不表示检测框。
- Typography：Times New Roman 优先，最终尺寸不小于 8 pt。
- Terminology：使用 attribution density / 归因密度，不称为 attention map。

## Reproducibility

- Figure generator：`scripts/sr_lam.py plot`。
- Manifest：`options/analysis/sr_lam_models.yml`。
- Raw data：每个模型与图像对应的 NPZ/JSON。
- Seed：10。
- Formal path：50 点渐进高斯模糊，`sigma=1.2`，核大小 5。
- Export：三图合集为 `lam_comparison.{pdf,svg,png}`；单图正式版为 `lam_<case>.{pdf,svg,png}`。

## Caption draft

不同超分辨率模型在 AID x4 图像上的局部归因图比较。对于每张 HR 图像中的相同红框区域，我们使用相同的 Bicubic LR 输入以及 50 点渐进高斯模糊路径，计算该区域高频重建目标关于 LR 输入的局部归因。上行将 KDE 平滑贡献图叠加于 LR 输入，下行显示未平滑的 LAM Attribution。DI 表示原始归因分布的扩散程度。较大的 DI 代表更多输入像素参与该局部重建，但不单独等价于更高的重建质量。当前 Ours 为 SFB-only checkpoint。

## QA

- [x] 十二份记录均为 formal fold=50，并通过 strict checkpoint audit。
- [x] 同一图像的 HR/LR 哈希与 ROI 在四模型间一致。
- [x] DI 从 NPZ 原始绝对归因独立复算一致。
- [x] PDF/SVG/PNG 和 CSV/JSON 由同一命令生成。
- [x] 白至红色含义、模型顺序、红框坐标与文字在最终宽度下可读。
- [x] 图注不将 LAM/DI 写成性能或机制的因果证明。
