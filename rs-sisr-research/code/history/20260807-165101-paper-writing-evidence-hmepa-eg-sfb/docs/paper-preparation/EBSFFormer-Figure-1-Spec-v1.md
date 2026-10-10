# Figure 1：EBSFFormer 总体架构规划

> 状态：Figure Spec v1，仅用于确定信息层级、布局和绘图语法，不是投稿终稿。当前核验基于分支 `codex/20260807-165101-paper-writing-evidence-hmepa-eg-sfb`、commit `490147d31bf6cfc3906247bc73d3816da6d22fb6`。

## Purpose

- **读者应在一眼内理解的内容：** EBSFFormer 不只是串接专家模块和空间—频率模块；每个深层特征组先通过职责分化专家处理内容，再把组内专家行为聚合后用于调节组尾空间—频率恢复。
- **支撑的论文主张：** RDEM 形成结构来源不同的专家响应，GEBD 将路由偏好和响应感知贡献汇总为组级行为，EBGC 据此调节 EB-SFCB。
- **图形类型：** 方法总览，包含总体网络与单个深层特征组两个面板。
- **建议位置：** 方法章节开头，在总体架构文字说明之后或同页顶部。
- **建议终稿格式：** IEEE 双栏通栏图，优先保存可编辑 SVG，并导出矢量 PDF；PNG 只用于 Word 预览。

## Evidence and scope

### 已核验事实

| 图中事实 | 代码或文档依据 |
| --- | --- |
| LR 经 3×3 浅层卷积映射到深层特征 | `basicsr/archs/efmsr_arch.py:1475`、`:1701–1705` |
| 主干包含六个深层特征组，深度为 `[4,4,4,6,6,6]` | `docs/paper-preparation/model-facts.md` 第 2 节；最终配置 `options/train/train_HMEPAEGSFBSR_LegacyRouter_AID_x4.yml` |
| 每个组依次执行 `D_g` 个异构专家前注意力块 | `basicsr/archs/efmsr_arch.py:1278–1300`、`:1328–1366` |
| 单块执行顺序可抽象为 `RDEM → PFA → ConvFFN` | `basicsr/archs/efmsr_arch.py:812–880`；`tests/test_h_mepa.py:355–365` |
| 每个 RDEM 输出三路路由概率和三路响应感知贡献 | `basicsr/archs/h_mepa.py:163–189` |
| GEBD 对组内 `[B,D_g,6]` 行为进行均值和标准差聚合 | `basicsr/archs/sfb.py:7–16`；`basicsr/archs/efmsr_arch.py:1368–1373` |
| EB-SFCB 同时接收组特征、组残差和专家行为描述符 | `basicsr/archs/efmsr_arch.py:1367–1377`；`basicsr/archs/sfb.py:186–197` |
| EBGC 输出空间与频率两组通道增益 | `basicsr/archs/sfb.py:105–163` |
| 每组输出与组输入进行残差相加 | `basicsr/archs/efmsr_arch.py:1376–1378` |
| 六组之后有 3×3 body convolution，并与浅层特征相加 | `basicsr/archs/efmsr_arch.py:1554–1557`、`:1703–1705` |
| 重建前还存在 LR 输入的全局跳接 | `basicsr/archs/efmsr_arch.py:1701`、`:1707–1708` |
| ×4 重建头为卷积、PixelShuffle 上采样和末端卷积 | `basicsr/archs/efmsr_arch.py:1565–1575` |

### Figure 1 有意省略的内容

- 不展开 RDEM 内部的 GCR、三个专家算子及稠密融合；这些内容应放在后续 RDEM 模块图中。
- 不展开 PFA 的 Q/K/V、LePE、W-MSA/SW-MSA 和 Top-k 细节。
- 不展开 EB-SFCB 中的 FFT、实虚部变换和通道分组计算；Figure 1 只显示空间分支、频率分支及行为调制关系。
- 不标注训练数据、指标、参数量或性能增益。Figure 1 是结构图，不承担实验结论。
- 不把三个专家画成已经得到实验证明的“语义专家”。总图只使用 RDEM 名称，避免把结构设计动机误写成已验证的专家专门化。
- 不画输入镜像填充、均值归一化、PatchEmbed/PatchUnembed 等工程步骤。

### 已确认的作者决策

- Figure 1 采用 IEEE 双栏通栏布局。
- 图内标签直接使用英文，中文 Word 初稿使用中文图注。
- 最终模型采用 `legacy_gap`，即论文叙述中的 GCR 配置；Figure 1 不展开 Router 内部结构。

## Panels and content

| 面板 | 主要信息 | 必须出现的视觉元素 | 推荐标签 |
| --- | --- | --- | --- |
| **(a) Overall architecture** | LR 经浅层特征、六个深层组和 ×4 重建得到 SR | LR、Shallow Conv、G1–G6、Body Conv、两个加法节点、Reconstruction Head、SR；浅层 body residual；LR 全局跳接 | `LR Image`、`Shallow Conv`、`Deep Group G1…G6`、`Body Conv`、`Reconstruction Head`、`PixelShuffle ×4`、`SR Image` |
| **(b) Deep group Gg** | 每组将 `D_g` 个块的专家行为汇总后指导组尾 EB-SFCB | `D_g × [RDEM → PFA → ConvFFN]`；每个 RDEM 到 GEBD 的虚线；GEBD 到 EBGC/EB-SFCB 的虚线；组特征与组残差的实线；组尾残差加法 | `D_g ∈ {4,4,4,6,6,6}`、`RDEM`、`PFA (W/SW)`、`ConvFFN`、`GEBD Aggregation`、`EB-SFCB`、`Spatial Branch`、`Frequency Branch`、`Expert Behavior` |

## Panel map

### (a) 总体网络

推荐采用从左到右的通栏主链。六个深层组画成六个相邻的紧凑盒子，并在盒子下方标注深度：`4, 4, 4, 6, 6, 6`。不要把六组压缩成单个“×6”盒子，否则读者看不到不同组深度。

```text
LR ──▶ Shallow Conv ──▶ G1 ─▶ G2 ─▶ G3 ─▶ G4 ─▶ G5 ─▶ G6 ─▶ Body Conv ─▶ ⊕ ─▶ ⊕ ─▶ Reconstruction Head ─▶ SR
│                         4     4     4     6     6     6                  ▲     ▲
│                                                                         │     │
│                         shallow-feature body residual ──────────────────┘     │
└────────────────────────────── LR global skip ─────────────────────────────────┘
```

第一个 `⊕` 表示 `Body Conv(Deep Features) + Shallow Features`。第二个 `⊕` 表示重建前的 LR 全局跳接。若版面拥挤，可把重建头内部写成两行：

```text
Conv + LeakyReLU
PixelShuffle ×4 + Conv
```

### (b) 单个深层特征组

组内主特征流位于中间水平轴，行为流位于其上方。这样可以让虚线从各 RDEM 向上汇入 GEBD，再从 GEBD 向右下方进入 EBGC，不与主特征箭头交叉。

```text
                                  ┌──────────── GEBD Aggregation ────────────┐
                                  ╎        mean/std over D_g blocks          ╎
                                  ╎                                          ▼
F_(g-1) ─▶ [RDEM ─▶ PFA ─▶ ConvFFN] × D_g ─▶ F_g^pre ─▶ EB-SFCB ─▶ ⊕ ─▶ F_g
   │          ╎      expert behavior [π,ρ]         │          ▲        ▲
   │          └ ┄ ┄ ┄ ┄ ┄ ┄ ┄ ┄ ┄ ┄ ┄ ┄ ┄ ┄ ┄ ┄ ┄ ┄ ┄ ┄ ┄ ┘        │
   │                                                └─▶ Δ_g ─▶ EBGC   │
   │                                                    ▲             │
   └───────────────────────────────▶ (−) ───────────────┘             │
   └──────────────────────────── group skip ──────────────────────────┘
```

EB-SFCB 盒内只保留一层结构：

```text
                         ┌─ Spatial Branch ─× γ_s ─┐
Group Features ──────────┤                         ├─ Concat/Fusion ─▶ output
                         └─ Frequency Branch × γ_f ┘
                                      ▲
                       GEBD ┄ ┄▶ EBGC ┄┘
                                  ▲
                              Δ_g ─┘
```

EBGC 作为 EB-SFCB 内部的小型控制盒绘制。`Δ_g = F_g^pre − F_(g−1)` 是代码送入 EBGC 的组残差描述，使用细实线表示；它与直接连接到组尾加法节点的 group skip 分开绘制。`γ_s` 和 `γ_f` 是 EBGC 产生的空间/频率通道组增益。橙色虚线只表示专家行为及其调制关系，不表示另一路重建特征。

## Visual grammar

- **阅读顺序：** 面板 (a) 从左到右；面板 (b) 先读中间的特征主链，再读上方的行为指导链。
- **实线箭头：** 张量特征流，包括组主特征、由特征相减得到的 `Δ_g`、group skip、body residual 和 LR 全局跳接。
- **橙色虚线箭头：** 专家行为或由其产生的调制信号，包括 `[π,ρ] → GEBD → EBGC → {γ_s,γ_f}`。
- **圆角矩形：** 可学习模块；圆形 `⊕`：逐元素残差相加；浅色大框：一个 Deep Group 的作用域。
- **颜色建议：**
  - 骨干与特征提取：蓝色 `#4C78A8`；
  - RDEM：紫色 `#8064A2`；
  - GEBD/行为指导：橙色 `#E6862A`；
  - EB-SFCB：青绿色 `#2A9D8F`；
  - 重建头：深灰蓝 `#526777`。
- **颜色不是唯一编码：** RDEM 使用双边框，GEBD 使用六边形或切角矩形，EB-SFCB 使用内部双分支图标；黑白打印时仍能区分。
- **线宽：** 主特征流 1.2–1.4 pt；残差旁路 1.0 pt；行为虚线 1.2 pt，虚线节距保持一致。
- **排版：** 图内推荐 Arial/Helvetica；最终双栏通栏尺寸下正文标签不小于 7.5 pt，面板标题 8.5–9 pt。模块缩写保持与方法章节完全一致。
- **背景：** 白色，无渐变、阴影、立体透视或装饰性纹理。

## Recommended composition

- 整图宽度建议约 178–182 mm，高度控制在 78–92 mm。
- 面板 (a) 占上方约 42%，面板 (b) 占下方约 58%。
- 两面板左边缘对齐；`(a)`、`(b)` 放在各面板左上角。
- 面板 (a) 只解释整网层级；面板 (b) 承担本文核心机制。视觉重心应落在 `RDEM → GEBD → EB-SFCB`，而不是 PixelShuffle。
- 图例放在面板 (b) 右下角，仅包含 `Solid: feature flow` 与 `Dashed: expert-behavior guidance`，不再重复颜色说明。

## Caption draft

**图 1. EBSFFormer 的总体架构及单个深层特征组。** 模型首先提取浅层特征，随后依次经过六个深层特征组和 ×4 PixelShuffle 重建头。第 `g` 个组包含 `D_g` 个 RDEM–PFA–ConvFFN 单元；各 RDEM 产生的路由偏好与响应感知贡献经 GEBD 聚合，并由 EBGC 调节组尾 EB-SFCB 的空间和频率分支。实线表示特征流，虚线表示专家行为指导流。

## Reproducibility

- **结构依据：** 当前代码 commit `490147d31bf6cfc3906247bc73d3816da6d22fb6`。
- **数据源与随机种子：** 不适用；Figure 1 不包含实验数据或统计图。
- **可编辑源文件：** `docs/paper-preparation/figures/figure1-ebsfformer-overview.svg`。
- **导出包装文件：** `docs/paper-preparation/figures/figure1-ebsfformer-overview-print.html`。
- **PDF 导出：** `docs/paper-preparation/figures/figure1-ebsfformer-overview.pdf`，已核验为单页 510 × 255.12 pt，约等于 180 × 90 mm。
- **Word 预览：** `docs/paper-preparation/figures/figure1-ebsfformer-overview-preview.png`，1800 × 900 px。
- **导出方式：** 使用 Microsoft Edge headless 打开 `figure1-ebsfformer-overview-print.html`；PNG 使用 `--screenshot`，PDF 使用 `--print-to-pdf`。包装文件始终引用同一 SVG，不分别手工维护三份图形。
- **随机种子：** 不适用；该图不包含实验数据、随机布局或统计结果。

## Pre-render QA

- [x] 总体主链、六组深度、body residual 和重建头已映射到当前代码。
- [x] 组内 `RDEM → PFA → ConvFFN → EB-SFCB` 顺序已映射到当前代码。
- [x] GEBD 的输入来自每个 RDEM 的 `[π,ρ]`，不是复制的特征流。
- [x] 实线与虚线具有唯一且一致的语义。
- [x] Figure 1 未把专家结构角色写成已经通过实验验证的语义专门化。
- [x] 作者确认终稿采用双栏通栏和英文图内标签。
- [x] 作者确认最终模型采用 `legacy_gap`/GCR 配置。
- [x] SVG 已通过 XML 解析；PDF 已核验页面尺寸。
- [x] 已检查 1800 × 900 px 原始预览和 900 × 450 px 半尺寸预览，模块名称与两类箭头仍可辨认。
- [x] 每个盒子、箭头、加法节点和标签已与 commit `490147d31bf6cfc3906247bc73d3816da6d22fb6` 的当前代码逐项核对。
- [ ] 确定具体投稿期刊后，再按该期刊图宽、字体和色彩规范执行一次终稿 QA。
