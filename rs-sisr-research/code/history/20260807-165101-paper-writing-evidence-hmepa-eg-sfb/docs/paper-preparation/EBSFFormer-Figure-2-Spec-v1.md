# Figure 2：RDEM 结构及三类专家职责规划

> 状态：Figure Spec v1，仅用于确认科学内容、信息层级和布局，不是投稿终稿。核验基于 commit `490147d31bf6cfc3906247bc73d3816da6d22fb6`，最终模型采用 `legacy_gap`，即论文中的 GCR。

## Purpose

- **读者应理解的内容：** RDEM 使用一个轻量 GCR 为三条算子结构不同的专家路径生成稠密权重，所有专家均参与计算；其加权响应通过小尺度残差注入主特征，同时输出路由偏好 `π` 和响应感知贡献 `ρ`。
- **支撑的论文主张：** 专家差异来自方向卷积、低秩全局调制和多膨胀率卷积三种算子机制，而不只是卷积核尺寸变化。
- **图形类型：** 局部方法模块图。
- **建议位置与格式：** RDEM 方法小节，IEEE 双栏通栏，英文图内标签；可编辑 SVG 和矢量 PDF。

## Evidence and scope

### 已核验事实

| 图中事实 | 代码依据 |
| --- | --- |
| RDEM 输入是归一化后重排为 `[B,180,H,W]` 的特征 `M` | `basicsr/archs/efmsr_arch.py:826–840` |
| GCR 为 `GAP → 1×1 Conv 180→22 → ReLU → 1×1 Conv 22→3 → Softmax` | `basicsr/archs/h_mepa.py:88–103`；最终 `legacy_gap` 配置 |
| GCR 只依据当前内容特征 `M`；最终版本不使用恢复进度输入 | `basicsr/archs/h_mepa.py:100–103`；`model-facts.md` 第 1、3 节 |
| DDE 使用 1×1 降维、`1×7`/`7×1` depthwise 卷积、拼接混合和 1×1 恢复 | `basicsr/archs/h_mepa.py:27–45` |
| LRCE 对 22 通道特征做 GAP，经 `22→8→22` 生成 sigmoid 门控，再以 `z×(1+gate)` 调制特征 | `basicsr/archs/h_mepa.py:48–63` |
| MSSE 使用 dilation 1/2/3 的三路 3×3 depthwise 卷积、拼接混合和 1×1 恢复 | `basicsr/archs/h_mepa.py:66–85` |
| 三条专家路径均执行，并以三路 Softmax 权重做 dense weighted sum | `basicsr/archs/h_mepa.py:156–174` |
| 输出为 `M′ = M + αU`，其中可训练标量 `α` 初始化为 0.001 | `basicsr/archs/h_mepa.py:161`、`:174` |
| 专家响应能量为 `e_k = mean(|E_k|)`，`ρ` 由 `π_k e_k` 归一化得到 | `basicsr/archs/h_mepa.py:177–189` |
| 行为输出为 `[π,ρ] ∈ R^6` | `basicsr/archs/h_mepa.py:189` |

### Figure 2 有意省略的内容

- 不展开 PFA、ConvFFN、组内堆叠或 EB-SFCB；它们分别在 Figure 1 和 Figure 3 中说明。
- 不画 `ContentProgressRouter`。它属于被否定的历史候选，不是最终模型。
- 不画 Top-k、稀疏 dispatch、负载均衡损失或共享专家，因为最终 RDEM 没有这些机制。
- 不把 DDE、LRCE、MSSE 表述为已经从数据中观察到语义专门化。图中的“职责”是由算子结构赋予的设计角色。
- 不使用道路、建筑或小目标示例图来证明专家职责。此类语义解释需要独立的响应可视化证据。

## Panels and content

建议使用两个相连面板，而不是把所有公式压进同一张流程图。

| 面板 | 主要信息 | 必须出现的元素 |
| --- | --- | --- |
| **(a) Role-differentiated dense mixture** | GCR 如何为三类并行专家分配稠密权重并形成残差输出 | 输入 `M`、GCR、`π_d/π_c/π_s`、DDE/LRCE/MSSE、三个乘法节点、dense sum、`α=out_scale`、残差加法、输出 `M′` |
| **(b) Expert-behavior output** | 路由偏好与专家实际响应如何共同构成行为 | 三个专家输出、响应能量 `e_d/e_c/e_s`、`π⊙e`、归一化、`ρ_d/ρ_c/ρ_s`、拼接 `[π,ρ]` |

## Panel map

### (a) Role-differentiated dense mixture

采用左输入、中部三行专家、右侧融合的水平布局。GCR 位于三路专家上方，向三个乘法节点发送橙色虚线权重。输入 `M` 通过实线同时送入 GCR 和全部专家。

```text
                               ┌─ GCR: GAP → 180→22→3 → Softmax ─┐
                               │          πd, πc, πs              │
                               └ ┄ ┄ ┄ ┄ ┄ ┬ ┄ ┄ ┄ ┬ ┄ ┄ ┄ ┬ ┄ ┘
                                           ▼       ▼       ▼
M ─┬─▶ DDE  ─▶ Ed(M) ───────────────────── × ──────┐
   ├─▶ LRCE ─▶ Ec(M) ───────────────────── × ──────┼─▶ Σ ─▶ U ─▶ × α ─▶ ⊕ ─▶ M′
   └─▶ MSSE ─▶ Es(M) ───────────────────── × ──────┘                    ▲
   └──────────────────────────── residual feature skip ────────────────┘
```

三个专家盒内部各保留一层可核验结构：

```text
DDE : 1×1 (180→22) + GELU → {DW 1×7 || DW 7×1} → Concat/1×1 Mix + GELU + z → 1×1 (22→180)

LRCE: 1×1 (180→22) + GELU → z ─────────────────×(1+gate)→ 1×1 (22→180)
                                  └→ GAP → 22→8 + GELU → 8→22 + Sigmoid ┘

MSSE: 1×1 (180→22) + GELU → {DW 3×3 d=1 || d=2 || d=3} → Concat/1×1 Mix + GELU + z → 1×1 (22→180)
```

在 GCR 下方标注 `Dense Softmax — all experts executed`，避免读者把该结构误认为稀疏 Top-k MoE。`α` 标注为 `trainable, init=0.001`。

### (b) Expert-behavior output

面板 (b) 放在面板 (a) 下方或右下角，以三个专家输出为共同起点。路由偏好 `π` 直接作为行为的一部分；响应感知贡献 `ρ` 由专家输出能量修正获得。

```text
Ed(M), Ec(M), Es(M) ─▶ e_k = Mean(|E_k|) ─┐
                                           ├─▶ π ⊙ e ─▶ Normalize ─▶ ρ
GCR ───────────────────────────────▶ π ─────┘

Expert behavior t = Concat(π, ρ) ∈ R⁶
```

图内使用简式 `ρ = Normalize(π ⊙ e)`；精确的 `ε` 稳定项留在方法公式中，不在图内展开。

## Visual grammar

- **实线深灰箭头：** 特征张量及专家输出。
- **橙色虚线：** GCR 权重、`π`、`ρ` 和行为输出。
- **GCR：** 橙色切角矩形，与 Figure 1 中 GEBD 的行为颜色保持一致。
- **DDE：** 浅紫色双边框，并使用横向/纵向卷积图标。
- **LRCE：** 蓝紫色盒，使用收缩—扩张瓶颈图标。
- **MSSE：** 青紫色盒，使用三条不同间距的并行卷积分支图标。
- **专家盒不只靠颜色区分：** 同时使用 DDE/LRCE/MSSE 缩写及不同内部图标，保证黑白打印可辨认。
- **乘法与加法：** 圆形 `×` 和 `+`；dense sum 使用 `Σ` 圆形节点。
- **排版：** 与 Figure 1 保持 Arial/Helvetica，最终通栏宽度下正文标签不小于 7.5 pt。
- **背景：** 白色，无渐变、阴影、3D 效果或遥感场景装饰图。

## Recommended composition

- 建议终稿尺寸约 180 × 92–105 mm。
- 面板 (a) 占高度约 68%，面板 (b) 占约 32%。
- 视觉重心放在三类专家路径和 dense weighted sum；`π/ρ` 行为输出作为下方窄带，不与主输出 `M′` 竞争视觉层级。
- Figure 2 延续 Figure 1 的紫色 RDEM 和橙色行为流，确保三张方法图形成统一视觉系统。

## Caption draft

**图 2. 职责分化专家混合器 RDEM 的结构与专家行为生成过程。** GCR 根据输入特征产生三路稠密 Softmax 权重，DDE、LRCE 和 MSSE 分别采用方向卷积、低秩全局调制和多膨胀率卷积形成结构不同的处理路径。三条专家路径均参与加权融合，融合响应经初始化为 0.001 的可训练残差尺度注入主特征。路由偏好 `π` 与响应能量修正后的贡献 `ρ` 共同构成专家行为。专家名称表示结构设计角色，不代表已经通过语义分析验证的专家专门化。

## Reproducibility

- **结构来源：** `basicsr/archs/h_mepa.py` 和 `basicsr/archs/efmsr_arch.py`，commit `490147d31bf6cfc3906247bc73d3816da6d22fb6`。
- **随机种子：** 不适用；该图不包含实验数据或随机布局。
- **建议 SVG：** `docs/paper-preparation/figures/figure2-rdem.svg`。
- **建议 PDF：** `docs/paper-preparation/figures/figure2-rdem.pdf`。
- **建议 Word 预览：** `docs/paper-preparation/figures/figure2-rdem-preview.png`。

## Pre-render QA

- [x] GCR 已限定为最终 `legacy_gap`/GCR，不使用恢复进度输入。
- [x] 三类专家的降维、核心算子、混合和恢复投影均已映射到代码。
- [x] LRCE 已按“GAP 后生成低秩通道门控”绘制规划，而非把整幅特征直接压缩为 8 通道输出。
- [x] dense weighted sum、残差尺度和 `[π,ρ]` 输出已映射到代码。
- [x] 图注主动限定专家职责的证据边界。
- [ ] 作者确认采用双面板通栏布局和英文图内标签后再绘制。
- [ ] 绘制完成后检查三路权重是否只连接对应专家乘法节点。
