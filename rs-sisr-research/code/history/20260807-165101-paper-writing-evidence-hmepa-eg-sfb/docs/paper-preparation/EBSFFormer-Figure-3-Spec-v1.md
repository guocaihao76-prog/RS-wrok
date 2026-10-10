# Figure 3：GEBD—EBGC—EB-SFCB 行为指导链规划

> 状态：Figure Spec v1，仅用于确认跨模块接口、箭头语义和布局，不是投稿终稿。核验基于 commit `490147d31bf6cfc3906247bc73d3816da6d22fb6` 及最终 `full guidance / detach=false` 配置。

## Purpose

- **读者应理解的内容：** 每个 RDEM 产生的六维行为先在组内聚合为十二维 GEBD；EBGC 再联合 GEBD 与组残差幅值生成空间/频率通道组增益，使组尾 EB-SFCB 根据前序专家的实际行为调整两条恢复分支。
- **支撑的论文主张：** EBSFFormer 通过一个显式、可追踪的行为接口连接专家建模和空间—频率恢复，而不是把两类模块静态并置。
- **图形类型：** 跨模块接口与局部机制图。
- **建议位置与格式：** 专家行为引导空间—频率协同方法小节，IEEE 双栏通栏，英文图内标签；可编辑 SVG 和矢量 PDF。

## Evidence and scope

### 已核验事实

| 图中事实 | 代码依据 |
| --- | --- |
| 第 `i` 个 RDEM 输出 `t_{g,i}=[π,ρ]∈R⁶` | `basicsr/archs/h_mepa.py:177–189` |
| 一个深度为 `D_g` 的组将行为堆叠为 `[B,D_g,6]` | `basicsr/archs/efmsr_arch.py:1329–1350`、`:1368–1371` |
| GEBD 计算组内均值和总体标准差，输出 `[B,12]` | `basicsr/archs/sfb.py:7–16` |
| 组残差为组尾特征与组输入的差，经 PatchUnembed 得到空间特征 | `basicsr/archs/efmsr_arch.py:1328`、`:1367–1373` |
| EBGC 对组残差使用 `mean_{H,W}(|Δ_g|)`，不是普通带符号 GAP | `basicsr/archs/sfb.py:137–140` |
| 残差描述 `180→22`，GEBD `12→22`，两路相加后经 GELU 和 `22→12` 输出 | `basicsr/archs/sfb.py:124–132`、`:156–159` |
| 增益为 `1+tanh(·)`，输出层零初始化，因此初始空间/频率增益均为 1 | `basicsr/archs/sfb.py:133–135`、`:158–159` |
| 十二维输出拆为 6 个 spatial gains 和 6 个 frequency gains | `basicsr/archs/sfb.py:159` |
| 每个增益重复到 30 个连续通道，形成 180 通道调制张量 | `basicsr/archs/sfb.py:160–163`；最终 `C=180, groups=6` 配置 |
| spatial gain 调节两层 3×3 卷积残差分支 | `basicsr/archs/sfb.py:19–33`、`:195` |
| frequency gain 调节包含 rFFT2、实虚部 1×1 混合和 irFFT2 的频率分支 | `basicsr/archs/sfb.py:36–85`、`:196` |
| 两分支拼接后由 1×1 Conv 融合，随后与组输入做组尾残差相加 | `basicsr/archs/sfb.py:88–102`、`:197`；`basicsr/archs/efmsr_arch.py:1373–1377` |

### 对用户占位表述的必要修正

- `Group Residual GAP` 改为 `Residual-amplitude pooling: mean(|Δ_g|)`。绝对值是当前代码的一部分，不能在最终图中省略。
- `Mean/Std` 中的 Std 是总体标准差：`sqrt(mean((t−μ)²)+ε)`，不是默认带自由度校正的样本标准差。
- `6 spatial + 6 frequency gains` 是组级增益；每个标量随后广播到 30 个连续通道，并不是只调节 12 个通道。
- EBGC 同时使用 GEBD 和残差幅值描述。图中不能只画 GEBD 单输入控制器。

### Figure 3 有意省略的内容

- 不重复展开 RDEM、GCR 和三类专家，左端只引用 Figure 2 的行为输出 `[π,ρ]`。
- 不展示 `gate-only`、`contribution-only`、`detach` 等消融支路；Figure 3 只画最终 `full guidance / detach=false` 路径。
- 不把增益可视化成实验热图。当前图只描述计算关系，不宣称某些通道组对应具体语义或频段。
- 不绘制频谱幅度图或高低频分界，因为当前实现使用完整 rFFT2 表示，并没有显式的频带切分阈值。

## Layout and content

建议使用一个双栏通栏的连续链，而不是拆成彼此独立的两个面板。图中设置三条水平信息带：上方为专家行为聚合，中间为 EBGC 控制，下方为主特征与空间—频率恢复。

### 1. Expert behavior aggregation

```text
t_g,1=[π,ρ]   t_g,2=[π,ρ]          t_g,Dg=[π,ρ]
      └──────────┬──────── ... ──────────┘
                 ▼
       Stack: T_g ∈ R^(B×Dg×6)
                 ▼
       Mean over D_g || Population Std over D_g
                 ▼
        GEBD b_g=[μ_g,σ_g] ∈ R^12
```

行为向量、堆叠和 GEBD 使用橙色虚线连接，表示它们是指导信息而非重建特征。

### 2. Residual descriptor and EBGC

```text
Group input F_(g−1) ─┐
                      ├─▶ Δ_g = F_g^pre − F_(g−1) ─▶ mean_H,W(|Δ_g|) ∈ R^180 ─▶ Linear 180→22 ─┐
Pre-tail feature F_g^pre ┘                                                                      ├─▶ + → GELU → Linear 22→12 → 1+tanh
GEBD b_g ∈ R^12 ───────────────────────────────────────────────────────▶ Linear 12→22 ──────────┘
                                                                                                      ├─▶ γ_s ∈ R^6
                                                                                                      └─▶ γ_f ∈ R^6
```

EBGC 盒内标注 `zero-init output → initial gains = 1`。`γ_s` 和 `γ_f` 之后各执行 `repeat ×30 channels`，形成 `[B,180,1,1]` 的空间与频率增益。

### 3. EB-SFCB feature path

```text
                                  ┌─ Spatial residual branch: 3×3 → LReLU → 3×3 + skip ─▶ × γ_s ─┐
F_g^pre ──────────────────────────┤                                                                ├─▶ Concat → 1×1 Conv → PatchEmbed → ⊕ ─▶ F_g
                                  └─ Spectral transform: 1×1↓ + LReLU → rFFT2 → Re/Im 1×1 Mix + LReLU │                           ▲
                                                                  → irFFT2 → residual → 1×1↑ ─▶ × γ_f ─┘                           │
F_(g−1) ───────────────────────────────────────────────────────────────────────────── group skip ────────────────────────────────┘
```

空间与频率分支主链使用实线。GEBD 到 EBGC、EBGC 到 `γ_s/γ_f` 乘法节点使用橙色虚线。`Δ_g` 及其绝对值池化属于特征派生控制量，使用细实线灰色箭头。

## Visual grammar

- **深灰实线：** 参与重建的主特征流和 group skip。
- **细灰实线：** 从组特征派生的 `Δ_g` 与残差幅值描述。
- **橙色虚线：** `[π,ρ]`、GEBD 和行为生成的空间/频率增益。
- **橙色切角矩形：** Stack/Mean-Std、GEBD 与 EBGC；GEBD 和 EBGC 使用不同形状避免只靠颜色区分。
- **青绿色双分支大框：** EB-SFCB；浅青色为空间分支，深青色为频率分支。
- **频率分支图标：** 使用正弦波或 `FFT` 字样配合 `rFFT2/irFFT2`，不画未经实现的高低频滤波器。
- **六组增益：** 使用六格条带图标，旁边标注 `6 groups × 30 channels`，不画 180 个单独通道。
- **乘法与加法：** 圆形 `×` 和 `+`；Concat/1×1 Conv 使用矩形融合盒。
- **排版：** 与 Figure 1、Figure 2 保持 Arial/Helvetica，最终通栏宽度下正文标签不小于 7.5 pt。
- **无随机颜色映射：** 增益条带只作为结构图标，不编码实际数值大小。

## Recommended composition

- 建议终稿尺寸约 180 × 95–110 mm。
- 上方行为带约占 25%，中部 EBGC 约占 30%，下方 EB-SFCB 特征路径约占 45%。
- 使用从左到右的唯一主阅读方向。GEBD 位于 EBGC 上方，残差描述位于 EBGC 下方，两路在 EBGC 左侧汇合。
- EB-SFCB 放在图的右半部分，使读者能清楚看到 `γ_s` 和 `γ_f` 分别连接对应乘法节点。
- 与 Figure 1 一致：行为流始终为橙色虚线，主特征流始终为实线；不能因图3信息较多而改变图例语义。

## Caption draft

**图 3. GEBD—EBGC—EB-SFCB 专家行为指导链。** 一个深层特征组首先堆叠各 RDEM 输出的六维行为向量，并沿组深度计算均值和总体标准差，形成十二维 GEBD。EBGC 联合 GEBD 与组残差的空间绝对值均值生成六组空间增益和六组频率增益；每组增益广播到 30 个通道后，分别调节 EB-SFCB 的空间残差分支与 FFT 频率分支。两分支经拼接和 1×1 卷积融合，并通过组尾残差得到输出。实线表示特征流，虚线表示专家行为指导流。

## Reproducibility

- **结构来源：** `basicsr/archs/h_mepa.py`、`basicsr/archs/sfb.py` 和 `basicsr/archs/efmsr_arch.py`，commit `490147d31bf6cfc3906247bc73d3816da6d22fb6`。
- **最终配置：** `mepa_sfb_num_channel_groups=6`、`guidance_mode=full`、`detach_guidance=false`、`embed_dim=180`。
- **随机种子：** 不适用；该图不包含实验数据或随机布局。
- **建议 SVG：** `docs/paper-preparation/figures/figure3-behavior-guided-sfc.svg`。
- **建议 PDF：** `docs/paper-preparation/figures/figure3-behavior-guided-sfc.pdf`。
- **建议 Word 预览：** `docs/paper-preparation/figures/figure3-behavior-guided-sfc-preview.png`。

## Pre-render QA

- [x] 每块六维行为、组内堆叠和十二维 GEBD 已映射到代码。
- [x] Mean/Std 已限定为沿组深度计算，其中 Std 为总体标准差。
- [x] 组残差描述已写为 `mean(|Δ_g|)`，未简化成普通 GAP。
- [x] EBGC 的 `180→22` 与 `12→22` 双输入投影、零初始化和十二维增益输出已映射到代码。
- [x] 六组增益到 180 通道的广播关系已明确。
- [x] EB-SFCB 的空间残差分支、rFFT2/irFFT2 频率分支、拼接融合和组尾残差均已映射到代码。
- [ ] 作者确认连续三带通栏布局和英文图内标签后再绘制。
- [ ] 绘制后逐项检查 `γ_s`、`γ_f` 没有交叉连接到错误分支。
- [ ] 确定投稿期刊后执行最终字体、图宽和色彩 QA。
