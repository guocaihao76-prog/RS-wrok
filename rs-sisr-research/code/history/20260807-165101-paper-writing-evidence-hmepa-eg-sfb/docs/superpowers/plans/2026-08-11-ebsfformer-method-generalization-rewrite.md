# EBSFFormer 方法章节抽象化重写实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将当前方法章节从“固定配置的代码式说明”改写为“任务定义—总体框架—核心机制—训练目标”的通用遥感超分辨率方法描述，并把具体宽度、深度和组数迁移到实验实现细节。

**Architecture:** 先冻结代码事实和符号抽象，再形成可审阅的 Markdown 方法稿；正文确认后同步改写图1—图3的矢量源，最后生成新的 v0.3 Word。v0.1 与 v0.2 保持不变，所有修改以新文件交付。

**Tech Stack:** Markdown、Python、python-docx、OMML、SVG/PDF、Microsoft Word/独立文档渲染器。

## Global Constraints

- 论文语言为中文，当前阶段只生成中文 Word 初稿。
- SwinIR是宏观骨干与对比基线；EFMSR只作为有限的工程演化来源，不作为本文方法基线。
- 本文新增范围限定为职责分化RDEM，以及由专家行为驱动的GEBD—EBGC—EB-SFCB接口。
- 三种专家职责DDE、LRCE、MSSE属于方法定义，不能抽象成未经实现或验证的任意专家集合。
- 宽度、深度、组数、内部秩和通道分组数采用符号描述；具体实例配置只放在4.2节。
- 方法允许以放大倍率 `s` 表示任务，但当前实验证据仅覆盖 `s=4`，不得宣称已经验证任意倍率。
- 不把专家名称写成已有语义证据支持的“边缘专家”“纹理专家”；专家名称只表示算子设计职责。
- 不使用Top-k、稀疏dispatch、负载均衡损失、专家监督或额外频率损失。
- 图中实线表示特征流，橙色虚线表示专家行为指导流。
- 只编号正文会再次引用的核心关系，目标为15组编号公式；不逐行公式化投影、激活和通道恢复。
- 不覆盖 `EBSFFormer-Chinese-Draft-v0.1.docx` 与 `EBSFFormer-Chinese-Draft-v0.2-Method-Rewritten.docx`。

---

## 文件结构

- Create: `docs/paper-preparation/EBSFFormer-Method-v0.3-Revision-Spec.md`：符号表、配置迁移表、15组公式清单和段落任务。
- Create: `docs/paper-preparation/EBSFFormer-Method-Revised-v2.md`：供作者先行审阅的完整中文方法稿。
- Create: `docs/paper-preparation/EBSFFormer-Figure-1-Spec-v2.md`：通用总体架构图规范。
- Create: `docs/paper-preparation/EBSFFormer-Figure-2-Spec-v2.md`：符号化RDEM图规范。
- Create: `docs/paper-preparation/EBSFFormer-Figure-3-Spec-v2.md`：符号化行为指导链图规范。
- Create: `docs/paper-preparation/figures/figure1-ebsfformer-overview-generic.svg` and `.pdf/.png`。
- Create: `docs/paper-preparation/figures/figure2-rdem-generic.svg` and `.pdf/.png`。
- Create: `docs/paper-preparation/figures/figure3-behavior-guided-sfc-generic.svg` and `.pdf/.png`。
- Create: `scripts/build_ebsfformer_method_docx_v03.py`：从v0.2生成v0.3 Word，替换方法正文、图和4.2实现配置。
- Create: `docs/paper-preparation/EBSFFormer-Chinese-Draft-v0.3-Method-Generalized.docx`：最终交付文档。

---

### Task 1: 冻结方法事实并建立抽象符号表

**Files:**
- Create: `docs/paper-preparation/EBSFFormer-Method-v0.3-Revision-Spec.md`
- Read: `docs/paper-preparation/model-facts.md`
- Read: `docs/paper-preparation/version-and-ablation-index.md`
- Read: `scripts/build_ebsfformer_method_docx_v02.py`

**Interfaces:**
- Consumes: 当前最终代码事实、v0.2方法文本和三张图的v1规范。
- Produces: 后续正文和图示共用的符号表及配置迁移表。

- [ ] **Step 1: 建立通用符号表**

  固定使用：输入 `I_LR`、目标 `I_HR`、输出 `I_SR`、放大倍率 `s`、主干宽度 `C`、深层组数 `G`、第 `g` 组深度 `D_g`、专家内部宽度 `C_e`、路由隐藏宽度 `C_r`、LRCE秩 `r`、频率分支宽度 `C_f`、通道组数 `K`、重建宽度 `C_u`。

- [ ] **Step 2: 区分方法常量与实验超参数**

  方法常量保留三类专家、DDE的 `1×7/7×1`、MSSE膨胀率 `{1,2,3}`、稠密Softmax、行为量 `[π,ρ]`、均值/总体标准差聚合、空间/FFT双分支、`1+tanh` 增益和端到端指导链。

  迁移到4.2节的实例配置为：`C=180`、`G=6`、`D=[4,4,4,6,6,6]`、`C_e=22`、`C_r=22`、`r=8`、`K=6`、`C_f=C/2=90`、`C_u=64`、`α`初值0.001、EBGC输出层零初始化，以及×4时两级PixelShuffle×2。

- [ ] **Step 3: 固定维度推导而非硬编码数值**

  令专家数 `E=3`。单层行为向量写为 `t∈R^(B×2E)`，组级GEBD写为 `b_g∈R^(B×4E)`；分支控制量写为两组 `K` 维增益，并扩展到每组 `C/K` 个通道。

- [ ] **Step 4: 完成事实边界检查**

  检查规格中不存在“任意倍率已验证”“专家具有已证明语义”“双向交互”“稀疏MoE”或“本文提出SwinIR骨干/基础FFT分支”等表述。

**Review checkpoint A:** 向作者提交符号表、配置迁移表和章节结构，确认后再写完整正文。

---

### Task 2: 重写3.1任务定义与总体框架

**Files:**
- Create: `docs/paper-preparation/EBSFFormer-Method-Revised-v2.md`
- Reference: `docs/paper-preparation/EBSFFormer-Method-v0.3-Revision-Spec.md`

**Interfaces:**
- Consumes: Task 1确认后的符号系统。
- Produces: 3.1节完整中文稿和公式(1)—(6)。

- [ ] **Step 1: 写任务定义段**

  第一段定义 `I_LR∈R^(B×3×H×W)`、`I_HR∈R^(B×3×sH×sW)`、`I_SR=F_θ(I_LR)`，并明确当前实验在4.2节设置 `s=4`。

- [ ] **Step 2: 写三阶段总体框架**

  用连续叙述说明浅层特征提取、包含 `G` 个深层组的深层特征建模、长残差和PixelShuffle重建；不出现180、六组或固定深度数组。

- [ ] **Step 3: 写组内信息流**

  第 `g` 组包含 `D_g` 个“RDEM→PFA→ConvFFN”恢复单元；每个RDEM同时输出特征和行为量，组尾由GEBD—EBGC控制EB-SFCB，随后加入组级残差。

- [ ] **Step 4: 压缩继承结构说明**

  PFA、LePE、ConvFFN、窗口/移位窗口注意力和PixelShuffle只用一段说明其继承关系，不为这些沿用操作逐层列公式。

- [ ] **Step 5: 固定3.1公式清单**

  公式(1)任务映射；(2)浅层特征；(3)深层组级联；(4)单元特征与行为输出；(5)组尾行为指导与残差；(6)重建输出。

- [ ] **Step 6: 删除不适合方法正文的工程口吻**

  删除“当前实现还……”“把三个通道各重复60次”“全网共30个单元”“重建头180→64”“两级×2”等表达；把准确实例移入4.2节。

---

### Task 3: 重写3.2职责分化专家混合器

**Files:**
- Modify: `docs/paper-preparation/EBSFFormer-Method-Revised-v2.md`

**Interfaces:**
- Consumes: 输入特征 `M∈R^(B×C×H×W)` 和 Task 1符号表。
- Produces: 融合特征 `M'`、路由偏好 `π`、有效贡献 `ρ` 与行为向量 `t`。

- [ ] **Step 1: 以功能重叠问题开篇**

  用一段说明仅改变卷积核尺度容易产生相近局部滤波，随后引出方向采样、全局低秩调制和多尺度结构聚合三种算子职责。

- [ ] **Step 2: 合并三专家结构描述**

  用一个段落和公式(8a)—(8c)描述DDE、LRCE、MSSE；内部宽度统一写为 `C_e`，LRCE瓶颈写为 `r`。保留核心算子，不逐行说明每个GELU、输入投影和输出投影。

- [ ] **Step 3: 抽象GCR并说明稠密路由**

  公式(7)写为 `C→C_r→E` 的GAP内容路由，明确 `E=3`、所有专家均执行、不使用Top-k。

- [ ] **Step 4: 合并融合和行为输出**

  公式(9)给出稠密加权融合与可学习残差缩放；公式(10)联合定义响应幅值、有效贡献 `ρ` 和 `t=Concat(π,ρ)`。

- [ ] **Step 5: 保持论证边界**

  写明三种名称表示算子职责，不等同于已经通过可视化或标签验证的语义专门化。

---

### Task 4: 重写3.3行为引导空间—频率协同与3.4训练目标

**Files:**
- Modify: `docs/paper-preparation/EBSFFormer-Method-Revised-v2.md`

**Interfaces:**
- Consumes: 一组内的 `{t_(g,i)}_(i=1)^(D_g)`、组残差 `Δ_g` 和组尾特征。
- Produces: 组级描述 `b_g`、空间/频率增益和组尾输出。

- [ ] **Step 1: 写固定空间—频率恢复的不足**

  开篇只提出一个问题：静态双分支不知道前序专家选择和实际响应，因此无法按当前组的处理状态调节两条分支。

- [ ] **Step 2: 用一个公式定义GEBD**

  公式(11)包含组内堆叠、均值和总体标准差，输出维度写为 `4E`；不出现“深度为4还是6”“固定12维用于六组”等实例化解释。

- [ ] **Step 3: 抽象EBGC控制器**

  公式(12)将组残差描述与GEBD映射到 `2K` 个有界增益；隐藏宽度使用符号，不列出180→22、12→22和22→12。

- [ ] **Step 4: 压缩EB-SFCB分支公式**

  公式(13a)—(13b)分别概括空间残差分支和完整rFFT2频率变换分支；频率宽度写为 `C_f`，不写固定90通道。

- [ ] **Step 5: 写调制、融合与机制闭环**

  公式(14)给出通道组增益、拼接、1×1融合和组级残差。最后一段解释 `π→ρ→GEBD→EBGC→EB-SFCB` 是单向前馈条件指导，不称为双向交互。

- [ ] **Step 6: 将训练目标移到全文方法末尾**

  新建3.4“训练目标”，公式(15)给出L1重建损失。正文说明指导链端到端训练，不引入专家标签、额外路由损失或频率损失；精确初始化数值移至4.2节。

**Review checkpoint B:** 向作者提交完整Markdown方法稿、15组公式和删改对照，确认正文逻辑后再更新图与Word。

---

### Task 5: 将图1—图3改为与通用符号一致的矢量图

**Files:**
- Create: `docs/paper-preparation/EBSFFormer-Figure-1-Spec-v2.md`
- Create: `docs/paper-preparation/EBSFFormer-Figure-2-Spec-v2.md`
- Create: `docs/paper-preparation/EBSFFormer-Figure-3-Spec-v2.md`
- Create: `docs/paper-preparation/figures/figure1-ebsfformer-overview-generic.svg`
- Create: `docs/paper-preparation/figures/figure2-rdem-generic.svg`
- Create: `docs/paper-preparation/figures/figure3-behavior-guided-sfc-generic.svg`

**Interfaces:**
- Consumes: Task 1符号表和作者确认的v2方法稿。
- Produces: 三张可编辑SVG及PDF/PNG导出。

- [ ] **Step 1: 写三份v2 Figure Spec**

  每份规格记录读者应获得的一句话、正文对应关系、所有模块/箭头来源、未展示内容、颜色和线型语义、图题及导出路径。

- [ ] **Step 2: 泛化图1**

  将固定 `G1…G6`、深度数组和180通道改为“Deep Group × `G`”“Restoration Unit × `D_g`”和通道 `C`；保留LR全局跳连、浅层长残差、组级残差和重建流。

- [ ] **Step 3: 泛化图2**

  使用 `C`、`C_e`、`C_r`、`r` 表示宽度；保留三个确定专家、稠密Softmax、全部专家执行、可学习残差缩放、`π`与`ρ`行为输出。

- [ ] **Step 4: 泛化图3**

  将“6个增益”和“每组30通道”改为 `K` 个空间/频率增益和每组 `C/K` 通道；GEBD维度写为 `4E`，同时保留组残差输入和单向虚线指导流。

- [ ] **Step 5: 导出并执行图形QA**

  保存SVG源，导出PDF与Word用PNG；检查最终栏宽下文字可读、颜色含义稳定、每条实线/虚线与代码事实对应，图中不出现未经验证的专家语义或反馈路径。

---

### Task 6: 把实例配置集中迁移到4.2实现细节

**Files:**
- Modify through builder: `docs/paper-preparation/EBSFFormer-Chinese-Draft-v0.3-Method-Generalized.docx`
- Source text: `docs/paper-preparation/EBSFFormer-Method-Revised-v2.md`

**Interfaces:**
- Consumes: Task 1配置迁移表。
- Produces: 只在4.2节出现一次的完整实例配置。

- [ ] **Step 1: 重写4.2首段配置说明**

  集中写明 `s=4`、`C=180`、`G=6`、`D=[4,4,4,6,6,6]`、`C_e=C_r=22`、`r=8`、`K=6`、`C_f=90`、`C_u=64`、两级PixelShuffle×2、`α=0.001`和EBGC零初始化。

- [ ] **Step 2: 保留训练协议事实**

  保留AID训练、420k iterations、batch size、随机种子、EMA、优化器与学习率等已经由配置或日志支持的内容；未归档字段继续使用作者核验标记，不自行补写。

- [ ] **Step 3: 运行重复数字扫描**

  在3节中搜索 `180`、`22`、`[4,4,4,6,6,6]`、`30次`、`64通道`和“六个深层组”。除算子核尺寸、三专家及公式推导维度外，固定实例配置不得残留。

---

### Task 7: 生成v0.3 Word并执行结构校验

**Files:**
- Create: `scripts/build_ebsfformer_method_docx_v03.py`
- Create: `docs/paper-preparation/EBSFFormer-Chinese-Draft-v0.3-Method-Generalized.docx`

**Interfaces:**
- Consumes: v0.2 Word、v2方法Markdown和三张generic PNG。
- Produces: 保留其他章节的v0.3 Word。

- [ ] **Step 1: 从v0.2复制生成器并改为新输出文件**

  v03生成器只替换第3节和4.2实现细节，使用新的15组OMML公式和generic图片；不修改v0.1/v0.2。

- [ ] **Step 2: 生成Word**

  输出 `EBSFFormer-Chinese-Draft-v0.3-Method-Generalized.docx`，保持现有标题、正文、图题和页边距样式。

- [ ] **Step 3: 自动结构校验**

  断言3.1—3.4各出现一次、原生公式组数为15、内嵌图片数为3、第4节及之后除4.2目标段外与v0.2保持一致。

- [ ] **Step 4: 内容边界扫描**

  搜索“当前实现”“最终配置”“双向交互”“语义专家”“显著优于”“任意倍率”等不应出现的表述，并核对RDEM、GEBD、EBGC和EB-SFCB符号首次出现时均有定义。

---

### Task 8: 渲染、逐页检查与交付

**Files:**
- Verify: `docs/paper-preparation/EBSFFormer-Chinese-Draft-v0.3-Method-Generalized.docx`
- Temporary QA: `tmp/docx-method-v03-render/`

**Interfaces:**
- Consumes: Task 7的v0.3 Word。
- Produces: 通过内容与排版核验的最终文档及问题清单。

- [ ] **Step 1: 渲染全部页面**

  生成PDF和逐页PNG，定位第3节和4.2节页码；临时渲染文件不作为论文交付物。

- [ ] **Step 2: 检查方法页**

  检查三张图不跨页或留下异常空白；公式不越界，编号连续；标题、图题和正文不分离；符号上下标正确。

- [ ] **Step 3: 检查全文完整性**

  检查第1、2、4、5节及表格未被意外删除或截断，4.2配置与第3节符号逐项对应。

- [ ] **Step 4: 执行五遍学术写作检查**

  删除空泛开场、代码口吻、自我评价、过度被动和AI高频词；检查每段只回答一个明确问题，方法主线始终是“职责分化专家→行为描述→空间—频率条件调节”。

- [ ] **Step 5: 交付并列出作者复核项**

  交付v0.3 Word、v2方法Markdown和三张SVG/PDF；单独列出仍需作者核验的训练配置或文献归属，不把核验项混入正式正文。

---

## Self-Review

- Spec coverage: 已覆盖章节顺序、通用符号、配置迁移、公式压缩、图1—图3同步、Word生成和视觉QA。
- Placeholder scan: 计划中无TBD/TODO；尚未确认的事实必须以作者核验项存在，不进入方法正文。
- Symbol consistency: `C、G、D_g、C_e、C_r、r、C_f、K、C_u、E=3、s` 在正文、图和4.2之间使用同一含义。
- Evidence boundary: 只声称结构可配置；实验有效性仍限定于当前×4实例及AID/DIOR/DOTA协议。

