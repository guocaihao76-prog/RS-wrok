from copy import deepcopy
from pathlib import Path
import sys

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml.ns import qn
from docx.shared import Pt
from lxml import etree


ROOT = Path(r"C:\Users\64867\Documents\GitHub\RS-wrok\research\EFMSR-paper-staging-20260808-worktrees\20260807-165101-paper-writing-evidence-hmepa-eg-sfb")
SOURCE = ROOT / "docs" / "paper-preparation" / "EBSFFormer-Chinese-Draft-v0.2-Method-Rewritten.docx"
OUTPUT = ROOT / "docs" / "paper-preparation" / "EBSFFormer-Chinese-Draft-v0.3-Generalized-Method.docx"
FIGURE_DIR = ROOT / "docs" / "paper-preparation" / "figures"
EQUATION_RUNTIME = ROOT / "tmp" / "equation-runtime"
MML2OMML = Path(r"C:\Program Files (x86)\Microsoft Office\root\Office16\MML2OMML.XSL")

sys.path.insert(0, str(EQUATION_RUNTIME))
from latex2mathml.converter import convert as latex_to_mathml


LATEX_EQUATIONS = {
    "1": r"I_{\mathrm{LR}}=\mathcal{D}_{s}(I_{\mathrm{HR}}),\qquad I_{\mathrm{SR}}=\mathcal{F}_{\theta}(I_{\mathrm{LR}})",
    "2": r"F_{0}=\mathcal{H}_{\mathrm{shallow}}(I_{\mathrm{LR}}),\qquad F_{0}\in\mathbb{R}^{B\times C\times H\times W}",
    "3a": r"X_{0}=\mathcal{P}(F_{0}),\qquad X_{g}=\mathcal{G}_{g}(X_{g-1}),\quad g=1,\ldots,G",
    "3b": r"F_{\mathrm{body}}=F_{0}+\mathcal{H}_{\mathrm{body}}\!\left(\mathcal{P}^{-1}(\operatorname{LN}(X_{G}))\right)",
    "4a": r"(\widetilde{M}_{g,\ell},\mathbf{t}_{g,\ell})=\operatorname{RDEM}\!\left(\mathcal{S}(\operatorname{LN}(X_{g,\ell-1}))\right)",
    "4b": r"X^{A}_{g,\ell}=X_{g,\ell-1}+\operatorname{PFA}_{g,\ell}\!\left(\mathcal{S}^{-1}(\widetilde{M}_{g,\ell})\right)",
    "4c": r"X_{g,\ell}=X^{A}_{g,\ell}+\operatorname{ConvFFN}\!\left(\operatorname{LN}(X^{A}_{g,\ell})\right)",
    "5a": r"F_{g}^{\mathrm{pre}}=\mathcal{P}^{-1}(X_{g,D_g}),\qquad \Delta_{g}=\mathcal{P}^{-1}(X_{g,D_g}-X_{g,0})",
    "5b": r"\mathbf{b}_{g}=\operatorname{GEBD}(\{\mathbf{t}_{g,\ell}\}_{\ell=1}^{D_g}),\quad X_g=X_{g,0}+\mathcal{P}\!\left(\operatorname{EB\!\text{-}\!SFCB}(F_g^{\mathrm{pre}},\Delta_g,\mathbf{b}_g)\right)",
    "6": r"F_{\mathrm{rec}}=F_{\mathrm{body}}+\mathcal{R}_{C}(I_{\mathrm{LR}}),\qquad I_{\mathrm{SR}}=\mathcal{H}_{\mathrm{rec}}(F_{\mathrm{rec}};s)",
    "7": r"\boldsymbol{\pi}=\operatorname{Softmax}\!\left(W_{2}^{r}\operatorname{ReLU}\!\left(W_{1}^{r}\operatorname{GAP}(M)\right)\right),\quad W_{1}^{r}:C\rightarrow C_r,\quad W_{2}^{r}:C_r\rightarrow3",
    "8a": r"\mathcal{E}_{d}(M)=P_{d}^{\mathrm{out}}\!\left[Z_d+\phi_d\!\left(\operatorname{DW}_{1\times7}(Z_d)\,\|\,\operatorname{DW}_{7\times1}(Z_d)\right)\right]",
    "8b": r"\mathcal{E}_{c}(M)=P_{c}^{\mathrm{out}}\!\left[Z_c\odot\left(1+\operatorname{Sigmoid}\!\left(W_{\uparrow}\operatorname{GELU}\!\left(W_{\downarrow}\operatorname{GAP}(Z_c)\right)\right)\right)\right]",
    "8c": r"\mathcal{E}_{s}(M)=P_{s}^{\mathrm{out}}\!\left[Z_s+\phi_s\!\left(\mathop{\|}_{d\in\{1,2,3\}}\operatorname{DW}_{3\times3}^{d}(Z_s)\right)\right]",
    "9": r"U=\pi_d\mathcal{E}_{d}(M)+\pi_c\mathcal{E}_{c}(M)+\pi_s\mathcal{E}_{s}(M),\qquad M'=M+\alpha U",
    "10a": r"e_k=\operatorname{Mean}_{C,H,W}(|\mathcal{E}_{k}(M)|),\qquad \rho_k=\frac{\pi_ke_k+\varepsilon\pi_k}{\sum_j\pi_je_j+\varepsilon}",
    "10b": r"\mathbf{t}=[\boldsymbol{\pi};\boldsymbol{\rho}]\in\mathbb{R}^{B\times2E},\qquad E=3",
    "11a": r"T_g=\operatorname{Stack}(\mathbf{t}_{g,1},\ldots,\mathbf{t}_{g,D_g}),\qquad \boldsymbol{\mu}_g=\frac{1}{D_g}\sum_{\ell=1}^{D_g}\mathbf{t}_{g,\ell}",
    "11b": r"\boldsymbol{\sigma}_g=\sqrt{\frac{1}{D_g}\sum_{\ell=1}^{D_g}(\mathbf{t}_{g,\ell}-\boldsymbol{\mu}_g)^2+\varepsilon},\qquad \mathbf{b}_g=[\boldsymbol{\mu}_g;\boldsymbol{\sigma}_g]\in\mathbb{R}^{B\times4E}",
    "12a": r"\mathbf{r}_g=\operatorname{Mean}_{H,W}(|\Delta_g|),\qquad \mathbf{h}_g=\operatorname{GELU}(W_r\mathbf{r}_g+W_b\mathbf{b}_g)",
    "12b": r"[\boldsymbol{\gamma}_g^s;\boldsymbol{\gamma}_g^f]=1+\tanh(W_o\mathbf{h}_g),\quad W_r:C\rightarrow C_h,\quad W_b:4E\rightarrow C_h,\quad W_o:C_h\rightarrow2K",
    "13a": r"S(X)=X+\mathcal{C}_{s,2}^{3\times3}\!\left(\delta\!\left(\mathcal{C}_{s,1}^{3\times3}(X)\right)\right)",
    "13b": r"Z=\delta(\mathcal{C}_{\downarrow}^{1\times1}(X)),\qquad Q=\operatorname{rFFT2}(Z)",
    "13c": r"F(X)=\mathcal{C}_{\uparrow}^{1\times1}\!\left[Z+\operatorname{irFFT2}\!\left(\Psi([\operatorname{Re}(Q),\operatorname{Im}(Q)])\right)\right],\quad Z\in\mathbb{R}^{B\times C/2\times H\times W}",
    "14a": r"\widetilde{S}_{g}=S(F_g^{\mathrm{pre}})\odot\operatorname{Expand}_{K}(\boldsymbol{\gamma}_g^s),\qquad \widetilde{F}_{g}=F(F_g^{\mathrm{pre}})\odot\operatorname{Expand}_{K}(\boldsymbol{\gamma}_g^f)",
    "14b": r"Y_g=\mathcal{C}_{\mathrm{fuse}}^{1\times1}(\widetilde{S}_{g}\,\|\,\widetilde{F}_{g}),\qquad X_g=X_{g,0}+\mathcal{P}(Y_g)",
    "15": r"\mathcal{L}_{\mathrm{rec}}(\theta)=\frac{1}{N}\sum_{n=1}^{N}\left\|\mathcal{F}_{\theta}(I_{\mathrm{LR}}^{(n)})-I_{\mathrm{HR}}^{(n)}\right\|_1",
}

_MATHML_TO_OMML = etree.XSLT(etree.parse(str(MML2OMML)))


def element_text(element):
    return "".join(node.text or "" for node in element.iter(qn("w:t"))).strip()


def set_run_font(run, east_asia="宋体", latin="Times New Roman", size=10.5, bold=None):
    run.font.name = latin
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    rpr = run._element.get_or_add_rPr()
    fonts = rpr.get_or_add_rFonts()
    fonts.set(qn("w:ascii"), latin)
    fonts.set(qn("w:hAnsi"), latin)
    fonts.set(qn("w:eastAsia"), east_asia)


def move_before(paragraph, anchor):
    element = paragraph._element
    element.getparent().remove(element)
    anchor.addprevious(element)


def format_body(paragraph, first_line=True):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    paragraph.paragraph_format.line_spacing = 1.5
    paragraph.paragraph_format.space_after = Pt(3)
    paragraph.paragraph_format.first_line_indent = Pt(21) if first_line else Pt(0)
    paragraph.paragraph_format.keep_together = False


def add_heading(document, anchor, text, level):
    paragraph = document.add_paragraph(style=f"Heading {level}")
    run = paragraph.add_run(text)
    set_run_font(
        run,
        east_asia="微软雅黑",
        size={1: 14, 2: 12, 3: 11}[level],
        bold=True,
    )
    paragraph.paragraph_format.keep_with_next = True
    paragraph.paragraph_format.space_before = Pt(8 if level == 1 else 5)
    paragraph.paragraph_format.space_after = Pt(3)
    move_before(paragraph, anchor)
    return paragraph


def add_body(document, anchor, text, lead=None):
    paragraph = document.add_paragraph(style="Normal")
    format_body(paragraph)
    if lead and text.startswith(lead):
        run = paragraph.add_run(lead)
        set_run_font(run, bold=True)
        run = paragraph.add_run(text[len(lead):])
        set_run_font(run)
    else:
        run = paragraph.add_run(text)
        set_run_font(run)
    move_before(paragraph, anchor)
    return paragraph


def add_equation(document, anchor, key, size=10.0):
    paragraph = document.add_paragraph(style="Normal")
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    paragraph.paragraph_format.first_line_indent = Pt(0)
    paragraph.paragraph_format.left_indent = Pt(0)
    paragraph.paragraph_format.right_indent = Pt(0)
    paragraph.paragraph_format.line_spacing = 1.05
    paragraph.paragraph_format.space_before = Pt(1)
    paragraph.paragraph_format.space_after = Pt(1)
    paragraph.paragraph_format.keep_together = True
    section = document.sections[0]
    usable = section.page_width - section.left_margin - section.right_margin
    paragraph.paragraph_format.tab_stops.add_tab_stop(int(usable * 0.50), WD_TAB_ALIGNMENT.CENTER)
    paragraph.paragraph_format.tab_stops.add_tab_stop(int(usable), WD_TAB_ALIGNMENT.RIGHT)
    lead = paragraph.add_run("\t")
    set_run_font(lead, east_asia="Cambria Math", latin="Cambria Math", size=size)
    mathml = latex_to_mathml(LATEX_EQUATIONS[key])
    omml = _MATHML_TO_OMML(etree.fromstring(mathml.encode("utf-8"))).getroot()
    paragraph._p.append(deepcopy(omml))
    tail = paragraph.add_run(f"\t({key})")
    set_run_font(tail, east_asia="Cambria Math", latin="Cambria Math", size=size)
    move_before(paragraph, anchor)
    return paragraph


def add_figure(document, anchor, image_name, caption):
    paragraph = document.add_paragraph(style="Normal")
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.first_line_indent = Pt(0)
    paragraph.paragraph_format.space_before = Pt(4)
    paragraph.paragraph_format.space_after = Pt(2)
    paragraph.paragraph_format.keep_together = True
    paragraph.paragraph_format.keep_with_next = True
    section = document.sections[0]
    usable = section.page_width - section.left_margin - section.right_margin
    paragraph.add_run().add_picture(str(FIGURE_DIR / image_name), width=int(usable * 0.97))
    move_before(paragraph, anchor)

    caption_p = document.add_paragraph(style="Normal")
    caption_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption_p.paragraph_format.first_line_indent = Pt(0)
    caption_p.paragraph_format.line_spacing = 1.0
    caption_p.paragraph_format.space_before = Pt(1)
    caption_p.paragraph_format.space_after = Pt(6)
    caption_p.paragraph_format.keep_together = True
    caption_run = caption_p.add_run(caption)
    set_run_font(caption_run, size=9)
    move_before(caption_p, anchor)


def remove_old_method(document):
    body = document._element.body
    children = list(body)
    start = end = None
    for index, child in enumerate(children):
        text = element_text(child)
        if start is None and text == "3 方法":
            start = index
        if start is not None and text == "4 实验":
            end = index
            break
    if start is None or end is None or end <= start:
        raise RuntimeError("Could not locate Section 3 boundaries.")
    anchor = children[end]
    for child in children[start:end]:
        body.remove(child)
    return anchor


def build_method(document, anchor):
    add_heading(document, anchor, "3 方法", 1)
    add_heading(document, anchor, "3.1 问题定义与总体框架", 2)
    add_body(document, anchor, "本文研究经典Bicubic退化下的遥感单图像超分辨率。给定低分辨率RGB图像I_LR∈ℝ^(B×3×H×W)及其对应的高分辨率图像I_HR∈ℝ^(B×3×sH×sW)，目标是学习参数为θ的映射F_θ，得到超分辨率结果I_SR：")
    add_equation(document, anchor, "1")
    add_body(document, anchor, "其中，D_s表示倍率为s的Bicubic下采样。式（1）使用一般倍率描述任务，但本文只在s=4下进行训练与评估，不据此主张多倍率性能。")
    add_body(document, anchor, "EBSFFormer延续SwinIR的三阶段组织方式[9]，包括浅层特征提取、深层特征提取和图像重建。区别在于，本文在深层恢复过程中引入职责分化专家建模，并把组内专家行为传递给组尾空间—频率模块。网络首先通过3×3卷积把输入映射到C维浅层特征空间：")
    add_equation(document, anchor, "2")
    add_body(document, anchor, "浅层卷积保留局部连续性，并为后续token表示建立统一的通道宽度。令P(·)和P⁻¹(·)分别表示patch embedding与patch unembedding。深层阶段由G个组串联构成，第g个组记为G_g，其内部深度为D_g。组级传递和主体长残差写为")
    add_equation(document, anchor, "3a")
    add_equation(document, anchor, "3b")
    add_body(document, anchor, "式（3）把主干宽度、组数和组深度视为架构配置，而不是方法定义中的固定常数。当前实现要求D_g为偶数，以成对组织窗口注意力与移位窗口注意力；C还需与注意力头、频率降维和通道分组兼容。本文采用的具体实例在第4.2节给出。")
    add_figure(document, anchor, "figure1-ebsfformer-overview-v2.png", "图1  EBSFFormer总体架构及深层组结构。网络由浅层特征提取、G个深层组、主体残差和倍率为s的重建头构成。第g组串联D_g个RDEM—PFA—ConvFFN恢复单元，并将组内专家行为聚合后用于调节组尾EB-SFCB。实线表示特征流，虚线表示专家行为指导流。具体规模与×4实例见第4.2节。")
    add_body(document, anchor, "每个深层组包含D_g个恢复单元。令X_(g,0)=X_(g−1)，第ℓ个单元首先对归一化特征执行RDEM，得到更新后的空间特征及专家行为t_(g,ℓ)。随后，特征依次经过PFA与ConvFFN：")
    add_equation(document, anchor, "4a", 9.2)
    add_equation(document, anchor, "4b", 9.4)
    add_equation(document, anchor, "4c", 9.5)
    add_body(document, anchor, "其中，S和S⁻¹表示token与二维特征布局之间的无参数重排。相邻单元交替使用窗口和移位窗口PFA，以完成局部注意和跨窗口交互；ConvFFN在注意力之后补充局部通道变换。这些组件继承既有骨干，本文不把其注意力形式作为新增贡献。")
    add_body(document, anchor, "组内恢复结束后，网络将组尾token还原为空间特征F_g^pre，并计算该组相对输入所产生的特征变化Δ_g。组内全部专家行为经GEBD聚合为b_g，用于控制EB-SFCB：")
    add_equation(document, anchor, "5a", 9.5)
    add_equation(document, anchor, "5b", 8.7)
    add_body(document, anchor, "Δ_g只作为控制器描述当前组处理幅度的输入；直接连接X_(g,0)与X_g的组级残差负责传递主特征。图1用实线区分组主链和残差路径，用虚线表示从专家行为到组尾调制的指导路径。")
    add_body(document, anchor, "深层特征与浅层特征融合后，网络在低分辨率特征域加入输入跳连，并通过重建头输出图像：")
    add_equation(document, anchor, "6", 9.5)
    add_body(document, anchor, "其中，R_C把RGB输入扩展到C个通道。当前实现采用无参数的通道重复，它属于重建前的全局跳连，而不是本文的创新模块。H_rec由卷积、PixelShuffle和输出卷积组成[23]；具体的中间宽度与×4上采样实现放在第4.2节说明。")

    add_heading(document, anchor, "3.2 职责分化专家混合器", 2)
    add_body(document, anchor, "常见多分支设计主要用不同尺寸的方形卷积核区分专家。此类分支共享相近的局部滤波机制，容易形成高度相关的响应。RDEM不再只改变感受野大小，而是把方向连续性、全局通道关系和多尺度结构分别映射到三种算子路径。三类专家接收同一输入M∈ℝ^(B×C×H×W)，并由全局内容路由器GCR进行样本级稠密融合，如图2所示。")
    add_figure(document, anchor, "figure2-rdem-v2.png", "图2  RDEM结构及专家行为生成。GCR依据全局内容产生三个稠密Softmax权重，DDE、LRCE和MSSE分别采用方向卷积、低秩全局调制和多膨胀率卷积。三个专家均参与计算，其加权响应经小尺度残差注入主特征。路由偏好π与响应能量修正后的有效贡献ρ共同构成专家行为。")
    add_body(document, anchor, "全局内容路由。 GCR对输入执行全局平均池化，随后使用隐藏宽度为C_r的两层映射产生三个logit。Softmax输出路由偏好π=[π_d,π_c,π_s]：", lead="全局内容路由。")
    add_equation(document, anchor, "7", 8.9)
    add_body(document, anchor, "三个专家在训练和推理时均参与计算。RDEM不使用Top-k、稀疏dispatch或负载均衡损失，因此π表示稠密特征组合比例，而不是稀疏专家激活结果。")
    add_body(document, anchor, "异构专家。 方向细节专家DDE先把特征投影到C_e维空间，再通过1×7与7×1深度卷积形成正交方向采样。低秩上下文专家LRCE从全局池化描述中构造C_e→R_e→C_e的通道门控。多尺度结构专家MSSE则并行采用膨胀率为1、2和3的3×3深度卷积。三条路径可概括为", lead="异构专家。")
    add_equation(document, anchor, "8a", 8.6)
    add_equation(document, anchor, "8b", 8.0)
    add_equation(document, anchor, "8c", 8.5)
    add_body(document, anchor, "其中，Z_k=GELU(P_k^in(M))∈ℝ^(B×C_e×H×W)，P_k^in和P_k^out分别完成C→C_e与C_e→C的投影；W_down:C_e→R_e，W_up:R_e→C_e；φ_d和φ_s表示分支拼接后的1×1混合与激活。DDE的条带卷积、LRCE的全局低秩调制和MSSE的多膨胀率采样构成结构上的职责差异。遥感图像中的方向边缘、重复地物和尺度变化解释了这些职责的设计动机，但专家不读取类别或目标标注，本文也不把职责名称当作已经由响应分析证明的语义专门化。")
    add_body(document, anchor, "稠密融合。 GCR权重对三类专家输出执行稠密加权，融合结果经可学习尺度α注入主特征：", lead="稠密融合。")
    add_equation(document, anchor, "9", 9.3)
    add_body(document, anchor, "α采用近零初始化，使新专家路径在训练开始时接近恒等接入。具体初值属于本文实验实例，列于第4.2节。")
    add_body(document, anchor, "专家行为。 路由概率只记录GCR的选择倾向，不能反映专家输出在当前样本上的实际幅值。RDEM对三个专家响应计算平均绝对能量，并据此修正路由权重：", lead="专家行为。")
    add_equation(document, anchor, "10a", 9.0)
    add_equation(document, anchor, "10b", 9.7)
    add_body(document, anchor, "ε为数值稳定项。π表示路由偏好，ρ表示结合路由与实际响应幅值后的相对贡献。二者均来自本次前向计算，不需要重复执行专家。行为向量t作为RDEM的第二个输出传递到组尾，而不参与当前单元的PFA特征加权。")

    add_heading(document, anchor, "3.3 专家行为引导的空间—频率协同", 2)
    add_body(document, anchor, "RDEM使每个恢复单元能够根据内容组合三类专家，但静态空间—频率模块仍无法获知一个深层组已经采用了何种专家组合，也无法判断该组对输入产生了多大改变。EBSFFormer因此在组尾建立GEBD—EBGC—EB-SFCB接口，把组内专家行为转化为空间和频率分支的通道组增益。该过程是从前序专家到后续空间—频率恢复的单向指导，不是两个模块之间的循环反馈。图3给出了完整信息链。")
    add_figure(document, anchor, "figure3-behavior-guided-sfc-v2.png", "图3  GEBD—EBGC—EB-SFCB专家行为指导链。第g个深层组将D_g个RDEM行为向量沿深度堆叠，并通过均值和总体标准差得到4E维GEBD。EBGC联合GEBD与组残差的空间绝对均值，生成K个空间增益和K个频率增益。两组增益分别调节EB-SFCB的空间残差分支和FFT分支。实线表示特征流，虚线表示行为指导流。")
    add_body(document, anchor, "组级专家行为描述。 第g组包含D_g个行为向量。GEBD首先沿深度维堆叠这些向量，再计算逐维均值和总体标准差：", lead="组级专家行为描述。")
    add_equation(document, anchor, "11a", 9.0)
    add_equation(document, anchor, "11b", 8.3)
    add_body(document, anchor, "均值描述该组平均采用的路由与响应状态，标准差记录这些状态随组内深度的变化。式（11）使用分母D_g计算总体标准差，不进行自由度校正。因为聚合结果的维度只由专家数E决定，不同深度的组可以共享同一种控制接口。本文固定E=3，因此单元行为为6维，GEBD为12维。")
    add_body(document, anchor, "专家行为指导控制器。 GEBD描述专家行为，却不直接表示当前组对输入特征的总体改变量。EBGC同时读取式（5）中的组残差Δ_g，通过绝对值空间平均避免正负响应相互抵消。令控制器降维比为R_c，隐藏宽度为C_h=max(⌊C/R_c⌋,1)，则", lead="专家行为指导控制器。")
    add_equation(document, anchor, "12a", 9.4)
    add_equation(document, anchor, "12b", 8.2)
    add_body(document, anchor, "γ_g^s,γ_g^f∈ℝ^(B×K)分别为空间和频率通道组增益，K必须整除C。每个增益广播到连续的C/K个通道。1+tanh(·)把控制量转换为以1为中心的有界增益，控制器从单位增益开始训练。这里的R_c是EBGC的降维比，与LRCE的低秩瓶颈宽度R_e是两个独立参数。最终模型保留行为指导链的梯度，使重建误差能够经EBGC和GEBD传回RDEM。")
    add_body(document, anchor, "空间与频率分支。 EB-SFCB接收组尾特征X=F_g^pre。空间分支用两层3×3卷积构造局部残差；频率分支先把通道降至C_f=C/2，再对完整特征执行正交归一化rFFT2。实现把复数频率特征的实部和虚部沿通道打包，通过1×1卷积进行逐频率位置混合，再经irFFT2回到空间域：", lead="空间与频率分支。")
    add_equation(document, anchor, "13a", 9.2)
    add_equation(document, anchor, "13b", 9.6)
    add_equation(document, anchor, "13c", 8.0)
    add_body(document, anchor, "其中，δ为LeakyReLU，Ψ表示频域实虚部的1×1混合和激活。该分支处理完整rFFT2表示，没有人工设置高低频阈值，也没有把通道组预先对应到特定频带。因此，本文把它表述为频率域特征混合，而不声称显式分离高频和低频。")
    add_body(document, anchor, "分支调制与融合。 EBGC生成的两类增益分别作用于空间和频率分支。记Expand_K为从K个组增益到C个通道的重复扩展，则", lead="分支调制与融合。")
    add_equation(document, anchor, "14a", 8.1)
    add_equation(document, anchor, "14b", 9.0)
    add_body(document, anchor, "基础空间残差分支、傅里叶变换与拼接融合沿用已有SFB的双分支组织。本文新增的关系位于跨模块接口：RDEM显式输出专家行为，GEBD汇总组内状态，EBGC再联合专家行为和组残差调节两条恢复分支。这样，频率建模不再以固定融合规则处理所有样本，而是根据前序专家实际处理状态改变各通道组的响应尺度。")

    add_heading(document, anchor, "3.4 训练目标", 2)
    add_body(document, anchor, "EBSFFormer使用像素域L1损失进行端到端训练。对包含N对LR—HR图像的训练批次，重建目标为")
    add_equation(document, anchor, "15", 9.2)
    add_body(document, anchor, "训练不引入感知损失、对抗损失、额外频率损失或专家负载均衡损失。GCR路由、专家响应描述和EBGC增益均由同一重建目标联合学习。优化器、学习率、训练迭代、数据增强以及网络实例化参数在第4.2节统一说明。")


def replace_paragraph(paragraph, text):
    for run in list(paragraph.runs):
        paragraph._p.remove(run._element)
    run = paragraph.add_run(text)
    set_run_font(run)
    format_body(paragraph)


def insert_after(paragraph, text):
    new_para = paragraph._parent.add_paragraph(style="Normal")
    paragraph._p.addnext(new_para._p)
    replace_paragraph(new_para, text)
    return new_para


def update_cross_section_consistency(document):
    for paragraph in document.paragraphs:
        text = paragraph.text
        if text.startswith("EBSFFormer采用SwinIR式六组Transformer骨干"):
            replace_paragraph(paragraph, text.replace("SwinIR式六组Transformer骨干", "SwinIR式Transformer骨干"))
        elif "不把窗口注意力或六组组织作为创新" in text:
            replace_paragraph(paragraph, text.replace("不把窗口注意力或六组组织作为创新", "不把窗口注意力或组级组织作为创新"))

    implementation = None
    for paragraph in document.paragraphs:
        if paragraph.text.startswith("EBSFFormer基于PyTorch与BasicSR框架实现"):
            implementation = paragraph
            break
    if implementation is None:
        raise RuntimeError("Could not locate Section 4.2 implementation paragraph.")

    replace_paragraph(
        implementation,
        "EBSFFormer基于PyTorch与BasicSR框架实现[29–30]。本文将通用架构实例化为×4模型：主干宽度C=180，深层组数G=6，各组深度为[4,4,4,6,6,6]。RDEM固定包含三个专家，专家内部宽度C_e=22，LRCE瓶颈宽度R_e=8，GCR隐藏宽度C_r=22。EBGC采用K=6个通道组和降维比R_c=8，对应隐藏宽度C_h=22；频率分支宽度C_f=C/2=90，重建头中间宽度C_u=64。RDEM残差尺度初始化为0.001；EBGC输出层权重和偏置初始化为0，使空间与频率分支从单位增益开始。最终配置使用完整π+ρ指导，不截断指导链梯度。",
    )
    second = insert_after(
        implementation,
        "Transformer恢复单元采用16×16窗口，各深层组使用6个注意力头，并在相邻单元间交替执行窗口与移位窗口计算。PFA的Top-k配置按深度依次为1024×2、256×2、128×2、64×3、32×3和16×3；MLP比例设为2，ConvFFN的深度卷积核大小为7。主体残差使用单个3×3卷积，×4重建头通过两级PixelShuffle×2完成上采样。",
    )
    insert_after(
        second,
        "训练从iteration 0开始，不加载预训练模型。训练图块的GT尺寸为192×192，使用随机水平翻转和旋转增强；单GPU批大小为6，随机种子为10。优化器采用Adam，初始学习率为2×10⁻⁴，β₁=0.9、β₂=0.99，权重衰减为0。MultiStepLR在250k、320k、380k和400k次迭代将学习率乘以0.5，总训练长度为420k；重建损失为L1，EMA衰减为0.999。",
    )

    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text.startswith("【作者核验】请从最终YAML与日志补入优化器"):
                    cell.text = (
                        "【作者核验】最终YAML中的网络、优化器、学习率调度、数据增强和训练长度已写入第4.2节。"
                        "投稿前仍需补充GPU型号、PyTorch/CUDA版本、混合精度设置和checkpoint选择规则，并建立"
                        "“commit—配置—checkpoint—评估输出”的一一对应档案。当前31.2638/0.8252按作者确认写入，"
                        "但仍需完成最终GCR配置与原始训练/评估证据的归档映射。"
                    )
                    for paragraph in cell.paragraphs:
                        format_body(paragraph, first_line=False)
                        for run in paragraph.runs:
                            set_run_font(run, size=9.5)


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)
    for image in (
        "figure1-ebsfformer-overview-v2.png",
        "figure2-rdem-v2.png",
        "figure3-behavior-guided-sfc-v2.png",
    ):
        if not (FIGURE_DIR / image).exists():
            raise FileNotFoundError(FIGURE_DIR / image)

    document = Document(SOURCE)
    anchor = remove_old_method(document)
    build_method(document, anchor)
    update_cross_section_consistency(document)

    document.core_properties.title = "EBSFFormer中文论文初稿v0.3：通用化方法章节"
    document.core_properties.subject = "职责分化专家行为引导的空间—频率协同遥感图像超分辨率"
    document.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
