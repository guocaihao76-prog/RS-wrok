from copy import deepcopy
from pathlib import Path
import sys

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from lxml import etree


ROOT = Path(r"C:\Users\64867\Documents\GitHub\RS-wrok\research\EFMSR-paper-staging-20260808-worktrees\20260807-165101-paper-writing-evidence-hmepa-eg-sfb")
SOURCE = ROOT / "docs" / "paper-preparation" / "EBSFFormer-Chinese-Draft-v0.1.docx"
OUTPUT = ROOT / "docs" / "paper-preparation" / "EBSFFormer-Chinese-Draft-v0.2-Method-Rewritten.docx"
FIGURE_DIR = ROOT / "docs" / "paper-preparation" / "figures"
EQUATION_RUNTIME = ROOT / "tmp" / "equation-runtime"
MML2OMML = Path(r"C:\Program Files (x86)\Microsoft Office\root\Office16\MML2OMML.XSL")
sys.path.insert(0, str(EQUATION_RUNTIME))
from latex2mathml.converter import convert as latex_to_mathml


LATEX_EQUATIONS = {
    1: r"I_{\mathrm{LR}}=D_4(I_{\mathrm{HR}}),\quad I_{\mathrm{SR}}=F_{\theta}(I_{\mathrm{LR}}),\quad s=4",
    2: r"F_0=H_{\mathrm{SF}}(I_{\mathrm{LR}})=\operatorname{Conv}_{3\times3}(I_{\mathrm{LR}}),\quad F_0\in\mathbb{R}^{B\times C\times H\times W}",
    3: r"X_0=P(F_0),\quad X_g=G_g(X_{g-1}),\quad g=1,\ldots,6",
    4: r"(M'_{g,i},t_{g,i})=\operatorname{RDEM}\!\left(S(\operatorname{LN}(X_{g,i-1}))\right)",
    5: r"X^{A}_{g,i}=X_{g,i-1}+\operatorname{PFA}_{g,i}\!\left(S^{-1}(M'_{g,i})\right)",
    6: r"X_{g,i}=X^{A}_{g,i}+\operatorname{ConvFFN}\!\left(\operatorname{LN}(X^{A}_{g,i})\right)",
    7: r"F_g^{\mathrm{pre}}=P^{-1}(X_{g,D_g}),\quad \Delta_g=P^{-1}(X_{g,D_g}-X_{g-1})",
    8: r"X_g=X_{g-1}+P\!\left(\operatorname{EB\!\!-\!SFCB}(F_g^{\mathrm{pre}},\Delta_g,b_g)\right)",
    9: r"F_{\mathrm{body}}=H_{\mathrm{body}}\!\left(P^{-1}(\operatorname{LN}(X_6))\right)+F_0",
    10: r"F_{\mathrm{rec}}=F_{\mathrm{body}}+R(I_{\mathrm{LR}})",
    11: r"I_{\mathrm{SR}}=H_{\mathrm{REC}}(F_{\mathrm{rec}})",
    12: r"\mathcal{L}_{\mathrm{rec}}=\frac{1}{N}\sum_{n=1}^{N}\left\|F_{\theta}(I_{\mathrm{LR}}^{(n)})-I_{\mathrm{HR}}^{(n)}\right\|_1",
    13: r"\pi=\operatorname{Softmax}\!\left(W_2^r\operatorname{ReLU}(W_1^r\operatorname{GAP}(M))\right),\quad \pi\in\mathbb{R}^{B\times3}",
    14: r"Z_d=\operatorname{GELU}(P_d^{\mathrm{in}}(M))",
    15: r"E_d(M)=P_d^{\mathrm{out}}\!\left\{Z_d+\operatorname{GELU}\!\left[P_d^{\mathrm{mix}}\!\left(\operatorname{DW}_{1\times7}(Z_d)\,\|\,\operatorname{DW}_{7\times1}(Z_d)\right)\right]\right\}",
    16: r"Z_c=\operatorname{GELU}(P_c^{\mathrm{in}}(M)),\quad a_c=\operatorname{Sigmoid}\!\left(W_{\mathrm{up}}^c\operatorname{GELU}(W_{\mathrm{down}}^c\operatorname{GAP}(Z_c))\right)",
    17: r"E_c(M)=P_c^{\mathrm{out}}\!\left[Z_c\odot(1+a_c)\right]",
    18: r"Z_s=\operatorname{GELU}(P_s^{\mathrm{in}}(M))",
    19: r"E_s(M)=P_s^{\mathrm{out}}\!\left\{Z_s+\operatorname{GELU}\!\left[P_s^{\mathrm{mix}}\!\left(\mathop{\|}_{d\in\{1,2,3\}}\operatorname{DW}_{3\times3}^{d}(Z_s)\right)\right]\right\}",
    20: r"U=\pi_dE_d(M)+\pi_cE_c(M)+\pi_sE_s(M),\quad M'=M+\alpha U",
    21: r"e_k=\operatorname{Mean}_{C,H,W}(|E_k(M)|),\quad k\in\{d,c,s\}",
    22: r"\rho_k=\frac{\pi_ke_k+\varepsilon\pi_k}{\sum_j\pi_je_j+\varepsilon}",
    23: r"t=\operatorname{Concat}(\pi,\rho)\in\mathbb{R}^{B\times6}",
    24: r"T_g=\operatorname{Stack}(t_{g,1},\ldots,t_{g,D_g})",
    25: r"\mu_g=\frac{1}{D_g}\sum_i t_{g,i},\quad \sigma_g=\sqrt{\frac{1}{D_g}\sum_i(t_{g,i}-\mu_g)^2+\varepsilon}",
    26: r"b_g=\operatorname{Concat}(\mu_g,\sigma_g)\in\mathbb{R}^{B\times12}",
    27: r"r_g=\operatorname{Mean}_{H,W}(|\Delta_g|)\in\mathbb{R}^{B\times180}",
    28: r"h_g=\operatorname{GELU}(W_rr_g+W_bb_g),\quad a_g=1+\tanh(W_oh_g)",
    29: r"[\gamma_g^s,\gamma_g^f]=\operatorname{Split}(a_g),\quad \gamma_g^s,\gamma_g^f\in\mathbb{R}^{B\times6}",
    30: r"S_g=F_g^{\mathrm{pre}}+C_{s,2}^{3\times3}\!\left[\operatorname{LReLU}\!\left(C_{s,1}^{3\times3}(F_g^{\mathrm{pre}})\right)\right]",
    31: r"Z_g=\operatorname{LReLU}(C_{\downarrow}^{1\times1}(F_g^{\mathrm{pre}})),\quad Q_g=\operatorname{rFFT2}(Z_g)",
    32: r"\widehat{Q}_g=\operatorname{Unpack}\!\left\{\operatorname{LReLU}\!\left[C_{\mathrm{fft}}^{1\times1}\!\left(\operatorname{Pack}(\operatorname{Re}(Q_g),\operatorname{Im}(Q_g))\right)\right]\right\}",
    33: r"F_g^f=C_{\uparrow}^{1\times1}\!\left[Z_g+\operatorname{irFFT2}(\widehat{Q}_g)\right]",
    34: r"\widetilde{S}_g=\Gamma_g^s\odot S_g,\quad \widetilde{F}_g^f=\Gamma_g^f\odot F_g^f",
    35: r"Y_g=C_{\mathrm{fuse}}^{1\times1}(\widetilde{S}_g\,\|\,\widetilde{F}_g^f),\quad X_g=X_{g-1}+P(Y_g)",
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


def move_before(paragraph_or_table, anchor):
    element = paragraph_or_table._element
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
        latin="Times New Roman",
        size={1: 14, 2: 12, 3: 11}[level],
        bold=True,
    )
    paragraph.paragraph_format.keep_with_next = True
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


def add_equation(document, anchor, equation, number, size=10.5):
    paragraph = document.add_paragraph(style="Normal")
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    paragraph.paragraph_format.first_line_indent = Pt(0)
    paragraph.paragraph_format.left_indent = Pt(0)
    paragraph.paragraph_format.right_indent = Pt(0)
    paragraph.paragraph_format.line_spacing = 1.15
    paragraph.paragraph_format.space_before = Pt(2)
    paragraph.paragraph_format.space_after = Pt(2)
    paragraph.paragraph_format.keep_together = True
    section = document.sections[0]
    usable = section.page_width - section.left_margin - section.right_margin
    paragraph.paragraph_format.tab_stops.add_tab_stop(int(usable * 0.50), WD_TAB_ALIGNMENT.CENTER)
    paragraph.paragraph_format.tab_stops.add_tab_stop(int(usable), WD_TAB_ALIGNMENT.RIGHT)
    lead = paragraph.add_run("\t")
    set_run_font(lead, east_asia="Cambria Math", latin="Cambria Math", size=size)
    latex = LATEX_EQUATIONS[number]
    mathml = latex_to_mathml(latex)
    omml = _MATHML_TO_OMML(etree.fromstring(mathml.encode("utf-8"))).getroot()
    paragraph._p.append(deepcopy(omml))
    tail = paragraph.add_run(f"\t({number})")
    set_run_font(tail, east_asia="Cambria Math", latin="Cambria Math", size=size)
    move_before(paragraph, anchor)
    return paragraph


def add_figure(document, anchor, image_path, caption, page_break=False):
    paragraph = document.add_paragraph(style="Normal")
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.first_line_indent = Pt(0)
    paragraph.paragraph_format.space_before = Pt(4)
    paragraph.paragraph_format.space_after = Pt(2)
    paragraph.paragraph_format.keep_with_next = True
    if page_break:
        paragraph.paragraph_format.page_break_before = True
    section = document.sections[0]
    usable = section.page_width - section.left_margin - section.right_margin
    run = paragraph.add_run()
    run.add_picture(str(image_path), width=int(usable * 0.97))
    move_before(paragraph, anchor)

    caption_p = document.add_paragraph(style="Normal")
    caption_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption_p.paragraph_format.first_line_indent = Pt(0)
    caption_p.paragraph_format.line_spacing = 1.0
    caption_p.paragraph_format.space_before = Pt(1)
    caption_p.paragraph_format.space_after = Pt(6)
    caption_run = caption_p.add_run(caption)
    set_run_font(caption_run, size=9)
    move_before(caption_p, anchor)
    return paragraph, caption_p


def add_page_break(document, anchor):
    paragraph = document.add_paragraph(style="Normal")
    paragraph.paragraph_format.first_line_indent = Pt(0)
    paragraph.add_run().add_break(WD_BREAK.PAGE)
    move_before(paragraph, anchor)


def remove_old_method(document):
    body = document._element.body
    children = list(body)
    start = None
    end = None
    for index, child in enumerate(children):
        text = element_text(child)
        if start is None and text == "3 方法":
            start = index
        if start is not None and text == "4 实验":
            end = index
            break
    if start is None or end is None or end <= start:
        raise RuntimeError("Could not locate the existing Section 3 boundaries.")
    anchor = children[end]
    for child in children[start:end]:
        body.remove(child)
    return anchor


def build_method(document, anchor):
    add_heading(document, anchor, "3 方法", 1)
    add_heading(document, anchor, "3.1 网络架构", 2)

    add_body(
        document,
        anchor,
        "本文研究经典Bicubic退化下的遥感单图像超分辨率。给定低分辨率图像I_LR∈ℝ^(B×3×H×W)及其对应的高分辨率图像I_HR∈ℝ^(B×3×sH×sW)，模型F_θ在固定倍率s=4下预测超分辨率结果I_SR。任务关系写为",
    )
    add_equation(document, anchor, "I_LR = D₄(I_HR),    I_SR = F_θ(I_LR),    s = 4", 1)
    add_body(
        document,
        anchor,
        "其中，D₄(·)表示实验协议中的×4 Bicubic下采样，B、H和W分别表示批大小、低分辨率图像高度和宽度。网络输入和输出均为RGB图像。EBSFFormer沿用SwinIR的三阶段组织方式[9]，由浅层特征提取、深层特征提取和图像重建组成；本文的结构变化集中在深层特征组内部。",
    )
    add_figure(
        document,
        anchor,
        FIGURE_DIR / "figure1-ebsfformer-overview-preview.png",
        "图1  EBSFFormer总体架构及单个深层特征组。实线表示特征流，橙色虚线表示专家行为指导流。",
    )

    add_body(
        document,
        anchor,
        "浅层与深层特征提取。 如图1(a)所示，网络首先使用一个3×3卷积将归一化后的LR图像映射到C=180维浅层特征空间：",
        lead="浅层与深层特征提取。",
    )
    add_equation(document, anchor, "F₀ = H_SF(I_LR) = Conv₃×₃(I_LR),    F₀∈ℝ^(B×C×H×W)", 2)
    add_body(
        document,
        anchor,
        "浅层卷积保留像素邻域的局部连续性，并为后续token处理提供统一通道表示。Patch embedding P(·)将F₀重排为X₀∈ℝ^(B×HW×C)。深层主干依次包含六个特征组G₁,…,G₆，其深度为[D₁,…,D₆]=[4,4,4,6,6,6]，因此全网共有30个RDEM—PFA—ConvFFN单元。第g组的输入记为X_(g−1)，并令X_(g,0)=X_(g−1)。",
    )
    add_equation(document, anchor, "X₀ = P(F₀),    X_g = G_g(X_(g−1)),    g=1,…,6", 3)
    add_body(
        document,
        anchor,
        "单个恢复单元先对输入token执行层归一化，再恢复为空间布局并送入RDEM。RDEM输出经专家处理后的特征M′_(g,i)及六维行为向量t_(g,i)。随后，特征进入PFA窗口注意力和ConvFFN：",
    )
    add_equation(document, anchor, "(M′_(g,i), t_(g,i)) = RDEM(S(LN(X_(g,i−1))))", 4)
    add_equation(document, anchor, "Xᴬ_(g,i) = X_(g,i−1) + PFA_(g,i)(S⁻¹(M′_(g,i)))", 5)
    add_equation(document, anchor, "X_(g,i) = Xᴬ_(g,i) + ConvFFN(LN(Xᴬ_(g,i)))", 6)
    add_body(
        document,
        anchor,
        "式中，S(·)与S⁻¹(·)表示token和二维特征之间的无参数重排。PFA继承现有骨干的窗口/移位窗口计算，相邻单元交替使用W和SW划分；局部位置增强作用于value特征，ConvFFN负责注意力后的局部通道变换。这些组件用于保持与既有Transformer骨干的可比性，不作为本文新增结构。",
    )
    add_body(
        document,
        anchor,
        "组尾行为指导。 第g组完成D_g个恢复单元后，将token恢复为组尾处理前特征F_g^pre。各RDEM产生的行为向量经GEBD聚合后输入EB-SFCB。组输入与组尾处理前特征之差构成组残差Δ_g，EB-SFCB输出再通过组级残差与X_(g−1)相加：",
        lead="组尾行为指导。",
    )
    add_equation(document, anchor, "F_g^pre = P⁻¹(X_(g,D_g)),    Δ_g = P⁻¹(X_(g,D_g) − X_(g−1))", 7)
    add_equation(document, anchor, "X_g = X_(g−1) + P(EB-SFCB(F_g^pre, Δ_g, b_g))", 8)
    add_body(
        document,
        anchor,
        "Δ_g描述该组在进入空间—频率块之前已经产生的特征变化。它作为EBGC的控制输入，不替代直接连接组输入与组输出的group skip。图1(b)用实线区分这两条特征路径，并用虚线表示由t_(g,i)到b_g再到分支增益的指导路径。",
    )
    add_body(
        document,
        anchor,
        "图像重建与训练目标。 六个深层组之后，网络执行LayerNorm、patch unembedding和3×3 body卷积，并与浅层特征F₀形成长残差。当前实现还在重建前把归一化LR图像的三个通道各重复C/3=60次，形成无参数的通道扩展R(I_LR)：",
        lead="图像重建与训练目标。",
    )
    add_equation(document, anchor, "F_body = H_body(P⁻¹(LN(X₆))) + F₀", 9)
    add_equation(document, anchor, "F_rec = F_body + R(I_LR)", 10)
    add_body(
        document,
        anchor,
        "重建头先以3×3卷积把180通道映射到64通道，再通过两级PixelShuffle×2完成总倍率为×4的上采样，最后使用3×3卷积输出RGB图像[23]：",
    )
    add_equation(document, anchor, "I_SR = H_REC(F_rec)", 11)
    add_body(
        document,
        anchor,
        "训练阶段仅最小化像素级L1重建损失。设一个批次包含N对LR—HR图像，则",
    )
    add_equation(document, anchor, "L_rec = (1/N) Σ_(n=1)^N ‖F_θ(I_LR⁽ⁿ⁾) − I_HR⁽ⁿ⁾‖₁", 12)
    add_body(
        document,
        anchor,
        "模型不使用感知损失、对抗损失、额外频率损失或专家负载均衡损失。GCR路由、专家响应描述和EBGC增益均由同一个重建目标端到端学习。优化器、学习率、训练轮数、EMA和数据增强属于实验协议，在第4节说明。",
    )

    add_heading(document, anchor, "3.2 职责分化专家混合器", 2)
    add_body(
        document,
        anchor,
        "多专家结构若只用3×3、5×5和7×7卷积改变感受野，三条路径仍可能学习相近的局部滤波。RDEM因此不按单一尺度组织专家，而是设置方向细节专家DDE、低秩上下文专家LRCE和多尺度结构专家MSSE。三条路径采用不同算子，但接收相同输入M∈ℝ^(B×180×H×W)。全局内容路由器GCR为它们分配样本级稠密权重。图2给出了RDEM的特征路径和行为输出。",
    )
    add_figure(
        document,
        anchor,
        FIGURE_DIR / "figure2-rdem-docx.png",
        "图2  RDEM结构与专家行为生成。三个专家均执行；GCR产生稠密Softmax权重，π与响应幅值修正后的ρ共同构成行为向量。",
        page_break=False,
    )

    add_body(
        document,
        anchor,
        "全局内容路由器。 GCR首先对M执行全局平均池化，再通过180→22→3的两层1×1映射产生三路logit。Softmax把它们归一化为路由偏好π=[π_d,π_c,π_s]：",
        lead="全局内容路由器。",
    )
    add_equation(document, anchor, "π = Softmax(W₂ʳ ReLU(W₁ʳ GAP(M))),    π∈ℝ^(B×3)", 13)
    add_body(
        document,
        anchor,
        "最终GCR只读取当前内容特征M，不读取组恢复进度。π_d、π_c和π_s分别控制DDE、LRCE和MSSE在融合中的比例。该路由不执行Top-k筛选、稀疏dispatch或负载均衡，训练和推理阶段均计算三个专家。因而，π表示稠密特征组合权重，而不是稀疏激活概率。",
    )

    add_body(
        document,
        anchor,
        "方向细节专家。 DDE先用1×1卷积将通道由180压缩到22，经GELU得到Z_d。两条相互正交的深度卷积分支分别使用1×7和7×1卷积；拼接后的方向响应经1×1卷积混合，并与Z_d形成局部残差，最后恢复到180通道：",
        lead="方向细节专家。",
    )
    add_equation(document, anchor, "Z_d = GELU(P_d^in(M))", 14)
    add_equation(document, anchor, "E_d(M) = P_d^out{Z_d + GELU[P_d^mix(DW₁×₇(Z_d) ‖ DW₇×₁(Z_d))]}", 15, size=9.5)
    add_body(
        document,
        anchor,
        "条带深度卷积提供区别于方形卷积的各向异性采样。它适合表达遥感图像中的道路、跑道和建筑轮廓等方向连续结构，但DDE名称只表示算子设计职责；在缺少响应可视化时，本文不把它写成已经得到语义证据支持的“边缘专家”。",
    )

    add_body(
        document,
        anchor,
        "低秩上下文专家。 LRCE同样先得到22通道特征Z_c。随后，GAP把空间信息压缩为样本级通道描述，22→8→22的瓶颈生成门控a_c，并以1+a_c调制Z_c：",
        lead="低秩上下文专家。",
    )
    add_equation(document, anchor, "Z_c = GELU(P_c^in(M)),    a_c = Sigmoid(W_up^c GELU(W_down^c GAP(Z_c)))", 16, size=9.5)
    add_equation(document, anchor, "E_c(M) = P_c^out[Z_c ⊙ (1 + a_c)]", 17)
    add_body(
        document,
        anchor,
        "门控由整幅特征汇聚得到，并广播到所有空间位置，因此LRCE提供样本级全局通道调制。秩8瓶颈限制该分支的自由度，使它与DDE的局部方向卷积形成结构差异，同时控制新增参数量。",
    )

    add_body(
        document,
        anchor,
        "多尺度结构专家。 MSSE在22通道空间中并行使用三条3×3深度卷积分支，膨胀率依次为1、2和3。分支输出在通道维拼接、混合并与输入形成残差：",
        lead="多尺度结构专家。",
    )
    add_equation(document, anchor, "Z_s = GELU(P_s^in(M))", 18)
    add_equation(document, anchor, "E_s(M) = P_s^out{Z_s + GELU[P_s^mix(‖_(d∈{1,2,3}) DW₃×₃^d(Z_s))]}", 19, size=9.5)
    add_body(
        document,
        anchor,
        "三种膨胀率以不同采样间隔覆盖近邻纹理和较宽结构。DDE、LRCE和MSSE的差别由条带卷积、全局低秩调制和多膨胀率卷积共同确定，不只是卷积核尺寸变化。遥感图像中的方向边缘、重复地物和尺度变化解释了这三种职责的设置，但专家计算本身不依赖地物类别标签。",
    )

    add_body(
        document,
        anchor,
        "稠密融合与行为输出。 GCR权重对三个专家输出执行逐样本加权求和。可训练标量α初始化为0.001，控制融合响应注入主特征的尺度：",
        lead="稠密融合与行为输出。",
    )
    add_equation(document, anchor, "U = π_dE_d(M) + π_cE_c(M) + π_sE_s(M),    M′ = M + αU", 20)
    add_body(
        document,
        anchor,
        "小尺度α使RDEM在训练初期接近恒等映射。路由概率π只能记录GCR偏好，不能反映各专家在当前样本上的实际响应幅值。RDEM因此对每个专家输出计算平均绝对能量e_k，并用π_ke_k构造响应感知贡献ρ_k：",
    )
    add_equation(document, anchor, "e_k = Mean_(C,H,W)(|E_k(M)|),    k∈{d,c,s}", 21)
    add_equation(document, anchor, "ρ_k = (π_ke_k + επ_k) / (Σ_j π_je_j + ε)", 22)
    add_equation(document, anchor, "t = Concat(π,ρ)∈ℝ^(B×6)", 23)
    add_body(
        document,
        anchor,
        "ε为数值稳定项。π记录内容路由偏好，ρ记录经响应幅值修正后的相对贡献估计。二者来自已经执行的路由与专家输出，不需要再次计算专家。行为向量t作为RDEM的第二个输出，由虚线接口传给组尾空间—频率模块。",
    )

    add_heading(document, anchor, "3.3 专家行为引导的空间—频率协同", 2)
    add_body(
        document,
        anchor,
        "RDEM形成内容相关的专家组合，但固定空间—频率块仍不知道前序单元采用了何种路由，也不知道各专家产生了多大响应。EBSFFormer在每个深层组的尾部设置EB-SFCB，并通过GEBD—EBGC接口把组内专家行为转换为空间和频率分支的通道组增益。图3按专家行为聚合、控制量生成和双分支特征处理三条信息带展示这一过程。",
    )
    add_figure(
        document,
        anchor,
        FIGURE_DIR / "figure3-behavior-guided-sfc-docx.png",
        "图3  GEBD—EBGC—EB-SFCB专家行为指导链。GEBD与增益使用虚线表示，参与重建的空间/频率特征使用实线表示。",
        page_break=False,
    )

    add_body(
        document,
        anchor,
        "组级专家行为描述。 第g组包含D_g个RDEM。将它们输出的t_(g,i)沿深度维堆叠为T_g∈ℝ^(B×D_g×6)，再计算均值μ_g与总体标准差σ_g：",
        lead="组级专家行为描述。",
    )
    add_equation(document, anchor, "T_g = Stack(t_(g,1),…,t_(g,D_g))", 24)
    add_equation(document, anchor, "μ_g = (1/D_g)Σ_i t_(g,i),    σ_g = √[(1/D_g)Σ_i(t_(g,i)−μ_g)² + ε]", 25, size=9.5)
    add_equation(document, anchor, "b_g = Concat(μ_g,σ_g)∈ℝ^(B×12)", 26)
    add_body(
        document,
        anchor,
        "μ_g描述该组的平均路由和响应状态，σ_g记录这些状态随组内深度的变化。式(25)使用分母D_g计算总体标准差，不进行自由度校正。无论组深度为4还是6，GEBD都输出固定12维向量b_g，因此同一种EBGC接口可以用于六个深层组。",
    )

    add_body(
        document,
        anchor,
        "专家行为指导控制器。 单独使用b_g不能表示当前组已经对输入特征产生了多大改变。EBGC还读取式(7)中的组残差Δ_g，并对其绝对值执行空间平均：",
        lead="专家行为指导控制器。",
    )
    add_equation(document, anchor, "r_g = Mean_(H,W)(|Δ_g|)∈ℝ^(B×180)", 27)
    add_body(
        document,
        anchor,
        "绝对值池化避免正负残差相互抵消。残差描述r_g与GEBD分别投影到22维，二者相加后经GELU和22→12映射生成有界增益：",
    )
    add_equation(document, anchor, "h_g = GELU(W_r r_g + W_b b_g),    a_g = 1 + tanh(W_o h_g)", 28)
    add_equation(document, anchor, "[γ_g^s, γ_g^f] = Split(a_g),    γ_g^s,γ_g^f∈ℝ^(B×6)", 29)
    add_body(
        document,
        anchor,
        "W_r、W_b和W_o的维度依次为180→22、12→22和22→12。W_o的权重与偏置均为零初始化，因此训练开始时γ_g^s和γ_g^f严格等于1。每个标量增益随后连续重复30次，扩展为Γ_g^s,Γ_g^f∈ℝ^(B×180×1×1)。六个通道组不预设具体语义，也不对应人工划分的六个频带。最终配置使用π与ρ的完整GEBD，并保持指导链梯度，不执行detach。",
    )

    add_body(
        document,
        anchor,
        "空间残差分支。 给定组尾处理前特征F_g^pre，空间分支使用两层3×3卷积提取局部结构，并在分支内部保留输入残差：",
        lead="空间残差分支。",
    )
    add_equation(document, anchor, "S_g = F_g^pre + C_s,2³×³[LReLU(C_s,1³×³(F_g^pre))]", 30)
    add_body(
        document,
        anchor,
        "两层卷积维持180通道，LeakyReLU位于卷积之间。该分支主要在空间邻域中处理边缘和纹理连续性，EBGC产生的Γ_g^s在分支计算完成后执行通道组缩放。",
    )

    add_body(
        document,
        anchor,
        "频率变换分支。 频率分支先用1×1卷积把通道数由C降到C/2，并在空间维度执行正交归一化的二维实数快速傅里叶变换：",
        lead="频率变换分支。",
    )
    add_equation(document, anchor, "Z_g = LReLU(C_↓¹×¹(F_g^pre)),    Q_g = rFFT2(Z_g)", 31)
    add_body(
        document,
        anchor,
        "rFFT2输出复数频率特征。实现将Q_g的实部与虚部沿通道维打包，通过1×1卷积在每个频率位置混合实虚分量，再恢复复数形式：",
    )
    add_equation(document, anchor, "Q̂_g = Unpack{LReLU[C_fft¹×¹(Pack(Re(Q_g),Im(Q_g)))]}", 32, size=9.5)
    add_body(
        document,
        anchor,
        "混合后的频率特征经irFFT2返回空间域，并与降维特征Z_g形成分支残差；最后用1×1卷积恢复到180通道：",
    )
    add_equation(document, anchor, "F_g^f = C_↑¹×¹[Z_g + irFFT2(Q̂_g)]", 33)
    add_body(
        document,
        anchor,
        "当前频率分支处理完整rFFT2表示，没有使用人工高低频阈值或频带切分。因此，方法正文把它表述为频率域特征混合，而不把某个通道组直接解释为特定高频子带。",
    )

    add_body(
        document,
        anchor,
        "分支调制与融合。 EBGC产生的空间和频率增益分别作用于S_g与F_g^f。两条调制后特征沿通道维拼接，并通过1×1卷积融合：",
        lead="分支调制与融合。",
    )
    add_equation(document, anchor, "S̃_g = Γ_g^s ⊙ S_g,    F̃_g^f = Γ_g^f ⊙ F_g^f", 34)
    add_equation(document, anchor, "Y_g = C_fuse¹×¹(S̃_g ‖ F̃_g^f),    X_g = X_(g−1) + P(Y_g)", 35)
    add_body(
        document,
        anchor,
        "基础空间残差分支、FFT变换和拼接融合沿用既有SFB的基本组织。EBSFFormer增加的是RDEM行为输出、组级统计以及由GEBD和组残差共同驱动的分支增益接口。该接口改变空间与频率分支的输入尺度，而不是在末端额外增加一条独立重建路径。基础SFB的正式文献与工程出处将在投稿前核验并补入参考文献。",
    )

    add_heading(document, anchor, "3.4 机制讨论", 2)
    add_body(
        document,
        anchor,
        "EBSFFormer的核心关系不是把多专家模块和FFT模块并排放入同一骨干，而是让前序专家处理状态成为组尾空间—频率恢复的条件。RDEM先用三种算子生成内容相关响应。π说明GCR倾向使用哪条路径，ρ补充专家实际响应幅值。GEBD再把一个深层组内的平均状态与层间变化压缩为固定描述，EBGC结合组残差幅值决定空间和频率分支各通道组的缩放。图1—3中的虚线完整对应这条行为链。",
    )
    add_body(
        document,
        anchor,
        "这一关系是单向的前向指导：专家行为调节后续空间和频率分支，EB-SFCB不会把新特征反向作为当前RDEM的路由输入。因此，正文不把该机制称为双向交互。最终配置不截断梯度，重建误差仍可经EBGC和GEBD传回RDEM，使行为生成与分支调制在同一目标下联合学习。",
    )
    add_body(
        document,
        anchor,
        "两个初始化约束降低了新增路径在训练初期对骨干的扰动。RDEM中的α从0.001开始，使专家融合接近恒等注入；EBGC输出层从零开始，使两条分支的初始增益均为1。训练随后根据AID样本逐步调整路由、响应描述和分支增益，而不需要额外的专家监督或频率损失。",
    )
    add_body(
        document,
        anchor,
        "本文以遥感图像中的方向边缘、重复地物和尺度变化说明三类专家的设计动机，但网络不读取地物类别或目标框。DDE、LRCE和MSSE是否形成预期的响应差异仍需由消融与行为可视化验证。方法部分只陈述可由代码确定的结构分工，不把设计名称当作实验结论。",
    )
    add_body(
        document,
        anchor,
        "从继承边界看，浅层卷积、六组Transformer主干、窗口/移位窗口注意、局部位置增强、ConvFFN和PixelShuffle属于既有骨干与重建组织；基础空间—频率双分支也不是本文重新提出的结构。本文方法的新增范围包括职责分化的RDEM，以及从[π,ρ]到GEBD、EBGC和EB-SFCB分支增益的显式接口。该边界使方法主张与当前代码演化关系保持一致。",
    )


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)
    for figure in (
        FIGURE_DIR / "figure1-ebsfformer-overview-preview.png",
        FIGURE_DIR / "figure2-rdem-docx.png",
        FIGURE_DIR / "figure3-behavior-guided-sfc-docx.png",
    ):
        if not figure.exists():
            raise FileNotFoundError(figure)

    document = Document(SOURCE)
    anchor = remove_old_method(document)
    build_method(document, anchor)
    document.core_properties.title = "EBSFFormer中文论文初稿v0.2——方法章节重写"
    document.core_properties.subject = "基于SwinIR与EFMSR方法写作结构重写的EBSFFormer方法章节"
    document.core_properties.keywords = "EBSFFormer, 遥感图像超分辨率, RDEM, EB-SFCB"
    document.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
