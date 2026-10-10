from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_ALIGN_VERTICAL, WD_CELL_VERTICAL_ALIGNMENT, WD_ROW_HEIGHT_RULE, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor


ROOT = Path(r"C:\Users\64867\Documents\rs_work\.codex-paper-draft")
OUT = ROOT / "EBSFFormer-Chinese-Draft-v0.1.docx"

BLUE = "1F4E79"
GRAY = "F2F2F2"
NOTE = "FFF2CC"
BLACK = "000000"


def set_run_font(run, east_asia="宋体", latin="Times New Roman", size=10.5, bold=None, color=None, italic=None):
    run.font.name = latin
    run._element.rPr.rFonts.set(qn("w:eastAsia"), east_asia)
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color:
        run.font.color.rgb = RGBColor.from_string(color)
    return run


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_border(cell, **kwargs):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    borders = tc_pr.first_child_found_in("w:tcBorders")
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        if edge not in kwargs:
            continue
        tag = "w:" + edge
        element = borders.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            borders.append(element)
        for key, value in kwargs[edge].items():
            element.set(qn("w:" + key), str(value))


def set_repeat_table_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def prevent_row_split(row):
    tr_pr = row._tr.get_or_add_trPr()
    cant_split = OxmlElement("w:cantSplit")
    tr_pr.append(cant_split)


def set_repeat_footer_page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    set_run_font(run, size=9)
    fld_char1 = OxmlElement("w:fldChar")
    fld_char1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_char2 = OxmlElement("w:fldChar")
    fld_char2.set(qn("w:fldCharType"), "end")
    run._r.extend([fld_char1, instr, fld_char2])


def set_keep_with_next(paragraph, value=True):
    p_pr = paragraph._p.get_or_add_pPr()
    keep_next = p_pr.find(qn("w:keepNext"))
    if keep_next is None:
        keep_next = OxmlElement("w:keepNext")
        p_pr.append(keep_next)
    keep_next.set(qn("w:val"), "1" if value else "0")


def set_keep_lines(paragraph, value=True):
    p_pr = paragraph._p.get_or_add_pPr()
    keep_lines = p_pr.find(qn("w:keepLines"))
    if keep_lines is None:
        keep_lines = OxmlElement("w:keepLines")
        p_pr.append(keep_lines)
    keep_lines.set(qn("w:val"), "1" if value else "0")


def add_text(doc, text, *, indent=True, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=10.5,
             bold_prefix=None, italic=False, space_after=3, line=1.5):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.line_spacing = line
    p.paragraph_format.space_after = Pt(space_after)
    if indent:
        p.paragraph_format.first_line_indent = Cm(0.74)
    if bold_prefix and text.startswith(bold_prefix):
        r1 = p.add_run(bold_prefix)
        set_run_font(r1, size=size, bold=True)
        r2 = p.add_run(text[len(bold_prefix):])
        set_run_font(r2, size=size, italic=italic)
    else:
        r = p.add_run(text)
        set_run_font(r, size=size, italic=italic)
    return p


def add_equation(doc, text, number=None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.0
    r = p.add_run(text)
    set_run_font(r, east_asia="Cambria Math", latin="Cambria Math", size=10.5, italic=True)
    if number:
        r2 = p.add_run(f"    ({number})")
        set_run_font(r2, east_asia="Cambria Math", latin="Cambria Math", size=10.5)
    set_keep_lines(p)
    return p


def add_author_note(doc, text):
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    cell = table.cell(0, 0)
    set_cell_shading(cell, NOTE)
    set_cell_border(cell, top={"val": "single", "sz": "6", "color": "BF9000"},
                    bottom={"val": "single", "sz": "6", "color": "BF9000"},
                    left={"val": "single", "sz": "6", "color": "BF9000"},
                    right={"val": "single", "sz": "6", "color": "BF9000"})
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.0
    r = p.add_run("【作者核验】" + text)
    set_run_font(r, east_asia="微软雅黑", size=9, bold=True, color="7F6000")
    return table


def add_figure_placeholder(doc, caption, lines, height_cm=4.2):
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    cell = table.cell(0, 0)
    cell.width = Cm(14.8)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    set_cell_shading(cell, "F7F7F7")
    set_cell_border(cell, top={"val": "single", "sz": "8", "color": "A6A6A6"},
                    bottom={"val": "single", "sz": "8", "color": "A6A6A6"},
                    left={"val": "single", "sz": "8", "color": "A6A6A6"},
                    right={"val": "single", "sz": "8", "color": "A6A6A6"})
    table.rows[0].height = Cm(height_cm)
    table.rows[0].height_rule = WD_ROW_HEIGHT_RULE.AT_LEAST
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.15
    for i, line in enumerate(lines):
        if i:
            p.add_run().add_break()
        r = p.add_run(line)
        set_run_font(r, east_asia="微软雅黑", size=9.5, color="595959", bold=(i == 0))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_before = Pt(2)
    cap.paragraph_format.space_after = Pt(5)
    r = cap.add_run(caption)
    set_run_font(r, size=9.5, bold=True)
    set_keep_with_next(cap, False)
    return table


def add_caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(5)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(text)
    set_run_font(r, size=9.5, bold=True)
    set_keep_with_next(p)
    return p


def add_three_line_table(doc, headers: Sequence[str], rows: Sequence[Sequence[str]], widths_cm=None,
                         bold_cells: set[tuple[int, int]] | None = None,
                         note_cells: set[tuple[int, int]] | None = None,
                         font_size=8.8):
    bold_cells = bold_cells or set()
    note_cells = note_cells or set()
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    if widths_cm:
        for j, width in enumerate(widths_cm):
            table.columns[j].width = Cm(width)
    header = table.rows[0]
    set_repeat_table_header(header)
    prevent_row_split(header)
    for j, text in enumerate(headers):
        cell = header.cells[j]
        if widths_cm:
            cell.width = Cm(widths_cm[j])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, GRAY)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.0
        r = p.add_run(text)
        set_run_font(r, east_asia="微软雅黑", size=font_size, bold=True)
        set_cell_border(cell,
                        top={"val": "single", "sz": "12", "color": BLACK},
                        bottom={"val": "single", "sz": "8", "color": BLACK},
                        left={"val": "nil"}, right={"val": "nil"})
    for i, row_data in enumerate(rows):
        row = table.add_row()
        prevent_row_split(row)
        for j, text in enumerate(row_data):
            cell = row.cells[j]
            if widths_cm:
                cell.width = Cm(widths_cm[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if (i, j) in note_cells:
                set_cell_shading(cell, NOTE)
            p = cell.paragraphs[0]
            p.alignment = (WD_ALIGN_PARAGRAPH.CENTER
                           if j != 0 or headers[0] == "#"
                           else WD_ALIGN_PARAGRAPH.LEFT)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            r = p.add_run(str(text))
            set_run_font(r, size=font_size, bold=((i, j) in bold_cells))
            bottom = {"val": "single", "sz": "12", "color": BLACK} if i == len(rows) - 1 else {"val": "nil"}
            set_cell_border(cell, top={"val": "nil"}, bottom=bottom,
                            left={"val": "nil"}, right={"val": "nil"})
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return table


def add_heading(doc, text, level=1):
    p = doc.add_paragraph(style=f"Heading {level}")
    r = p.add_run(text)
    if level == 1:
        set_run_font(r, east_asia="微软雅黑", size=14, bold=True, color=BLUE)
    elif level == 2:
        set_run_font(r, east_asia="微软雅黑", size=12, bold=True, color=BLUE)
    else:
        set_run_font(r, east_asia="微软雅黑", size=11, bold=True, color="404040")
    set_keep_with_next(p)
    return p


def configure_document(doc):
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Inches(1.0)
    sec.bottom_margin = Inches(1.0)
    sec.left_margin = Inches(1.25)
    sec.right_margin = Inches(1.25)
    sec.header_distance = Cm(1.2)
    sec.footer_distance = Cm(1.2)
    set_repeat_footer_page_number(sec.footer.paragraphs[0])

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.font.size = Pt(10.5)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    normal.paragraph_format.first_line_indent = Cm(0.74)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(3)

    for level, size in [(1, 14), (2, 12), (3, 11)]:
        style = doc.styles[f"Heading {level}"]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string(BLUE if level < 3 else "404040")
        style.paragraph_format.first_line_indent = Cm(0)
        style.paragraph_format.space_before = Pt(10 if level == 1 else 8)
        style.paragraph_format.space_after = Pt(6 if level == 1 else 4)
        style.paragraph_format.line_spacing = 1.15


def add_title_block(doc):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.line_spacing = 1.1
    r = p.add_run("EBSFFormer：面向遥感图像超分辨率的异构专家行为引导空间—频率协同Transformer")
    set_run_font(r, east_asia="微软雅黑", size=18, bold=True, color=BLUE)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.line_spacing = 1.0
    r = p.add_run("EBSFFormer: A Heterogeneous Expert Behavior-Guided Spatial–Frequency Collaborative Transformer for Remote Sensing Image Super-Resolution")
    set_run_font(r, east_asia="Times New Roman", size=14, bold=True, color=BLUE)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run("（作者与单位信息暂留空）")
    set_run_font(r, east_asia="楷体", size=10, color="7F7F7F")

    abs_text = (
        "遥感图像超分辨率需要在有限观测条件下同时恢复局部方向边缘、跨区域结构上下文与高频纹理。"
        "现有多专家模型能够按内容调节特征处理，但若专家仅以卷积核尺度区分，其响应容易趋同；另一方面，空间—频率模块通常作为静态单元串接于骨干，"
        "无法感知前序专家已经强化了哪些成分以及仍缺少哪些信息。为此，本文提出EBSFFormer，一种异构专家行为引导的空间—频率协同Transformer。"
        "在SwinIR式分层骨干上，首先构建职责分化专家混合器（RDEM），以方向细节、低秩上下文和多尺度结构三类异构专家形成互补响应，并由全局内容路由器进行稠密自适应融合。"
        "随后，将路由偏好和能量修正后的有效贡献聚合为组级专家行为描述符，驱动专家行为引导控制器，对空间与频率分支进行分组调制，由此建立专家建模与高频恢复之间的显式信息链。"
        "在×4 Bicubic退化设置下，模型从iteration 0开始在AID上训练420k次，并直接在AID、DIOR和DOTA上评估。"
        "作者提供的单次训练结果表明，EBSFFormer在三套数据上分别获得31.2638/0.8252、31.1957/0.8230和34.4098/0.8649的PSNR/SSIM；"
        "相对SwinIR分别提高0.1045、0.1162和0.1374 dB。模型参数量为14.8005 M，相对采用同质专家指导的前序版本仅增加约0.104%。"
        "这些结果说明，利用专家实际行为而非静态串联来组织空间—频率恢复，是提升遥感图像结构重建的一条有效路径。"
    )
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run("摘要：")
    set_run_font(r, east_asia="黑体", size=10.5, bold=True)
    r = p.add_run(abs_text)
    set_run_font(r, size=10.5)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run("关键词：")
    set_run_font(r, east_asia="黑体", size=10.5, bold=True)
    r = p.add_run("遥感图像；图像超分辨率；Transformer；异构专家；空间—频率协同；行为引导")
    set_run_font(r, size=10.5)


def add_introduction(doc):
    add_heading(doc, "1 引言", 1)
    add_text(doc, "单图像超分辨率（single image super-resolution, SISR）旨在从低分辨率观测中恢复高分辨率图像，是遥感解译、制图更新与目标分析的重要前处理环节[1–2]。与一般自然图像相比，遥感图像常同时包含道路、跑道和屋顶等方向性边缘，大面积规则地物与重复纹理，不同尺度的建筑群，以及密集分布的小目标。受传感器空间分辨率、成像距离和下采样过程影响，这些信息在低分辨率图像中容易发生混叠或衰减。因而，遥感超分辨率并非只需锐化局部轮廓，还需要协调局部细节、较长程结构上下文和高频成分的恢复。")
    add_text(doc, "卷积神经网络推动了SISR从插值重建走向数据驱动恢复。SRCNN、VDSR、EDSR和RDN等方法通过深层卷积、残差连接与密集特征复用逐步提升重建质量[3–6]。然而，固定卷积核的内容适应性有限，局部操作也不易直接描述跨区域依赖。Transformer通过自注意力建模非局部关系，SwinIR进一步以窗口与移位窗口机制兼顾计算效率和跨窗口交互，成为图像恢复中的强基线[7–9]。后续HAT、SRFormer和RGT等工作继续扩大有效感受范围或改进注意力计算[10–12]。这些进展加强了骨干建模能力，但在复杂遥感场景中，同一条固定处理路径仍需同时承担方向边缘、结构上下文和多尺度纹理的恢复。")
    add_text(doc, "多专家机制为内容自适应处理提供了另一种思路：路由器可以根据输入改变不同专家的权重，使网络形成条件化计算或特征组合[13–15]。但在图像恢复中，若多个专家只是采用3×3、5×5和7×7等不同卷积核，它们的算子机制和优化目标高度相似，容易学习到重叠功能。遥感场景中的差异不仅是感受野大小不同，还体现为方向连续性、全局重复关系和尺度结构差异。因此，专家设计需要从“核大小不同”转向“恢复职责不同”，使专家互补性具有清晰的结构来源。")
    add_text(doc, "频域建模能够显式接触因下采样而衰减的高频成分。已有工作利用小波、离散余弦变换或傅里叶变换进行频率注意、频率损失和频域特征交互[16–19]；针对遥感超分辨率，也有方法围绕高频纹理重建进行专门设计[20]。不过，常见空间—频率模块通常作为固定结构串接在骨干之后：无论前序模块对当前样本作出了何种响应，空间与频率分支都按照同一种融合规则工作。这样一来，频率恢复并不知道专家已经处理了什么，也不知道当前组仍缺少何种结构信息。")
    add_text(doc, "基于上述观察，本文关注一个更具体的问题：如何让专家建模与空间—频率恢复形成可解释、低开销的跨模块协同，而不是两个相互独立的功能块。本文提出EBSFFormer。其第一部分是职责分化专家混合器（Role-Differentiated Expert Mixer, RDEM），包含方向细节专家、低秩上下文专家和多尺度结构专家，并使用全局内容路由器（Global Content Router, GCR）进行稠密融合。其第二部分是专家行为引导的空间—频率协同块（Expert-Behavior-Guided Spatial–Frequency Collaboration Block, EB-SFCB）。RDEM把路由偏好与经响应能量修正的有效贡献作为“专家行为”输出，组级聚合后驱动空间与频率分支的通道组增益。这样，后续频率恢复能够依据前序专家的实际处理行为进行调整。")
    add_text(doc, "EBSFFormer采用SwinIR式六组Transformer骨干，保留窗口注意力、局部位置增强、卷积前馈网络以及PixelShuffle重建。基础空间—频率双分支与工程实现由已有版本演化而来，本文的新增机制集中于职责分化的异构专家以及专家行为到空间—频率调制的显式接口。该表述既保证了与SwinIR基线的可比较性，也避免把沿用的骨干组织或基础频率分支误写为本文原创。")
    add_text(doc, "本文的主要贡献概括如下：")
    for idx, item in enumerate([
        "提出职责分化专家混合器RDEM。与仅按卷积核尺度区分专家的设计不同，RDEM分别针对方向细节、低秩全局上下文和多尺度结构建立异构处理路径，再由轻量GCR执行三路稠密内容路由，以结构性分工降低专家功能重叠。",
        "提出专家行为引导的空间—频率协同机制。该机制联合路由偏好与响应能量构造组级专家行为描述符，并通过EBGC调节EB-SFCB的空间和频率通道组，从而建立前序专家建模与后续高频恢复之间的显式跨模块交互。",
        "在AID训练并跨AID、DIOR和DOTA评估的统一×4协议下进行验证。作者提供结果显示，方法在三套数据上均取得最高PSNR和SSIM；同时，本文如实报告LPIPS并非各数据集最优，以及当前实验采用单随机种子的证据边界。"
    ], 1):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.74)
        p.paragraph_format.first_line_indent = Cm(-0.52)
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(f"（{idx}）{item}")
        set_run_font(r, size=10.5)
    add_text(doc, "全文其余部分安排如下：第2节回顾遥感超分辨率、Transformer、专家模型与频率建模；第3节介绍EBSFFormer；第4节给出实验协议、对比与消融；第5节总结全文。")


def add_related_work(doc):
    add_heading(doc, "2 相关工作", 1)
    add_heading(doc, "2.1 遥感图像超分辨率", 2)
    add_text(doc, "早期深度超分辨率方法主要依赖卷积网络学习低分辨率到高分辨率的非线性映射。SRCNN建立了端到端卷积框架，VDSR通过更深网络与残差学习扩大表达能力，EDSR移除不利于低层视觉的冗余归一化并加深残差骨干，RDN则利用局部与全局密集连接增强特征复用[3–6]。在遥感场景中，场景自适应多尺度注意网络等方法进一步考虑地物尺度和纹理差异[21]。这些模型对局部纹理具有较强拟合能力，但其内容相关的长程关系仍主要通过层叠卷积间接获得。")
    add_text(doc, "本文关注经典×4 Bicubic退化下的遥感单图像超分辨率。训练仅使用AID，DIOR和DOTA不参与参数更新，用于观察模型从航空场景分类图像向不同目标分布与成像尺度迁移时的跨数据集表现。该设置强调重建模型的直接泛化，而不是针对每个测试集重新训练。")

    add_heading(doc, "2.2 Transformer图像恢复", 2)
    add_text(doc, "Transformer以自注意力建立远距离依赖[7]。Swin Transformer通过层次化特征与移位窗口降低高分辨率视觉建模成本[8]，SwinIR据此构建浅层提取、深层Transformer组和重建头三阶段图像恢复框架[9]。HAT结合窗口注意力、通道注意力和重叠交叉注意以利用更大范围像素[10]；SRFormer利用置换自注意力改善大窗口下的效率[11]；RGT通过递归与广义窗口交互增强超分辨率建模[12]。本文继承SwinIR式宏观骨干，不把窗口注意力或六组组织作为创新，而是在每个注意力块前引入职责分化专家，并在组尾建立由专家行为驱动的空间—频率调节。")

    add_heading(doc, "2.3 多专家与条件化建模", 2)
    add_text(doc, "混合专家模型使用门控或路由机制组合多个子网络。稀疏门控MoE和Switch Transformer展示了条件激活专家扩展模型容量的能力[13–14]，CondConv则以样本相关权重组合卷积核[15]。这些工作说明内容路由有助于适应输入差异，但大规模稀疏分发、负载均衡与通信机制并非图像超分辨率小型网络的必要条件。本文采用三专家全部执行的稠密Softmax融合，不使用Top-k、稀疏dispatch或负载均衡损失；重点不是扩大专家数量，而是让三条路径具有不同恢复职责，并输出可被下游模块利用的行为信号。")
    add_text(doc, "现有视觉多分支设计经常以不同卷积核或不同膨胀率形成多尺度专家。若所有分支都执行相似的局部卷积，它们可能产生高相关响应。EBSFFormer把方向连续性、低秩上下文和多尺度结构分别映射到各自算子，从结构上约束分工。更重要的是，路由权重本身只反映模型的选择倾向，不能完整表示专家实际输出。因此，本文还引入响应能量修正后的有效贡献，并把二者共同聚合为专家行为。")

    add_heading(doc, "2.4 空间—频率协同", 2)
    add_text(doc, "频率建模可补充纯空间操作对高频细节的间接描述。FcaNet利用多频谱分量构建通道注意[16]，Focal Frequency Loss在频域自适应强调难恢复频率[17]，FFTformer在傅里叶空间执行高效交互[18]。遥感超分辨率中的FAT强调高频纹理恢复[20]，Frequency-Assisted Mamba则将频率信息引入状态空间建模[22]。这些方法验证了频率信息的价值，但“使用频率分支”不等于“频率分支理解前序特征处理状态”。")
    add_text(doc, "本文与静态空间—频率串联的差异在于指导变量的来源。EB-SFCB不是只从当前组尾特征生成注意，而是同时接收整组RDEM产生的路由偏好、有效贡献统计以及组残差。换言之，空间—频率模块依据前序专家如何分配处理职责及其实际响应强度来调整分支，从而形成专家—频率协同闭环。基础FFT/空间双分支沿用既有实现，本文新增的是专家行为接口和行为条件调制。")

    add_heading(doc, "2.5 小结与方法定位", 2)
    add_text(doc, "相关工作表明，Transformer、专家模型和频率建模分别能够改善上下文、内容适应与高频恢复，但三者通常作为相互独立的能力叠加。EBSFFormer将研究重点收敛为两个问题：专家之间如何产生可解释的互补性，以及专家处理结果如何显式影响后续空间—频率恢复。遥感图像中的方向边缘、重复地物、尺度变化和密集小目标为这种设计提供应用动机，但RDEM和行为指导接口本身不依赖特定地物类别，因此可被视为一种通用的专家—频率协同机制。")


def add_method(doc):
    add_heading(doc, "3 方法", 1)
    add_heading(doc, "3.1 问题定义与总体架构", 2)
    add_text(doc, "给定低分辨率遥感图像 I_LR∈R^{3×H×W}，目标是在放大倍率s=4下预测高分辨率图像 I_SR∈R^{3×sH×sW}，并逼近真实高分辨率图像 I_HR。EBSFFormer由浅层特征提取、六个深层特征组、全局残差与PixelShuffle重建头构成。浅层3×3卷积将RGB输入映射到C=180维特征F_0。第g个深层组包含D_g个“RDEM—PFA—ConvFFN”块及一个组尾EB-SFCB，其中D=[4,4,4,6,6,6]，全网共30个RDEM。")
    add_equation(doc, "F₀ = H_shallow(I_LR),    F_g = H_g(F_{g−1}),  g = 1,…,6", "1")
    add_equation(doc, "I_SR = H_rec(F₀ + H_body(F₆))", "2")
    add_text(doc, "PFA表示沿用骨干的窗口/移位窗口自注意力及局部位置增强，ConvFFN为卷积前馈网络。每个RDEM在注意力之前根据当前归一化特征进行异构专家处理，并同步输出专家行为；同一组内的行为序列被聚合后送入组尾EB-SFCB。该数据流使“专家处理”和“空间—频率恢复”不再是简单串联。")
    add_figure_placeholder(doc, "图1 EBSFFormer总体架构（待按最终代码绘制）", [
        "图形占位：EBSFFormer总体数据流",
        "LR → shallow conv → 6× deep groups → body residual → PixelShuffle ×4 → SR",
        "每组：D_g × [RDEM → PFA → ConvFFN] → GEBD aggregation → EB-SFCB",
        "绘图时用实线表示特征流，用虚线表示专家行为指导流"
    ], 5.0)

    add_heading(doc, "3.2 职责分化专家混合器", 2)
    add_text(doc, "RDEM接收层归一化后的特征M∈R^{B×C×H×W}。为避免专家只因卷积核大小不同而产生弱分化，本文设置三类不同算子路径：方向细节专家（Directional Detail Expert, DDE）、低秩上下文专家（Low-Rank Context Expert, LRCE）和多尺度结构专家（Multi-Scale Structure Expert, MSSE）。三类专家全部执行，由GCR输出的样本级权重进行稠密融合。")

    add_heading(doc, "3.2.1 全局内容路由器", 3)
    add_text(doc, "GCR首先对输入特征进行全局平均池化，再使用两层1×1映射产生三路logits。隐藏维度设为22，Softmax保证权重非负且和为1：")
    add_equation(doc, "π = Softmax(W₂·ReLU(W₁·GAP(M))),    π∈R^{B×3}", "3")
    add_text(doc, "其中W₁将通道从180压缩到22，W₂将其映射到三类专家。π=[π_d,π_c,π_s]分别对应方向细节、低秩上下文和多尺度结构。GCR不使用恢复进度、手工边缘算子、Top-k或负载均衡项；因此，路由语义保持为“当前样本内容对三类恢复职责的偏好”。")

    add_heading(doc, "3.2.2 三类异构专家", 3)
    add_text(doc, "DDE使用1×7和7×1深度卷积形成方向分解路径。长条卷积能够沿水平与垂直方向聚合连续边缘，适合处理道路、跑道、建筑轮廓及细长地物。与直接使用7×7深度卷积相比，方向分解在较低成本下形成各向异性响应。")
    add_text(doc, "LRCE面向大区域与重复结构的一致性。它先把内部22维表示投影到秩r=8的低维空间，通过全局汇聚获得紧凑上下文，再映射回22维形成通道调制。低秩瓶颈限制了上下文分支的自由度，使其更倾向提取跨位置共享的结构，而不是复制局部纹理。")
    add_text(doc, "MSSE使用膨胀率1、2和3的三条3×3深度卷积分支，以覆盖不同尺度的建筑、农田与设施结构。三分支响应在通道维融合，使该专家同时保留近邻纹理和较宽范围的结构线索。DDE、LRCE和MSSE在算子机制上分别强调各向异性、全局低秩与多尺度空间关系，其差异不仅来自感受野大小。")
    add_figure_placeholder(doc, "图2 RDEM结构及三类专家职责（待绘制）", [
        "图形占位：Role-Differentiated Expert Mixer",
        "M → GCR → π_d / π_c / π_s",
        "并行：DDE(1×7,7×1) ｜ LRCE(22→8→22) ｜ MSSE(dilation 1/2/3)",
        "dense weighted sum → residual with out_scale=0.001；同时输出 π 与 ρ"
    ], 4.8)

    add_heading(doc, "3.2.3 稠密融合与残差注入", 3)
    add_text(doc, "设三类专家输出分别为E_d(M)、E_c(M)和E_s(M)，融合特征U为：")
    add_equation(doc, "U = π_dE_d(M) + π_cE_c(M) + π_sE_s(M)", "4")
    add_equation(doc, "M_out = M + αU,    α|_{init}=0.001", "5")
    add_text(doc, "较小的可学习残差系数α使新增专家路径在训练初始阶段接近恒等映射，降低对已有Transformer骨干的扰动。由于所有专家均执行，π描述的是特征组合权重而非稀疏激活概率。")

    add_heading(doc, "3.3 组级专家行为描述符", 2)
    add_text(doc, "仅使用路由权重π指导组尾频率恢复存在局限：高权重专家不一定产生高幅值响应，而低权重专家也可能在某些样本上贡献显著结构。因此，本文同时记录专家输出的响应能量。第k个专家的能量与有效贡献定义为：")
    add_equation(doc, "e_k = Mean_{C,H,W}(|E_k(M)|)", "6")
    add_equation(doc, "ρ_k = (π_ke_k)/(Σ_j π_je_j + ε),    k∈{d,c,s}", "7")
    add_text(doc, "其中ρ=[ρ_d,ρ_c,ρ_s]是响应感知的有效贡献。对一个RDEM，连接路由偏好和有效贡献得到六维行为向量t_i=[π_i,ρ_i]。深度为D_g的第g组产生T_g∈R^{B×D_g×6}。为了同时保留平均处理倾向和组内层间变化，沿深度维计算均值与标准差：")
    add_equation(doc, "z_g = Concat(Mean_D(T_g), Std_D(T_g)) ∈ R^{B×12}", "8")
    add_text(doc, "z_g称为组级专家行为描述符（Group-wise Expert Behavior Descriptor, GEBD）。它不重新计算专家特征，只复用前向传播中已有的π和专家响应能量，因而接口开销较小。均值描述该组总体偏好，标准差反映不同层对专家职责的重新分配程度。")

    add_heading(doc, "3.4 专家行为引导的空间—频率协同", 2)
    add_text(doc, "每个深层组尾部放置一个EB-SFCB。基础块包含空间分支与FFT频率分支，并将C=180个通道划分为G=6组。本文新增专家行为引导控制器（Expert Behavior Guidance Controller, EBGC），它同时接收GEBD z_g和组残差的全局描述r_g，通过轻量多层映射输出空间与频率分支的分组增益。")
    add_equation(doc, "r_g = GAP(F_g^{res}),    [a_g^S,a_g^F] = EBGC([z_g,r_g])", "9")
    add_equation(doc, "ã_g^S = 1 + a_g^S,    ã_g^F = 1 + a_g^F,    a_g^S,a_g^F∈R^{B×6}", "10")
    add_text(doc, "EBGC最后一层采用零初始化，因此初始增益严格为1。对第m个通道组，空间分支输出S_m和频率分支输出F_m分别乘以ã_{g,m}^S和ã_{g,m}^F，再由基础融合层合并：")
    add_equation(doc, "Y_g = H_fuse(Concat_m(ã_{g,m}^S S_m), Concat_m(ã_{g,m}^F F_m)) + F_g^{res}", "11")
    add_text(doc, "这一设计的关键不是增加一个通用注意力，而是明确指导量的语义：若某组前序RDEM更偏向方向细节且产生较高有效贡献，EBGC可据此重新分配空间与频率通道组；若路由偏好在组内变化较大，标准差项也能参与调制。频率分支因而获得“专家已经处理了什么”的上下文，而不再以静态规则工作。")
    add_figure_placeholder(doc, "图3 GEBD—EBGC—EB-SFCB行为指导链（待绘制）", [
        "图形占位：专家行为到空间—频率分支的跨模块接口",
        "每层 [π, ρ] → 组内堆叠 → Mean/Std → 12-D GEBD",
        "GEBD + Group Residual GAP → EBGC → 6 spatial gains + 6 frequency gains",
        "gains 调节空间/FFT通道组 → 融合 → 组尾输出"
    ], 4.8)

    add_heading(doc, "3.5 重建目标与训练策略", 2)
    add_text(doc, "重建头使用亚像素卷积完成×4上采样[23]。训练仅采用像素级L1损失：")
    add_equation(doc, "L_rec = (1/N) Σ_{n=1}^N ||I_SR^{(n)} − I_HR^{(n)}||₁", "12")
    add_text(doc, "不引入感知损失、对抗损失或额外频率损失，以便把对比重点放在网络结构本身。训练同时维护指数滑动平均（EMA）权重，衰减系数为0.999。正式配置从iteration 0开始训练420k次，而不是从历史模型继续微调。")

    add_heading(doc, "3.6 轻量化与初始化边界", 2)
    add_text(doc, "在C=180、专家内部宽度22、LRCE秩8和GCR隐藏维度22的设置下，单个RDEM参数量为32,276。最终EBSFFormer共有14,800,503个参数；相对采用同质专家指导的前序模型14,785,083个参数增加15,420，即约0.104%。这一增量来自职责分化专家与轻量内容路由的替换和接口调整。α=0.001的残差缩放与EBGC恒等初始化共同保证新路径在训练初始阶段对骨干扰动较小。")
    add_text(doc, "需要强调的是，当前通用复杂度工具会漏计实现中的自定义扫描/矩阵模块和FFT非零开销，因此本文初稿不报告不完整的整网FLOPs。正式投稿前应在统一代码、输入尺寸与硬件下重新统计参数、延迟、吞吐和峰值显存，并归档原始输出。")

    add_heading(doc, "3.7 论文命名与实现映射", 2)
    add_text(doc, "为保证论文叙事与代码复现一致，表1给出论文术语和当前工程标识的映射。论文命名用于突出机制，代码标识用于定位版本，不应据此把沿用模块重新声明为原创。")
    add_caption(doc, "表1 论文术语与当前工程标识映射")
    add_three_line_table(doc,
        ["论文术语", "缩写", "当前工程标识/说明"],
        [
            ["整体模型", "EBSFFormer", "HMEPAEGSFBSR；router_type=legacy_gap"],
            ["职责分化专家混合器", "RDEM", "H-MEPA位置与残差范式；专家已替换"],
            ["全局内容路由器", "GCR", "legacy_gap（仅为历史枚举名）"],
            ["方向细节专家", "DDE", "DirectionalDetailExpert"],
            ["低秩上下文专家", "LRCE", "LowRankContextExpert"],
            ["多尺度结构专家", "MSSE", "MultiScaleStructureExpert"],
            ["组级专家行为描述符", "GEBD", "组内[p,q]均值与标准差"],
            ["专家行为引导控制器", "EBGC", "EG-SFB guidance controller"],
            ["专家行为引导空间—频率协同块", "EB-SFCB", "EG-SFB；基础SFB双分支沿用"],
            ["内容—进度路由器（负消融）", "CPR", "content_progress；不属于最终模型"],
        ], widths_cm=[4.6, 2.5, 8.0], font_size=8.5)


def add_experiments(doc):
    add_heading(doc, "4 实验", 1)
    add_heading(doc, "4.1 数据集与评价协议", 2)
    add_text(doc, "实验使用AID、DIOR和DOTA三套公开遥感数据集。AID包含多种航空场景，本文将其作为唯一训练集；DIOR和DOTA包含不同目标类别、成像尺度与场景分布，用于跨数据集测试[24–26]。所有实验均针对×4超分辨率。高分辨率图像经Bicubic下采样生成低分辨率输入，训练阶段从AID图像中裁剪GT尺寸为192×192的图块；测试阶段不在DIOR或DOTA上进行微调。")
    add_author_note(doc, "请在投稿前补充并核验：三套数据集实际使用的图像清单/划分、边界裁剪规则、Bicubic具体实现（MATLAB/PIL/OpenCV及参数）、是否在RGB或Y通道计算PSNR/SSIM，以及LPIPS的backbone与版本。")
    add_text(doc, "采用峰值信噪比（PSNR）、结构相似性（SSIM）和学习感知图像块相似度（LPIPS）评价重建质量[27–28]。PSNR和SSIM越高越好，LPIPS越低越好。由于本文不进行多随机种子训练，所有数值均作为固定训练与评估协议下的描述性结果，不据此主张统计显著性或跨种子稳定性。")

    add_heading(doc, "4.2 实现细节", 2)
    add_text(doc, "EBSFFormer基于PyTorch与BasicSR框架实现[29–30]。特征维度设为180，六个深层组的块数依次为[4,4,4,6,6,6]；RDEM内部宽度为22，LRCE秩为8，GCR隐藏维度为22；每个EB-SFCB将通道划分为6组。训练使用单张GPU，batch size为6，随机种子为10，L1损失，EMA衰减0.999，总迭代次数420k。所有方法的测试图像、裁剪边界和评价脚本应保持一致。")
    add_author_note(doc, "请从最终YAML与日志补入优化器、初始学习率、学习率调度、数据增强、混合精度、GPU型号、PyTorch/CUDA版本、checkpoint选择规则，并建立“commit—配置—checkpoint—评估输出”的一一对应档案。当前31.2638/0.8252按作者确认写入，但本机已定位到的同值日志名称属于MG-SFB历史目录，需在定稿前完成映射核验。")

    add_heading(doc, "4.3 与现有方法的定量比较", 2)
    add_text(doc, "比较方法覆盖插值、CNN、Transformer和Mamba四类路线，包括Bicubic、VDSR、EDSR、RDN、SwinIR、RGT[12]、FAT[20]、MambaIR[31]、MaIR[32]和DFM-Mamba。SwinIR既是公开对比方法，也是本文宏观骨干基线。表2–4列出作者提供的三数据集结果；最优值加粗。为避免不同论文训练集与退化协议造成不可比，正式稿还需逐项说明这些模型是统一重训还是使用公开权重，以及对应代码版本；DFM-Mamba的正式书目信息列入投稿前核验清单。")

    methods = [
        ("Bicubic", "Interpolation", 28.2631, 0.7213, 0.3612, 28.0128, 0.7237, 0.3611, 30.6662, 0.7729, 0.3337),
        ("VDSR", "CNN", 30.6865, 0.8079, 0.3091, 30.5842, 0.8063, 0.3140, 33.6734, 0.8492, 0.2751),
        ("EDSR", "CNN", 30.9711, 0.8166, 0.3007, 30.8672, 0.8145, 0.3062, 34.0072, 0.8571, 0.2662),
        ("RDN", "CNN", 31.0613, 0.8195, 0.2989, 30.9720, 0.8173, 0.3048, 34.1357, 0.8596, 0.2643),
        ("SwinIR", "Transformer", 31.1593, 0.8226, 0.2960, 31.0795, 0.8202, 0.3015, 34.2724, 0.8625, 0.2595),
        ("RGT", "Transformer", 31.0366, 0.8186, 0.2996, 30.9512, 0.8165, 0.3051, 34.1168, 0.8584, 0.2649),
        ("FAT", "Transformer", 31.0449, 0.8192, 0.2992, 31.0042, 0.8176, 0.3047, 34.1189, 0.8589, 0.2649),
        ("MambaIR", "Mamba", 31.1923, 0.8235, 0.2935, 31.1154, 0.8210, 0.2988, 34.3246, 0.8630, 0.2597),
        ("MaIR", "Mamba", 31.1899, 0.8231, 0.2921, 31.1054, 0.8204, 0.2974, 34.3027, 0.8627, 0.2577),
        ("DFM-Mamba", "Mamba", 31.2071, 0.8241, 0.2939, 31.1254, 0.8215, 0.2993, 34.3435, 0.8636, 0.2576),
        ("EBSFFormer", "Transformer", 31.2638, 0.8252, 0.2960, 31.1957, 0.8230, 0.3022, 34.4098, 0.8649, 0.2592),
    ]
    for ti, (caption, indexes) in enumerate([
        ("表2 AID ×4定量比较（作者提供，待归档原始评估输出）", (2, 3, 4)),
        ("表3 DIOR ×4跨数据集定量比较（作者提供，待归档原始评估输出）", (5, 6, 7)),
        ("表4 DOTA ×4跨数据集定量比较（作者提供，待归档原始评估输出）", (8, 9, 10)),
    ]):
        add_caption(doc, caption)
        rows = []
        for m in methods:
            rows.append([m[0], m[1], f"{m[indexes[0]]:.4f}", f"{m[indexes[1]]:.4f}", f"{m[indexes[2]]:.4f}"])
        # EBSFFormer best PSNR/SSIM. LPIPS best differs by dataset.
        best_lpips_row = 8 if ti < 2 else 9
        bold = {(10, 2), (10, 3), (best_lpips_row, 4)}
        add_three_line_table(doc, ["方法", "类型", "PSNR↑", "SSIM↑", "LPIPS↓"], rows,
                             widths_cm=[3.7, 3.2, 2.7, 2.7, 2.7], bold_cells=bold, font_size=8.8)

    add_text(doc, "在AID上，EBSFFormer获得31.2638 dB PSNR和0.8252 SSIM，相比SwinIR分别提高0.1045 dB和0.0026；相比PSNR/SSIM最强的其他方法DFM-Mamba，分别提高0.0567 dB和0.0011。其LPIPS为0.2960，与SwinIR相同，但高于MaIR的0.2921。这说明当前结构主要改善像素保真与结构相似性，感知距离并未同步达到最优。")
    add_text(doc, "跨数据集结果呈现相似趋势。在DIOR上，EBSFFormer相对SwinIR提高0.1162 dB PSNR和0.0028 SSIM；在DOTA上提高0.1374 dB和0.0024。与各数据集最强其他模型相比，PSNR分别领先0.0703和0.0663 dB，SSIM分别领先0.0015和0.0013。由于训练只使用AID，这些提升表明专家—频率协同能够在不同场景分布下保持较好的失真型指标表现。与此同时，DIOR上的LPIPS为0.3022、DOTA上为0.2592，均不是最优，因此不能据此宣称感知质量全面领先。")
    add_text(doc, "从方法类别看，CNN模型在三套数据上的结果整体低于较新的Transformer与Mamba模型；EBSFFormer在保留Transformer窗口建模的同时，通过异构专家和组尾行为指导进一步改善结构恢复。由于当前表格来自单次训练且部分对比模型的复现来源仍待核验，本文将其解释为同一现有评估表中的描述性优势，不使用“显著优于”等统计性表述。")

    add_heading(doc, "4.4 视觉比较", 2)
    add_text(doc, "定量指标需要与局部可视化共同解释。建议从三套数据中分别选择包含斜向道路或跑道、重复屋顶/停车位、多尺度建筑群和密集小目标的样本，统一展示LR、Bicubic、SwinIR、最强Mamba对比、EBSFFormer与HR。放大框应固定位置和倍率，并在图注中说明场景类别。视觉分析重点观察边缘连续性、规则纹理错位、伪影与过度锐化，而不是仅使用“更清晰”等主观描述。")
    add_figure_placeholder(doc, "图4 AID、DIOR和DOTA上的视觉对比（待从统一评估输出制作）", [
        "图形占位：每个数据集至少2个代表性样本",
        "列：LR / Bicubic / SwinIR / 最强Mamba对比 / EBSFFormer / HR",
        "行：方向边缘、重复结构、多尺度建筑、密集小目标",
        "要求：相同裁剪框、相同显示范围，不额外锐化"
    ], 6.0)

    add_heading(doc, "4.5 消融实验", 2)
    add_heading(doc, "4.5.1 主因果链", 3)
    add_text(doc, "主消融围绕“基础空间—频率价值—专家行为指导价值—异构专家价值—路由简化选择”组织，避免把所有历史探索都塞入正文。表5中的最终模型结果已由作者确认；其余行仅在具有统一训练/评估协议与原始输出后填写。历史日志可用于定位实验，但不同checkpoint下分别出现的PSNR或SSIM最大值不能直接拼成一行。")
    add_caption(doc, "表5 EBSFFormer主消融设计（AID ×4；黄色单元为待补证据）")
    rows = [
        ["A  SwinIR", "—", "—", "—", "31.1593", "0.8226"],
        ["B  +SFB", "同质", "无行为指导", "—", "待统一重测", "待统一重测"],
        ["C  +EB-SFCB", "同质", "π+ρ+组残差", "GCR", "待归档", "待归档"],
        ["D  EBSFFormer", "异构三专家", "π+ρ+组残差", "GCR", "31.2638", "0.8252"],
        ["E  +CPR", "异构三专家", "π+ρ+组残差", "GCR+进度", "待归档（负消融）", "待归档（负消融）"],
    ]
    note_cells = {(1, 4), (1, 5), (2, 4), (2, 5), (4, 4), (4, 5)}
    add_three_line_table(doc, ["模型", "专家", "组尾指导", "路由", "PSNR↑", "SSIM↑"], rows,
                         widths_cm=[2.9, 2.4, 2.5, 2.2, 2.3, 2.3],
                         bold_cells={(3, 4), (3, 5)}, note_cells=note_cells, font_size=7.8)
    add_text(doc, "A→B用于验证基础空间—频率组尾的价值；B→C用于验证专家行为和组残差对空间—频率分支的指导；C→D隔离职责分化异构专家的贡献；D→E检验加入恢复进度是否必要。作者已确认CPR没有贡献，因此最终模型保留更简单的GCR，但正式稿仍应提供同协议数值，或将该结论降为设计选择而非定量因果结论。")

    add_heading(doc, "4.5.2 专家行为指导成分", 3)
    add_text(doc, "为判断性能来自路由选择还是响应修正，应比较仅使用π、仅使用ρ、联合π+ρ以及切断指导梯度四种设置。表6给出预注册式表格结构。配置文件的存在并不等价于实验结论；在日志归档前不填写数值。")
    add_caption(doc, "表6 专家行为指导成分消融（AID ×4，待完成统一归档）")
    rows = [
        ["Gate-only", "✓", "", "", "待补", "待补"],
        ["Contribution-only", "", "✓", "", "待补", "待补"],
        ["Full-detach", "✓", "✓", "✓", "待补", "待补"],
        ["Full", "✓", "✓", "", "待补", "待补"],
    ]
    add_three_line_table(doc, ["设置", "路由π", "贡献ρ", "Detach", "PSNR↑", "SSIM↑"], rows,
                         widths_cm=[4.0, 2.2, 2.2, 2.2, 2.6, 2.6],
                         note_cells={(i, j) for i in range(4) for j in (4, 5)}, font_size=8.6)

    add_heading(doc, "4.5.3 专家职责与Router", 3)
    add_text(doc, "异构专家消融应至少包括：将三类专家替换为同构多尺度卷积；分别移除DDE、LRCE或MSSE；将GCR替换为均匀权重；以及增加被否定的CPR。若训练预算有限，优先保证“同构专家→RDEM”和“GCR→均匀权重”两项，因为它们直接对应论文两条机制中的第一条和内容适应性来源。移除单专家可作为补充材料。")
    add_author_note(doc, "当前不准备多随机种子训练。消融表必须统一seed=10、420k训练、checkpoint选择与测试脚本；正文只报告单次结果及绝对差值，不写标准差、显著性或稳定性。")

    add_heading(doc, "4.6 机制分析", 2)
    add_text(doc, "为了验证“专家确实分工”而不仅是名称不同，建议对AID、DIOR和DOTA样本统计三类专家的平均π与ρ，并按场景或局部结构分组展示。若DDE在方向边缘区域具有更高贡献、LRCE在重复大区域上响应更集中、MSSE对尺度变化场景更敏感，则可为职责分化提供直接证据。仅展示Router权重不足以证明专家实际贡献，因此π与ρ应成对可视化。")
    add_text(doc, "为了验证专家行为真正影响空间—频率融合，可展示六个空间增益与六个频率增益随样本的变化，并计算它们与GEBD各维度的相关性。还可选择同一场景中的平滑区域、边缘区域和密集纹理区域，对比行为指导开启与关闭时的频谱误差。如果这些分析尚未完成，正文应把它们列为待验证假设，而不是提前写成事实。")
    add_figure_placeholder(doc, "图5 专家行为与空间—频率增益可视化设计（待生成）", [
        "左：按场景/结构类型统计 π 与 ρ（均值＋分布）",
        "中：六组 spatial gains 与 frequency gains 热图",
        "右：指导开启/关闭的频谱误差及局部重建差异",
        "注意：不以单张挑选样本替代总体统计"
    ], 5.4)

    add_heading(doc, "4.7 参数量与效率", 2)
    add_text(doc, "表7给出当前可核验的参数量。EBSFFormer相对同质专家行为指导版本增加15,420个参数；含CPR的历史版本则增加到14.9416 M。由于预备延迟与显存结果尚未连同原始JSON归档，且现有FLOPs工具漏计自定义模块和FFT成本，本稿不把这些预备数字作为正式实验结论。")
    add_caption(doc, "表7 参数量与正式效率统计边界")
    rows = [
        ["SwinIR（本实验配置）", "待统一统计", "待测", "待测", "基线"],
        ["同质专家 + EB-SFCB", "14.7851 M", "待重测", "待重测", "参数已核验"],
        ["EBSFFormer", "14.8005 M", "待重测", "待重测", "+0.104%"],
        ["EBSFFormer + CPR", "14.9416 M", "待重测", "待重测", "负消融"],
    ]
    add_three_line_table(doc, ["模型", "参数量", "延迟", "峰值显存", "说明"], rows,
                         widths_cm=[4.4, 2.8, 2.8, 2.8, 3.2],
                         note_cells={(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 2), (2, 3), (3, 2), (3, 3)},
                         bold_cells={(2, 1)}, font_size=8.5)

    add_heading(doc, "4.8 讨论与局限", 2)
    add_text(doc, "现有结果支持两个较为克制的判断。第一，EBSFFormer在AID及两个跨数据集测试集上取得更高PSNR和SSIM，且相对SwinIR的PSNR增益在DIOR和DOTA上不低于AID，说明该结构并未只适配训练集的单一分布。第二，LPIPS并非全面领先，提示像素/结构保真与感知距离仍存在差异。后续可研究在不破坏PSNR/SSIM的前提下加入更合适的感知或频率约束。")
    add_text(doc, "本研究仍有四点局限：其一，当前只进行一次正式训练，不能评估随机种子波动；其二，跨数据集结果尚需补齐配置、checkpoint和原始评估输出的统一归档；其三，专家分工与行为—增益关联仍需统计可视化，而不能只由结构设计推断；其四，本文只评估超分辨率重建，未进行目标检测或分割实验，因此不主张提升下游识别性能。")


def add_conclusion(doc):
    add_heading(doc, "5 结论", 1)
    add_text(doc, "本文提出EBSFFormer，一种面向遥感图像超分辨率的异构专家行为引导空间—频率协同Transformer。针对多专家功能易重叠的问题，RDEM以方向细节、低秩上下文和多尺度结构三类异构算子建立职责分工，并使用轻量GCR进行稠密内容路由。针对空间—频率模块与前序专家缺少交互的问题，本文把路由偏好和响应感知贡献聚合为GEBD，再由EBGC调节EB-SFCB的空间与频率通道组，从而形成从专家建模到高频恢复的显式信息链。")
    add_text(doc, "在AID训练、AID/DIOR/DOTA测试的×4设置下，作者提供的单次结果显示，EBSFFormer在三套数据上分别获得31.2638/0.8252、31.1957/0.8230和34.4098/0.8649的PSNR/SSIM，并以14.8005 M参数实现。结果同时表明，LPIPS并未在所有数据集上达到最优。因此，当前证据更适合支持“专家行为指导有助于提高像素和结构保真”这一结论，而非“感知质量全面领先”。后续工作将围绕统一证据归档、专家分工统计、完整效率测量以及感知质量改进展开。")


def add_references(doc):
    add_heading(doc, "References", 1)
    refs = [
        "[1] Z. Wang, J. Chen, and S. C. H. Hoi, “Deep Learning for Image Super-Resolution: A Survey,” IEEE Trans. Pattern Anal. Mach. Intell., vol. 43, no. 10, pp. 3365–3387, 2021, doi: 10.1109/TPAMI.2020.2982166.",
        "[2] M. R. U. Hoque, R. Burks, C. Kwan, and J. Li, “Deep Learning for Remote Sensing Image Super-Resolution,” in Proc. IEEE UEMCON, 2019, pp. 286–292, doi: 10.1109/UEMCON47517.2019.8993047.",
        "[3] C. Dong, C. C. Loy, K. He, and X. Tang, “Image Super-Resolution Using Deep Convolutional Networks,” IEEE Trans. Pattern Anal. Mach. Intell., vol. 38, no. 2, pp. 295–307, 2016, doi: 10.1109/TPAMI.2015.2439281.",
        "[4] J. Kim, J. K. Lee, and K. M. Lee, “Accurate Image Super-Resolution Using Very Deep Convolutional Networks,” in Proc. IEEE CVPR, 2016, pp. 1646–1654, doi: 10.1109/CVPR.2016.182.",
        "[5] B. Lim, S. Son, H. Kim, S. Nah, and K. M. Lee, “Enhanced Deep Residual Networks for Single Image Super-Resolution,” in Proc. IEEE CVPRW, 2017, pp. 1132–1140, doi: 10.1109/CVPRW.2017.151.",
        "[6] Y. Zhang, Y. Tian, Y. Kong, B. Zhong, and Y. Fu, “Residual Dense Network for Image Super-Resolution,” in Proc. IEEE/CVF CVPR, 2018, pp. 2472–2481, doi: 10.1109/CVPR.2018.00262.",
        "[7] A. Vaswani et al., “Attention Is All You Need,” in Advances in Neural Information Processing Systems, 2017. https://arxiv.org/abs/1706.03762.",
        "[8] Z. Liu et al., “Swin Transformer: Hierarchical Vision Transformer Using Shifted Windows,” in Proc. IEEE/CVF ICCV, 2021, pp. 9992–10002, doi: 10.1109/ICCV48922.2021.00986.",
        "[9] J. Liang, J. Cao, G. Sun, K. Zhang, L. Van Gool, and R. Timofte, “SwinIR: Image Restoration Using Swin Transformer,” in Proc. IEEE/CVF ICCVW, 2021, pp. 1833–1844, doi: 10.1109/ICCVW54120.2021.00210.",
        "[10] X. Chen, X. Wang, J. Zhou, Y. Qiao, and C. Dong, “Activating More Pixels in Image Super-Resolution Transformer,” in Proc. IEEE/CVF CVPR, 2023, pp. 22367–22377, doi: 10.1109/CVPR52729.2023.02142.",
        "[11] Y. Zhou, Z. Li, C.-L. Guo, S. Bai, M.-M. Cheng, and Q. Hou, “SRFormer: Permuted Self-Attention for Single Image Super-Resolution,” in Proc. IEEE/CVF ICCV, 2023, pp. 12734–12745, doi: 10.1109/ICCV51070.2023.01174.",
        "[12] Z. Chen, Y. Zhang, J. Gu, L. Kong, and X. Yang, “Recursive Generalization Transformer for Image Super-Resolution,” arXiv:2303.06373, 2023. https://arxiv.org/abs/2303.06373.",
        "[13] N. Shazeer et al., “Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer,” in Proc. ICLR, 2017. https://openreview.net/forum?id=B1ckMDqlg.",
        "[14] W. Fedus, B. Zoph, and N. Shazeer, “Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity,” J. Mach. Learn. Res., vol. 23, no. 120, pp. 1–39, 2022. https://www.jmlr.org/papers/v23/21-0998.html.",
        "[15] B. Yang, G. Bender, Q. V. Le, and J. Ngiam, “CondConv: Conditionally Parameterized Convolutions for Efficient Inference,” in Advances in Neural Information Processing Systems, vol. 32, 2019. https://papers.nips.cc/paper/8412-condconv-conditionally-parameterized-convolutions-for-efficient-inference.",
        "[16] Z. Qin, P. Zhang, F. Wu, and X. Li, “FcaNet: Frequency Channel Attention Networks,” in Proc. IEEE/CVF ICCV, 2021, pp. 763–772, doi: 10.1109/ICCV48922.2021.00082.",
        "[17] L. Jiang, B. Dai, W. Wu, and C. C. Loy, “Focal Frequency Loss for Image Reconstruction and Synthesis,” in Proc. IEEE/CVF ICCV, 2021, pp. 13899–13909, doi: 10.1109/ICCV48922.2021.01366.",
        "[18] L. Kong, J. Dong, J. Ge, M. Li, and J. Pan, “Efficient Frequency Domain-Based Transformers for High-Quality Image Deblurring,” in Proc. IEEE/CVF CVPR, 2023, pp. 5886–5895, doi: 10.1109/CVPR52729.2023.00570.",
        "[19] S. G. Mallat, “A Theory for Multiresolution Signal Decomposition: The Wavelet Representation,” IEEE Trans. Pattern Anal. Mach. Intell., vol. 11, no. 7, pp. 674–693, 1989, doi: 10.1109/34.192463.",
        "[20] X. Yan, J. Chen, Q. Xu, and W. Li, “Mitigating Texture Bias: A Remote Sensing Super-Resolution Method Focusing on High-Frequency Texture Reconstruction,” IEEE Trans. Geosci. Remote Sens., vol. 63, pp. 1–18, 2025, doi: 10.1109/TGRS.2025.3547903.",
        "[21] S. Zhang, Q. Yuan, J. Li, J. Sun, and X. Zhang, “Scene-Adaptive Remote Sensing Image Super-Resolution Using a Multiscale Attention Network,” IEEE Trans. Geosci. Remote Sens., vol. 58, no. 7, pp. 4764–4779, 2020, doi: 10.1109/TGRS.2020.2966805.",
        "[22] Y. Xiao, Q. Yuan, K. Jiang, Y. Chen, Q. Zhang, and C.-W. Lin, “Frequency-Assisted Mamba for Remote Sensing Image Super-Resolution,” IEEE Trans. Multimedia, vol. 27, pp. 1783–1796, 2025, doi: 10.1109/TMM.2024.3521798.",
        "[23] W. Shi et al., “Real-Time Single Image and Video Super-Resolution Using an Efficient Sub-Pixel Convolutional Neural Network,” in Proc. IEEE CVPR, 2016, pp. 1874–1883, doi: 10.1109/CVPR.2016.207.",
        "[24] G.-S. Xia et al., “AID: A Benchmark Data Set for Performance Evaluation of Aerial Scene Classification,” IEEE Trans. Geosci. Remote Sens., vol. 55, no. 7, pp. 3965–3981, 2017, doi: 10.1109/TGRS.2017.2685945.",
        "[25] K. Li, G. Wan, G. Cheng, L. Meng, and J. Han, “Object Detection in Optical Remote Sensing Images: A Survey and a New Benchmark,” ISPRS J. Photogramm. Remote Sens., vol. 159, pp. 296–307, 2020, doi: 10.1016/j.isprsjprs.2019.11.023.",
        "[26] G.-S. Xia et al., “DOTA: A Large-Scale Dataset for Object Detection in Aerial Images,” in Proc. IEEE/CVF CVPR, 2018, pp. 3974–3983, doi: 10.1109/CVPR.2018.00418.",
        "[27] Z. Wang, A. C. Bovik, H. R. Sheikh, and E. P. Simoncelli, “Image Quality Assessment: From Error Visibility to Structural Similarity,” IEEE Trans. Image Process., vol. 13, no. 4, pp. 600–612, 2004, doi: 10.1109/TIP.2003.819861.",
        "[28] R. Zhang, P. Isola, A. A. Efros, E. Shechtman, and O. Wang, “The Unreasonable Effectiveness of Deep Features as a Perceptual Metric,” in Proc. IEEE/CVF CVPR, 2018, pp. 586–595, doi: 10.1109/CVPR.2018.00068.",
        "[29] A. Paszke et al., “PyTorch: An Imperative Style, High-Performance Deep Learning Library,” in Advances in Neural Information Processing Systems, vol. 32, 2019. https://arxiv.org/abs/1912.01703.",
        "[30] X. Wang, L. Xie, K. Yu, K. C. K. Chan, C. C. Loy, and C. Dong, “BasicSR: Open Source Image and Video Restoration Toolbox,” ver. 1.3.5, 2022. https://github.com/XPixelGroup/BasicSR.",
        "[31] H. Guo, J. Li, T. Dai, Z. Ouyang, X. Ren, and S.-T. Xia, “MambaIR: A Simple Baseline for Image Restoration with State-Space Model,” in Computer Vision—ECCV 2024, pp. 222–241, doi: 10.1007/978-3-031-72649-1_13.",
        "[32] B. Li, H. Zhao, W. Wang, P. Hu, Y. Gou, and X. Peng, “MaIR: A Locality- and Continuity-Preserving Mamba for Image Restoration,” in Proc. IEEE/CVF CVPR, 2025, pp. 7491–7501, doi: 10.1109/CVPR52734.2025.00702.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.first_line_indent = Cm(-0.55)
        p.paragraph_format.left_indent = Cm(0.55)
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(ref)
        set_run_font(r, size=8.5)


def add_author_checklist(doc):
    doc.add_page_break()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("附：初稿核验清单（投稿前整页删除）")
    set_run_font(r, east_asia="微软雅黑", size=15, bold=True, color="C00000")
    add_text(doc, "本页不是论文正文，用于防止初稿中的作者确认值、历史日志值和待补实验在后续修改中混淆。完成一项后，应把对应证据路径写入论文分支的结果索引，并删除正文中的黄色核验框。", indent=False)
    items = [
        "最终身份链：确认31.2638/0.8252对应EBSFFormer最终GCR配置，而非仅MG-SFB历史checkpoint；归档commit、YAML、训练日志、checkpoint哈希与AID评估输出。",
        "跨数据集证据：归档DIOR 31.1957/0.8230/0.3022和DOTA 34.4098/0.8649/0.2592的测试清单、配置、checkpoint及原始输出。",
        "退化与指标：确认Bicubic实现、RGB/Y通道、边界裁剪、PSNR/SSIM数据范围、LPIPS网络与版本。",
        "对比公平性：逐项记录VDSR、EDSR、RDN、SwinIR、RGT、FAT、MambaIR、MaIR、DFM-Mamba的代码来源、commit、训练方式和权重来源；补齐RGT、FAT、DFM-Mamba正式引用。",
        "主消融：按同一seed=10、420k、checkpoint规则补齐SFB、同质专家EB-SFCB、最终RDEM以及CPR负消融的配对结果。",
        "内部消融：补齐Gate-only、Contribution-only、Full-detach和Full结果；没有结果则从正文删除表6及相关因果表述。",
        "机制图：输出π/ρ分布、空间/频率增益、频谱误差和统一视觉样本；避免只挑单一有利样本。",
        "效率：统一硬件重测参数、延迟、吞吐、峰值显存；归档原始JSON。FLOPs必须覆盖自定义模块和FFT，否则不报告。",
        "引用与出处：核验基础SFB及此前EFMSR工程/论文的正式出处，在相关工作与实现部分透明说明；不得把沿用骨干或基础双分支写为原创。",
        "投稿清理：补作者、单位、基金、通讯作者；按目标IEEE期刊模板调整；删除所有黄色核验框、占位图和本页。",
    ]
    for i, item in enumerate(items, 1):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.8)
        p.paragraph_format.first_line_indent = Cm(-0.7)
        p.paragraph_format.line_spacing = 1.35
        p.paragraph_format.space_after = Pt(5)
        r = p.add_run(f"□ {i}. {item}")
        set_run_font(r, size=10.5)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    doc = Document()
    configure_document(doc)
    add_title_block(doc)
    add_introduction(doc)
    add_related_work(doc)
    add_method(doc)
    add_experiments(doc)
    add_conclusion(doc)
    add_references(doc)
    add_author_checklist(doc)
    doc.core_properties.title = "EBSFFormer中文论文初稿v0.1"
    doc.core_properties.subject = "遥感图像超分辨率；异构专家行为引导空间—频率协同"
    doc.core_properties.comments = "中文初稿；含投稿前核验项和图表占位"
    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
