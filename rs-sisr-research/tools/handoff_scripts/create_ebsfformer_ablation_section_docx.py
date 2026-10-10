from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


WORKSPACE = Path(r"C:\Users\64867\Documents\rs_work")
PAPER_ROOT = Path(
    r"C:\Users\64867\Documents\GitHub\RS-wrok\research"
    r"\EFMSR-paper-staging-20260808-worktrees"
    r"\20260807-165101-paper-writing-evidence-hmepa-eg-sfb"
)
MODEL_FACTS = PAPER_ROOT / "docs" / "paper-preparation" / "model-facts.md"
OUTPUT = WORKSPACE / "EBSFFormer-消融实验表格与说明-结构稿.docx"

DOC_SKILL = Path(
    r"C:\Users\64867\.codex\plugins\cache\openai-primary-runtime"
    r"\documents\26.813.12317\skills\documents"
)
sys.path.insert(0, str(DOC_SKILL / "scripts"))
from table_geometry import apply_table_geometry, column_widths_from_weights  # noqa: E402


# compact_reference_guide, with named overrides for an academic manuscript:
# landscape-wide pages, Times New Roman/SimSun, and black-and-white three-line tables.
TABLE_WIDTH_DXA = 14280
TABLE_INDENT_DXA = 120
CELL_MARGINS_DXA = {"top": 80, "bottom": 80, "start": 120, "end": 120}
BLACK = "000000"
MUTED = "555555"
HEADING = "1F4D78"
CHECK = "✓"
CROSS = "×"
PENDING_METRIC = "--"
PENDING_PARAM = "待统计"


def parse_verified_params() -> dict[str, str]:
    text = MODEL_FACTS.read_text(encoding="utf-8")
    patterns = {
        "hoem_ebsfcb": r"\|\s*已验证 MG-SFB\s*\|[^\d]*(\d[\d,]+)",
        "ebsfformer": r"\|\s*最终异构专家 \+ EG-SFB\s*\|[^\d]*(\d[\d,]+)",
        "cpr": r"\|\s*被否定的恢复进度 Router 版本\s*\|[^\d]*(\d[\d,]+)",
    }
    values: dict[str, str] = {}
    for key, pattern in patterns.items():
        match = re.search(pattern, text)
        if not match:
            raise RuntimeError(f"Cannot locate parameter count for {key}")
        count = int(match.group(1).replace(",", ""))
        values[key] = f"{count / 1_000_000:.4f} M"
    return values


def set_run_font(
    run,
    *,
    size: float,
    bold: bool = False,
    italic: bool = False,
    color: str = BLACK,
    symbol: bool = False,
) -> None:
    ascii_font = "Segoe UI Symbol" if symbol else "Times New Roman"
    east_asia_font = "Segoe UI Symbol" if symbol else "SimSun"
    run.font.name = ascii_font
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    rfonts.set(qn("w:ascii"), ascii_font)
    rfonts.set(qn("w:hAnsi"), ascii_font)
    rfonts.set(qn("w:eastAsia"), east_asia_font)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = RGBColor.from_string(color)


def set_cell_text(
    cell,
    text: str,
    *,
    size: float = 8.2,
    bold: bool = False,
    align=WD_ALIGN_PARAGRAPH.CENTER,
) -> None:
    cell.text = ""
    paragraph = cell.paragraphs[0]
    paragraph.alignment = align
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.line_spacing = 1.0
    run = paragraph.add_run(text)
    set_run_font(
        run,
        size=size,
        bold=bold,
        symbol=text in {CHECK, CROSS},
    )
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def clear_cell_borders(cell) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for child in list(borders):
        borders.remove(child)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "nil")
        borders.append(el)


def set_cell_border(cell, edge: str, *, size: int = 8, color: str = BLACK) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    tag = qn(f"w:{edge}")
    old = borders.find(tag)
    if old is not None:
        borders.remove(old)
    el = OxmlElement(f"w:{edge}")
    el.set(qn("w:val"), "single")
    el.set(qn("w:sz"), str(size))
    el.set(qn("w:space"), "0")
    el.set(qn("w:color"), color)
    borders.append(el)


def mark_repeat_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    tr_pr.append(header)


def prevent_row_split(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    cant_split = OxmlElement("w:cantSplit")
    cant_split.set(qn("w:val"), "true")
    tr_pr.append(cant_split)


def add_caption(doc: Document, number: int, title: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r1 = p.add_run(f"表 {number}  ")
    set_run_font(r1, size=9.5, bold=True)
    r2 = p.add_run(title)
    set_run_font(r2, size=9.5)


def add_body_paragraph(doc: Document, text: str, *, after: float = 6) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Pt(22)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = 1.25
    run = p.add_run(text)
    set_run_font(run, size=10.5)


def add_table_note(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(7)
    p.paragraph_format.line_spacing = 1.08
    r1 = p.add_run("注：")
    set_run_font(r1, size=8.2, bold=True)
    r2 = p.add_run(text)
    set_run_font(r2, size=8.2, color=MUTED)


def add_section_heading(
    doc: Document,
    text: str,
    *,
    level: int = 2,
    page_break_before: bool = False,
) -> None:
    p = doc.add_paragraph(style=f"Heading {level}")
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.page_break_before = page_break_before
    run = p.add_run(text)
    set_run_font(run, size=13 if level == 2 else 11.5, bold=True, color=HEADING)


def add_ablation_table(
    doc: Document,
    *,
    number: int,
    title: str,
    left_headers: list[str],
    rows: list[list[str]],
    weights: list[float],
    full_row_indices: set[int],
) -> None:
    add_caption(doc, number, title)
    left_count = len(left_headers)
    metric_headers = ["AID ×4", "DIOR ×4", "DOTA ×4"]
    total_cols = left_count + 2 * len(metric_headers)
    if any(len(row) != total_cols for row in rows):
        raise ValueError(f"Table {number} row width mismatch")
    if len(weights) != total_cols:
        raise ValueError(f"Table {number} weight width mismatch")

    table = doc.add_table(rows=2 + len(rows), cols=total_cols)
    table.autofit = False
    widths = column_widths_from_weights(weights, TABLE_WIDTH_DXA)
    apply_table_geometry(
        table,
        widths,
        table_width_dxa=TABLE_WIDTH_DXA,
        indent_dxa=TABLE_INDENT_DXA,
        cell_margins_dxa=CELL_MARGINS_DXA,
    )

    for row in table.rows:
        prevent_row_split(row)
        for cell in row.cells:
            clear_cell_borders(cell)

    # Merge and populate the two-level header.
    for col, label in enumerate(left_headers):
        merged = table.cell(0, col).merge(table.cell(1, col))
        set_cell_text(merged, label, size=8.0, bold=True)

    metric_start = left_count
    for index, dataset in enumerate(metric_headers):
        start = metric_start + index * 2
        merged = table.cell(0, start).merge(table.cell(0, start + 1))
        set_cell_text(merged, dataset, size=8.2, bold=True)
        set_cell_border(merged, "bottom", size=6)
        set_cell_text(table.cell(1, start), "PSNR", size=7.9, bold=True)
        set_cell_text(table.cell(1, start + 1), "SSIM", size=7.9, bold=True)

    # Three-line-table rules.
    for cell in table.rows[0].cells:
        set_cell_border(cell, "top", size=10)
    for cell in table.rows[1].cells:
        set_cell_border(cell, "bottom", size=8)
    for cell in table.rows[-1].cells:
        set_cell_border(cell, "bottom", size=10)
    mark_repeat_header(table.rows[0])
    mark_repeat_header(table.rows[1])

    for row_index, values in enumerate(rows):
        word_row = table.rows[row_index + 2]
        is_full = row_index in full_row_indices
        for col, value in enumerate(values):
            align = WD_ALIGN_PARAGRAPH.LEFT if col == 0 else WD_ALIGN_PARAGRAPH.CENTER
            set_cell_text(
                word_row.cells[col],
                value,
                size=8.0,
                bold=is_full,
                align=align,
            )


def metric_placeholders() -> list[str]:
    return [PENDING_METRIC] * 6


def build_document() -> Document:
    params = parse_verified_params()
    doc = Document()
    section = doc.sections[0]
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width = Inches(11)
    section.page_height = Inches(8.5)
    section.top_margin = Inches(0.58)
    section.bottom_margin = Inches(0.55)
    section.left_margin = Inches(0.50)
    section.right_margin = Inches(0.50)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "SimSun")
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.25

    for level, size, before, after in [(1, 16, 0, 8), (2, 13, 12, 6), (3, 11.5, 9, 4)]:
        style = doc.styles[f"Heading {level}"]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
        style._element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string(HEADING)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)

    title = doc.add_paragraph(style="Heading 1")
    title.paragraph_format.space_before = Pt(0)
    title.paragraph_format.space_after = Pt(6)
    title_run = title.add_run("4.X 消融实验（表格结构稿）")
    set_run_font(title_run, size=16, bold=True, color=HEADING)

    add_body_paragraph(
        doc,
        "本节用于组织EBSFFormer的消融实验。表格先固定比较关系和填写口径，数值分析将在统一训练、测试和复杂度统计完成后补写。所有内部消融均应采用正式AID ×4训练协议，并在AID、DIOR和DOTA上使用同一检查点选择规则与评估脚本。表中✓表示启用相应结构，×表示不启用，--表示等待统一结果填写；占位项不得用不同训练进度或不同评估器的结果混合替代。",
    )

    add_section_heading(doc, "4.X.1 整体结构消融", level=2)
    add_body_paragraph(
        doc,
        "整体消融按照“同质专家基线—静态空间频率分支—专家行为指导—异构专家替换—CPR扩展”的顺序组织。SwinIR只作为外部骨干参照，不把SwinIR到后续版本的差值解释为某一个模块的独立贡献。内部比较重点为B→C、C→D、D→E和E→F。",
    )
    overall_rows = [
        ["A  SwinIR", CROSS, CROSS, CROSS, CROSS, CROSS, "待统一统计", *metric_placeholders()],
        ["B  HoEM基线", CHECK, CROSS, CROSS, CROSS, CROSS, PENDING_PARAM, *metric_placeholders()],
        ["C  HoEM + SFB", CHECK, CROSS, CHECK, CROSS, CROSS, PENDING_PARAM, *metric_placeholders()],
        [
            "D  HoEM + EB-SFCB",
            CHECK,
            CROSS,
            CHECK,
            CHECK,
            CROSS,
            params["hoem_ebsfcb"],
            *metric_placeholders(),
        ],
        [
            "E  EBSFFormer",
            CROSS,
            CHECK,
            CHECK,
            CHECK,
            CROSS,
            params["ebsfformer"],
            *metric_placeholders(),
        ],
        [
            "F  EBSFFormer + CPR",
            CROSS,
            CHECK,
            CHECK,
            CHECK,
            CHECK,
            params["cpr"],
            *metric_placeholders(),
        ],
    ]
    add_ablation_table(
        doc,
        number=1,
        title="EBSFFormer整体结构消融",
        left_headers=["配置", "HoEM", "RDEM", "SFB", "EBG", "CPR", "Params"],
        rows=overall_rows,
        weights=[2.3, 0.62, 0.68, 0.58, 0.58, 0.58, 1.15, 1, 1, 1, 1, 1, 1],
        full_row_indices={4},
    )
    add_table_note(
        doc,
        "HoEM表示原同质多尺度专家混合器；RDEM表示职责分化专家混合器；SFB表示不接受专家行为指导的基础空间—频率双分支；EBG表示由GEBD和EBGC构成的专家行为指导；CPR表示内容—恢复进度路由。B至F构成受控内部版本链，A仅用于给出SwinIR基线。",
    )

    add_section_heading(
        doc,
        "4.X.2 RDEM专家组成消融",
        level=2,
        page_break_before=True,
    )
    add_body_paragraph(
        doc,
        "该表采用留一专家消融，分别移除方向细节专家、低秩上下文专家和多尺度结构专家。其余骨干、内容路由、行为指导和空间—频率分支保持不变。每个双专家版本应调整Router输出维度并重新训练，不能仅在完整模型推理时把某一路权重置零。",
    )
    expert_rows = [
        ["w/o DDE", CROSS, CHECK, CHECK, CHECK, PENDING_PARAM, *metric_placeholders()],
        ["w/o LRCE", CHECK, CROSS, CHECK, CHECK, PENDING_PARAM, *metric_placeholders()],
        ["w/o MSSE", CHECK, CHECK, CROSS, CHECK, PENDING_PARAM, *metric_placeholders()],
        ["完整RDEM", CHECK, CHECK, CHECK, CHECK, params["ebsfformer"], *metric_placeholders()],
    ]
    add_ablation_table(
        doc,
        number=2,
        title="RDEM三类异构专家的组成消融",
        left_headers=["配置", "DDE", "LRCE", "MSSE", "GCR", "Params"],
        rows=expert_rows,
        weights=[2.0, 0.72, 0.78, 0.78, 0.72, 1.15, 1, 1, 1, 1, 1, 1],
        full_row_indices={3},
    )
    add_table_note(
        doc,
        "DDE、LRCE和MSSE分别表示方向细节专家、低秩上下文专家和多尺度结构专家；GCR表示全局内容路由器。该表用于比较三种结构职责的边际贡献，不据此预设某一专家必须在所有数据集上产生相同幅度的提升。",
    )

    add_section_heading(doc, "4.X.3 GEBD构成消融", level=2)
    add_body_paragraph(
        doc,
        "GEBD由路由偏好π、响应能量修正后的有效贡献ρ，以及组内层级统计构成。表3分别比较单一行为信号、去除标准差统计和切断指导梯度。所有配置保留完整RDEM、组残差输入、EBGC和EB-SFCB主体。",
    )
    gebd_rows = [
        ["仅π", CHECK, CROSS, CHECK, CHECK, CHECK, PENDING_PARAM, *metric_placeholders()],
        ["仅ρ", CROSS, CHECK, CHECK, CHECK, CHECK, PENDING_PARAM, *metric_placeholders()],
        ["π + ρ，均值聚合", CHECK, CHECK, CHECK, CROSS, CHECK, PENDING_PARAM, *metric_placeholders()],
        ["π + ρ，Detach", CHECK, CHECK, CHECK, CHECK, CROSS, PENDING_PARAM, *metric_placeholders()],
        ["完整GEBD", CHECK, CHECK, CHECK, CHECK, CHECK, params["ebsfformer"], *metric_placeholders()],
    ]
    add_ablation_table(
        doc,
        number=3,
        title="专家行为描述符GEBD的构成消融",
        left_headers=["配置", "π", "ρ", "Mean", "Std", "Grad.", "Params"],
        rows=gebd_rows,
        weights=[2.25, 0.55, 0.55, 0.70, 0.65, 0.72, 1.15, 1, 1, 1, 1, 1, 1],
        full_row_indices={4},
    )
    add_table_note(
        doc,
        "Mean和Std表示在组内层维度上的均值与总体标准差统计；Grad.表示是否允许来自EB-SFCB指导支路的梯度回传。π-only、ρ-only和Detach配置已有对应实验入口；均值聚合版本需在正式实验前补充匹配配置。",
    )

    add_section_heading(
        doc,
        "4.X.4 EB-SFCB指导来源消融",
        level=2,
        page_break_before=True,
    )
    add_body_paragraph(
        doc,
        "EB-SFCB同时使用组级专家行为和组残差内容生成空间、频率通道组增益。表4保持空间分支与频率分支始终开启，只改变EBGC接收的指导来源，从而避免把基础双分支的作用与行为指导机制混为一谈。",
    )
    guidance_rows = [
        ["静态SFB", CROSS, CROSS, CROSS, CHECK, CHECK, PENDING_PARAM, *metric_placeholders()],
        ["仅GEBD指导", CHECK, CROSS, CHECK, CHECK, CHECK, PENDING_PARAM, *metric_placeholders()],
        ["仅组残差指导", CROSS, CHECK, CHECK, CHECK, CHECK, PENDING_PARAM, *metric_placeholders()],
        ["完整EB-SFCB", CHECK, CHECK, CHECK, CHECK, CHECK, params["ebsfformer"], *metric_placeholders()],
    ]
    add_ablation_table(
        doc,
        number=4,
        title="EB-SFCB中不同指导来源的消融",
        left_headers=["配置", "GEBD", "GR-GAP", "EBGC", "Spatial", "Frequency", "Params"],
        rows=guidance_rows,
        weights=[2.25, 0.72, 0.82, 0.72, 0.85, 0.95, 1.15, 1, 1, 1, 1, 1, 1],
        full_row_indices={3},
    )
    add_table_note(
        doc,
        "GR-GAP表示组残差的全局平均池化描述。静态SFB不使用EBGC，空间与频率分支按固定融合方式工作；其余版本仅改变EBGC的输入来源。该表不把SFB基础双分支宣称为本文原创。",
    )

    add_section_heading(doc, "4.X.5 路由策略与CPR负消融", level=2)
    add_body_paragraph(
        doc,
        "表5比较均匀稠密融合、GAP内容路由和加入恢复进度信息的CPR。三种设置均执行全部专家，不使用Top-k、稀疏分发或负载均衡损失。该表用于说明最终模型为何采用较简单的GCR，并将CPR作为负消融而非正式贡献。",
    )
    router_rows = [
        ["均匀稠密融合", CHECK, CROSS, CROSS, PENDING_PARAM, *metric_placeholders()],
        ["GCR", CROSS, CHECK, CROSS, params["ebsfformer"], *metric_placeholders()],
        ["GCR + CPR", CROSS, CHECK, CHECK, params["cpr"], *metric_placeholders()],
    ]
    add_ablation_table(
        doc,
        number=5,
        title="不同专家路由策略及CPR负消融",
        left_headers=["配置", "Uniform", "GCR", "CPR", "Params"],
        rows=router_rows,
        weights=[2.4, 0.85, 0.75, 0.75, 1.15, 1, 1, 1, 1, 1, 1],
        full_row_indices={1},
    )
    add_table_note(
        doc,
        "Uniform表示三个专家使用固定等权稠密融合；GCR表示仅依据输入内容产生Softmax权重；CPR在内容特征之外加入恢复进度信息。若均匀融合版本未完成匹配训练，应删除该行，而不能使用推理时强制等权的结果替代。",
    )

    add_section_heading(doc, "4.X.6 数据填写与后续分析顺序", level=2)
    add_body_paragraph(
        doc,
        "数据补齐后，分析顺序应与表格结构一致：先报告整体版本链，再解释三类专家、GEBD和EB-SFCB内部机制，最后讨论CPR负消融。正文优先使用PSNR和SSIM；若需要加入LPIPS，应对五张表采用同一指标列结构，不能只在有利的消融中选择性报告。参数量统一以M为单位，并由同一脚本重新生成。",
        after=0,
    )

    doc.core_properties.title = "EBSFFormer消融实验表格与说明"
    doc.core_properties.subject = "Ablation study section scaffold"
    doc.core_properties.author = ""
    doc.core_properties.last_modified_by = ""
    return doc


def main() -> None:
    doc = build_document()
    doc.save(OUTPUT)
    print(f"saved={OUTPUT}")


if __name__ == "__main__":
    main()
