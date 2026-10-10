from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(r"C:\Users\64867\Documents\rs_work")
COMPARATOR_CSV = ROOT / "SR-comparator-efficiency-table-20260813.csv"
EBSF_RUNS = [
    ROOT / "EBSFFormer-formal-efficiency-256-run1.json",
    ROOT / "EBSFFormer-formal-efficiency-256-run4.json",
]
OUTPUT = ROOT / "EBSFFormer-超分辨率模型效率对比表.docx"

DOC_SKILL = Path(
    r"C:\Users\64867\.codex\plugins\cache\openai-primary-runtime"
    r"\documents\26.812.11052\skills\documents"
)
sys.path.insert(0, str(DOC_SKILL / "scripts"))
from table_geometry import apply_table_geometry  # noqa: E402


# compact_reference_guide preset, with a named landscape-wide-table override.
INK = "172B4D"
ACCENT = "1F4D78"
HEADER_FILL = "1F4D78"  # academic_table_header override
PRESET_HEADER_FILL = "E8EEF5"
ROW_ALT = "F5F7FA"
OUR_ROW = "DDEBF7"
BORDER = "AAB4C3"
MUTED = "5B6573"

TABLE_WIDTH_DXA = 14280
TABLE_INDENT_DXA = 120
COL_WIDTHS_DXA = [1650, 1450, 1400, 1450, 2250, 1250, 1700, 3130]
CELL_MARGINS_DXA = {"top": 80, "bottom": 80, "start": 120, "end": 120}


def nearest_rank_p95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def load_rows() -> list[dict[str, float | str]]:
    display_names = {
        "EDSR": "EDSR-M",
        "RDN": "RDN-B",
        "SwinIR": "SwinIR",
        "RGT": "RGT",
        "FAT": "FAT",
    }
    rows: list[dict[str, float | str]] = []
    with COMPARATOR_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["Model"] not in display_names or row["Status"] != "measured":
                continue
            rows.append(
                {
                    "model": display_names[row["Model"]],
                    "params": float(row["Params_M"]),
                    "macs": float(row["MACs_G"]),
                    "flops": float(row["FLOPs_G"]),
                    "median": float(row["Latency_median_ms"]),
                    "p95": float(row["Latency_p95_ms"]),
                    "memory": float(row["Peak_memory_MiB"]),
                    "throughput": float(row["Throughput_image_s"]),
                    "adjusted": row["Model"] == "FAT",
                }
            )

    run_payloads = [json.loads(path.read_text(encoding="utf-8")) for path in EBSF_RUNS]
    first = run_payloads[0]["result"]
    intervals = [
        float(value)
        for payload in run_payloads
        for value in payload["result"]["efficiency"]["raw_intervals_ms"]
    ]
    total_images = sum(
        int(payload["result"]["protocol"]["batch_size"])
        * len(payload["result"]["efficiency"]["raw_intervals_ms"])
        for payload in run_payloads
    )
    rows.append(
        {
            "model": "EBSFFormer",
            "params": float(first["parameters"]["million"]),
            "macs": float(first["operations"]["adjusted_gmacs_equivalent"]),
            "flops": float(first["operations"]["adjusted_gflops"]),
            "median": statistics.median(intervals),
            "p95": nearest_rank_p95(intervals),
            "memory": float(first["efficiency"]["peak_memory_allocated_mib"]),
            "throughput": total_images / (sum(intervals) / 1000.0),
            "adjusted": True,
        }
    )
    assert [row["model"] for row in rows] == [
        "EDSR-M",
        "RDN-B",
        "SwinIR",
        "RGT",
        "FAT",
        "EBSFFormer",
    ]
    return rows


def set_run_font(
    run,
    *,
    size: float,
    bold: bool = False,
    color: str = "000000",
    italic: bool = False,
) -> None:
    run.font.name = "Calibri"
    run._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:ascii"), "Calibri")
    run._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = RGBColor.from_string(color)


def set_cell_fill(cell, color: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = tc_pr.find(qn("w:shd"))
    if shading is None:
        shading = OxmlElement("w:shd")
        tc_pr.append(shading)
    shading.set(qn("w:fill"), color)
    shading.set(qn("w:val"), "clear")


def set_cell_borders(cell, color: str = BORDER, size: int = 6) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_borders = tc_pr.find(qn("w:tcBorders"))
    if tc_borders is None:
        tc_borders = OxmlElement("w:tcBorders")
        tc_pr.append(tc_borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = qn(f"w:{edge}")
        element = tc_borders.find(tag)
        if element is None:
            element = OxmlElement(f"w:{edge}")
            tc_borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), str(size))
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), color)


def set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    tr_pr.append(header)


def set_keep_with_next(paragraph, value: bool = True) -> None:
    paragraph.paragraph_format.keep_with_next = value


def add_paragraph_run(
    paragraph,
    text: str,
    *,
    size: float,
    bold: bool = False,
    color: str = "000000",
    italic: bool = False,
) -> None:
    run = paragraph.add_run(text)
    set_run_font(run, size=size, bold=bold, color=color, italic=italic)


def format_cell(cell, *, header: bool = False, highlighted: bool = False) -> None:
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    set_cell_borders(cell)
    if header:
        set_cell_fill(cell, HEADER_FILL)
    elif highlighted:
        set_cell_fill(cell, OUR_ROW)
    for paragraph in cell.paragraphs:
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_before = Pt(0)
        paragraph.paragraph_format.space_after = Pt(0)
        paragraph.paragraph_format.line_spacing = 1.05
        for run in paragraph.runs:
            set_run_font(
                run,
                size=8.5 if header else 9.0,
                bold=header or highlighted,
                color="FFFFFF" if header else INK,
            )


def build_document(rows: list[dict[str, float | str]]) -> Document:
    doc = Document()
    section = doc.sections[0]
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width = Inches(11)
    section.page_height = Inches(8.5)
    section.top_margin = Inches(0.62)
    section.bottom_margin = Inches(0.58)
    section.left_margin = Inches(0.50)
    section.right_margin = Inches(0.50)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    # Preset-backed base style.
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    normal.font.size = Pt(11)
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.25

    # Plain academic caption/title; no decorative border.
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    title.paragraph_format.space_before = Pt(0)
    title.paragraph_format.space_after = Pt(3)
    set_keep_with_next(title)
    add_paragraph_run(
        title,
        "表 X  不同超分辨率模型的效率对比",
        size=13.5,
        bold=True,
        color=ACCENT,
    )

    protocol = doc.add_paragraph()
    protocol.alignment = WD_ALIGN_PARAGRAPH.LEFT
    protocol.paragraph_format.space_before = Pt(0)
    protocol.paragraph_format.space_after = Pt(8)
    protocol.paragraph_format.line_spacing = 1.0
    set_keep_with_next(protocol)
    add_paragraph_run(
        protocol,
        "统一协议：64×64 LR 输入，256×256 SR 输出（×4）；batch size = 1；FP32；NVIDIA GeForce RTX 4060 Laptop GPU。",
        size=9.2,
        color=MUTED,
    )

    headers = [
        "Model",
        "Params\n(M)",
        "MACs\n(G)",
        "FLOPs\n(G)",
        "Median latency\n(ms)",
        "P95\n(ms)",
        "Memory\n(MiB)",
        "Throughput\n(image/s)",
    ]
    table = doc.add_table(rows=1, cols=len(headers))
    table.autofit = False
    table.allow_autofit = False
    for index, text in enumerate(headers):
        cell = table.rows[0].cells[index]
        cell.text = text
        format_cell(cell, header=True)
    set_repeat_table_header(table.rows[0])

    for row_index, item in enumerate(rows, start=1):
        suffix = "*" if item["adjusted"] else ""
        values = [
            str(item["model"]),
            f"{float(item['params']):.4f}",
            f"{float(item['macs']):.4f}{suffix}",
            f"{float(item['flops']):.4f}{suffix}",
            f"{float(item['median']):.3f}",
            f"{float(item['p95']):.3f}",
            f"{float(item['memory']):.3f}",
            f"{float(item['throughput']):.3f}",
        ]
        cells = table.add_row().cells
        highlighted = item["model"] == "EBSFFormer"
        for column, text in enumerate(values):
            cells[column].text = text
            if row_index % 2 == 0 and not highlighted:
                set_cell_fill(cells[column], ROW_ALT)
            format_cell(cells[column], highlighted=highlighted)

    apply_table_geometry(
        table,
        COL_WIDTHS_DXA,
        table_width_dxa=TABLE_WIDTH_DXA,
        indent_dxa=TABLE_INDENT_DXA,
        cell_margins_dxa=CELL_MARGINS_DXA,
    )

    note = doc.add_paragraph()
    note.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    note.paragraph_format.space_before = Pt(4)
    note.paragraph_format.space_after = Pt(4)
    note.paragraph_format.line_spacing = 1.10
    add_paragraph_run(note, "注：", size=8.4, bold=True, color=INK)
    add_paragraph_run(
        note,
        "Params 由 fvcore 统计；MACs 由 ultralytics-thop 统计，并按 1 MAC = 2 FLOPs 换算。延迟采用 CUDA 同步后的 100 次推理统计；EBSFFormer 的延迟、P95 与吞吐量由两次稳定正式运行共 200 个样本合并计算。Memory 为 PyTorch peak allocated memory。带 * 的 MACs/FLOPs 包含自定义注意力与 FFT 的补计估算，其中 FAT 输入由 64×64 反射填充至 72×72 后推理，并将输出裁剪至 256×256。",
        size=8.4,
        color=MUTED,
    )

    doc.core_properties.title = "不同超分辨率模型的效率对比"
    doc.core_properties.subject = "EBSFFormer efficiency comparison"
    doc.core_properties.author = ""
    doc.core_properties.last_modified_by = ""
    return doc


def main() -> None:
    rows = load_rows()
    document = build_document(rows)
    document.save(OUTPUT)
    print(f"saved={OUTPUT}")
    for row in rows:
        print(
            f"{row['model']}: Params={float(row['params']):.4f}, "
            f"MACs={float(row['macs']):.4f}, FLOPs={float(row['flops']):.4f}, "
            f"Median={float(row['median']):.3f}, P95={float(row['p95']):.3f}, "
            f"Memory={float(row['memory']):.3f}, Throughput={float(row['throughput']):.3f}"
        )


if __name__ == "__main__":
    main()
