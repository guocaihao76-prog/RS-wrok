from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path

from docx import Document
from PIL import Image, ImageDraw, ImageFont


SOURCE = Path(r"D:\Deepseekharness\EBSFFormer-v2-reviewed.docx")
OUTPUT = Path(r"C:\Users\64867\Documents\rs_work\EBSFFormer-v2-reviewed-revised.docx")
V07 = Path(r"D:\Deepseekharness\EBSFFormer-Chinese-Draft-v0.7-EBRG命名润色.docx")
WORK = Path(r"C:\Users\64867\Documents\rs_work\.revision_work")


def replace_paragraph(doc: Document, old: str, new: str) -> None:
    matches = [p for p in doc.paragraphs if old in p.text]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one paragraph for {old[:36]!r}; found {len(matches)}")
    p = matches[0]
    before = p.text
    p.clear()
    p.add_run(before.replace(old, new))


def replace_exact_paragraph(doc: Document, old: str, new: str) -> None:
    matches = [p for p in doc.paragraphs if p.text == old]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one exact paragraph; found {len(matches)}: {old[:36]!r}")
    p = matches[0]
    p.clear()
    p.add_run(new)


def set_cell_text(cell, value: str) -> None:
    p = cell.paragraphs[0]
    if p.runs:
        p.runs[0].text = value
        for run in p.runs[1:]:
            run.text = ""
    else:
        p.add_run(value)


def read_zip_member(docx_path: Path, name: str) -> bytes:
    with zipfile.ZipFile(docx_path) as zf:
        return zf.read(name)


def replace_media(docx_path: Path, replacements: dict[str, Path]) -> None:
    temp = docx_path.with_suffix(".media.tmp.docx")
    with zipfile.ZipFile(docx_path) as zin, zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            payload = replacements[item.filename].read_bytes() if item.filename in replacements else zin.read(item.filename)
            zout.writestr(item, payload)
    temp.replace(docx_path)


def make_figure3() -> Path:
    path = WORK / "image3.png"
    path.write_bytes(read_zip_member(SOURCE, "word/media/image3.png"))
    image = Image.open(path).convert("RGB")
    draw = ImageDraw.Draw(image)
    # Replace only the typo in the original top-left label; all geometry is retained.
    draw.rectangle((125, 105, 380, 150), fill=(239, 239, 239))
    font = ImageFont.truetype(r"C:\Windows\Fonts\times.ttf", 23)
    draw.text((142, 114), "Current feature block", font=font, fill=(0, 0, 0))
    image.save(path)
    return path


def main() -> None:
    WORK.mkdir(exist_ok=True)
    shutil.copy2(SOURCE, OUTPUT)
    doc = Document(OUTPUT)

    replace_exact_paragraph(
        doc,
        "EBSFFormer延续SwinIR的三阶段组织方式[9]，包括浅层特征提取、深层特征提取和图像重建。本文的主要变化位于深层恢复阶段：RDEM提供具有明确算子来源的专家响应，组内路由与响应信息被聚合为专家行为，并传递给组尾空间—频率模块。网络首先通过3×3卷积把输入映射到C维浅层特征空间：",
        "EBSFFormer延续SwinIR的三阶段组织方式[9]，包括浅层特征提取、深层特征提取和图像重建。深层阶段由多个专家行为引导恢复组（Expert-Behavior-Guided Restoration Group, EBRG）串联构成。每个EBRG内，专家行为恢复单元（Expert-Behavior Restoration Unit, EBRU）依次执行RDEM、PFA和ConvFFN；组内路由与响应信息被聚合为专家行为，并在组尾用于调节空间—频率模块。网络首先通过3×3卷积把输入映射到C维浅层特征空间：",
    )
    replace_exact_paragraph(
        doc,
        "图2 EBSFFormer 总体架构及深层组结构。网络由浅层特征提取、G 个深层组、主体残差和倍率为 s 的重建头构成。第 g 组串联 D_g 个 RDEM—PFA—ConvFFN 恢复单元，并将组内专家行为聚合后用于调节组尾 EB-SFCB。实线表示特征流，虚线表示专家行为指导流。",
        "图2 EBSFFormer总体架构及EBRG结构。网络由浅层特征提取、G个EBRG、主体残差和倍率为s的重建头构成。第g个EBRG串联D_g个EBRU（RDEM—PFA—ConvFFN），并将组内专家行为聚合后用于调节组尾EB-SFCB。实线表示特征流，虚线表示专家行为指导流。",
    )
    replace_exact_paragraph(
        doc,
        "对于第g个深层组，其输入特征同时作为组级锚点。当特征依次经过组内恢复单元时，第l个RDEM不仅接收当前特征，还计算其相对于组级锚点的累计变化。前者描述当前内容状态，后者作为组内处理进展的特征代理，共同参与专家路由。",
        "对于第g个EBRG，其输入特征同时作为组级锚点。当特征依次经过组内EBRU时，第l个EBRU中的RDEM不仅接收当前特征，还计算其相对于组级锚点的累计变化。前者描述当前内容状态，后者作为组内处理进展的特征代理，共同参与专家路由。",
    )
    replace_paragraph(doc, "图1用实线区分组主链和残差路径", "图2用实线区分组主链和残差路径")
    replace_exact_paragraph(
        doc,
        "EBSFFormer的核心关系不是把多专家模块和FFT模块并排放入同一骨干，而是让前序专家处理状态成为组尾空间—频率恢复的条件。RDEM先用三种算子生成具有不同结构来源的内容响应，其主要职责是为行为描述提供可区分的信号基础，而不是被预设为独立性能增益来源。π说明CPR倾向使用哪条路径，ρ补充专家实际响应幅值。GEBD把一个深层组内的平均状态与层间变化压缩为固定描述，EBGC再结合组残差幅值决定空间和频率分支各通道组的缩放。",
        "EBSFFormer利用前序专家处理状态调节组尾空间—频率恢复。RDEM生成三类结构来源不同的专家响应；π表示CPR的路由偏好，ρ刻画经响应幅值修正后的相对贡献。GEBD汇总一个深层组内的平均行为及其层间变化，EBGC再结合组残差幅值生成空间和频率分支的通道组增益。RDEM提供结构来源可区分的专家响应，其作用由相应的受控消融评估。",
    )
    replace_exact_paragraph(
        doc,
        "（3）我们对几个常见的遥感数据集做了广泛的评估，EBSFFormer取得了较高的PSNR和SSIM。消融实验进一步证明了主要模块的有效性。",
        "（3）我们在AID、DIOR和DOTA数据集上进行×4超分辨率评估。EBSFFormer在当前统一协议下取得了更高的PSNR和SSIM；消融实验用于分析各模块的贡献。",
    )
    replace_exact_paragraph(
        doc,
        "本章从合成退化重建精度、组件消融、模型复杂度、专家响应差异和行为指导可视化几个方面评价EBSFFormer。先交代数据集、退化方式、评价指标与实现设置，再与代表性的CNN、Transformer和Mamba超分方法对比。组件分析着重区分专家类型与行为指导各自的贡献，并检验专家行为是否真的影响空间—频率分支。",
        "本章从合成退化重建精度、组件消融、模型复杂度和行为指导可视化几个方面评价EBSFFormer。先交代数据集、退化方式、评价指标与实现设置，再与代表性的CNN、Transformer和Mamba超分方法对比。组件分析着重区分专家类型与行为指导各自的贡献，并分析专家行为对空间—频率分支调制的作用。",
    )
    replace_exact_paragraph(
        doc,
        "如表1所示，在AID训练并以统一的×4设置测试时，EBSFFormer在AID、DIOR和DOTA三个数据集上都取得了最高的PSNR和SSIM。EBSFFormer在这三个数据集上的PSNR分别是31.2638 dB、31.1957 dB和34.4098 dB，SSIM分别是0.8252、0.8230和0.8649。与基线SwinIR相比，EBSFFormer在AID、DIOR和DOTA上的PSNR分别提高0.1045 dB、0.1162 dB和0.1374 dB，SSIM分别提高0.0026、0.0028和0.0024。这些比较支持EBSFFormer完整结构在像素保真度和结构一致性上的优势。",
        "如表1所示，在AID训练并以统一的×4设置测试时，EBSFFormer在AID、DIOR和DOTA三个数据集上取得最高的PSNR和SSIM。其PSNR分别为31.2638 dB、31.1957 dB和34.4098 dB，SSIM分别为0.8252、0.8230和0.8649。与SwinIR相比，PSNR分别高0.1045 dB、0.1162 dB和0.1374 dB，SSIM分别高0.0026、0.0028和0.0024。在当前统一协议下，这些数值表明完整模型具有较好的像素保真度和结构一致性。",
    )
    replace_exact_paragraph(
        doc,
        "图5 AID 数据集上不同方法的 ×4 超分辨率视觉比较。左侧为 HR 参考图像，红框表示局部放大区域；右侧依次展示 HR、Bicubic、EDSR、RDN、SwinIR、RGT、MambaIR、MaIR、FAT 和 EBSFFormer 在相同坐标处的重建结果。",
        "图5 AID数据集上不同方法的×4超分辨率视觉比较。每个样例左侧为原始HR场景，红框表示局部放大区域；右侧依次展示HR、Bicubic、EDSR、RDN、SwinIR、RGT、MambaIR、MaIR、FAT和EBSFFormer在相同坐标处的局部结果。",
    )
    replace_paragraph(doc, "EBSFFormer 的重建结果在这些区域中总体更接近 HR 参考图像", "在所示样例中，EBSFFormer的重建结果总体更接近HR参考图像")
    replace_exact_paragraph(
        doc,
        "图6进一步比较了不同方法对目标区域的特征利用情况。",
        "图6展示了三组样例中不同模型的局部归因分布。扩散指数DI刻画归因在空间上的扩散范围，并不直接表示重建质量。EBSFFormer在airport_102和parking_104中给出较大的DI；在playground_104中，FAT的DI更大。因此，图6仅说明不同模型的归因范围存在差异，重建性能仍以表1的定量结果和图5的视觉对比为准。",
    )
    replace_exact_paragraph(doc, "4.5.4 专家响应差异与Router", "4.5.4 EB-SFCB指导信息消融")
    replace_paragraph(doc, "这些结果说明，EBSFFormer的性能提升并非主要来自RDEM对原专家结构的简单替换，而是来自专家行为与空间—频率恢复之间建立的跨模块信息交互。", "这些结果表明，完整模型的增益与专家行为和空间—频率恢复之间的跨模块信息交互有关。")
    replace_paragraph(doc, "这个结果说明它的响应对道路、屋顶边缘等方向性细节的恢复有补充作用。", "这一结果与DDE面向方向连续结构的设计相一致。")
    replace_paragraph(doc, "上述定性结果说明", "这些样例显示，EBSFFormer能够较好地恢复规则纹理、连续边缘和细长结构。")
    replace_paragraph(doc, "结果表明，联合描述专家选择倾向与实际响应贡献更适合当前指导任务，保留跨模块梯度连接还能带来进一步改善。", "在该实验中，联合使用路由偏好与响应贡献取得最高指标；保留跨模块梯度连接还带来小幅增益。")
    replace_exact_paragraph(
        doc,
        "在AID、DIOR和DOTA数据集上的×4超分辨率实验表明，EBSFFormer分别取得31.2638/0.8252、31.1957/0.8230和34.4098/0.8649的PSNR/SSIM，并在三个数据集上均获得最佳的PSNR和SSIM结果。消融实验进一步表明，职责分化专家、专家行为描述以及行为引导的空间—频率调制能够共同改善模型的重建性能。总体而言，EBSFFormer验证了将前序专家行为显式传递至后续恢复模块的可行性，为遥感图像超分辨率中的内容自适应空间—频率协同提供了一种新的实现思路。",
        "在AID、DIOR和DOTA数据集上的×4超分辨率实验中，EBSFFormer分别取得31.2638/0.8252、31.1957/0.8230和34.4098/0.8649的PSNR/SSIM，并在当前统一协议下获得最高数值。消融结果显示，职责分化专家、专家行为描述和行为引导的空间—频率调制均与重建指标改善相关。EBSFFormer为将前序专家行为传递至后续恢复模块提供了一种可行的实现方式。",
    )

    # Table 1 terminology.
    table1 = doc.tables[0]
    for row in table1.rows[1:]:
        method = row.cells[0].text.strip().replace("/", "").strip()
        if method == "MambaIRv2[36]":
            set_cell_text(row.cells[0], "MambaIRv2 [36]")
        elif method.lower() == "ours":
            set_cell_text(row.cells[0], "EBSFFormer (Ours)")
        type_text = row.cells[2].text.strip().lower()
        type_map = {"cnn": "CNN", "transformer": "Transformer", "mamba": "Mamba", "interpolation": "Interpolation"}
        if type_text in type_map:
            set_cell_text(row.cells[2], type_map[type_text])

    # Table 2 display values are rounded to two decimal places, as requested.
    table2 = doc.tables[1]
    for row in table2.rows[1:]:
        for cell in row.cells[1:]:
            raw = cell.text.strip()
            try:
                set_cell_text(cell, f"{float(raw):.2f}")
            except ValueError:
                pass

    doc.save(OUTPUT)

    # Reuse the earlier approved diagram source that already carries the correct GEBD spelling.
    fig3 = make_figure3()
    fig2 = WORK / "image2.png"
    fig4 = WORK / "image4.png"
    fig2.write_bytes(read_zip_member(V07, "word/media/image2.png"))
    fig4.write_bytes(read_zip_member(V07, "word/media/image4.png"))
    replace_media(OUTPUT, {"word/media/image2.png": fig2, "word/media/image3.png": fig3, "word/media/image4.png": fig4})
    print(OUTPUT)


if __name__ == "__main__":
    main()
