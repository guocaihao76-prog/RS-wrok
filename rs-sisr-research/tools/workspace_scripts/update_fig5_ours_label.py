"""Replace only the Figure 5 method labels in the rendered composite.

The figure is a fixed 2-by-4 composition of qualitative-comparison panels.
This script changes the eight red labels below the final crop tile; it does not
resample, crop, or alter any image data.
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


LABEL = "EBSFFormer (Ours)"
PANEL_CENTERS_X = (926, 1946)
LABEL_CENTERS_Y = (302, 716, 1130, 1544)
FONT_PATH = Path("C:/Windows/Fonts/arialbd.ttf")


def main() -> None:
    source = Path("EBSFFormer_JSTARS_figures/fig_source_5.png")
    destination = Path("EBSFFormer_JSTARS_figures/fig_source_5_ebsfformer_ours.png")
    image = Image.open(source).convert("RGB")
    if image.size != (2020, 1636):
        raise RuntimeError(f"Unexpected Figure 5 size: {image.size}")

    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(str(FONT_PATH), size=11)
    for center_y in LABEL_CENTERS_Y:
        for center_x in PANEL_CENTERS_X:
            # This box contains only the old method name below the final tile.
            draw.rectangle((center_x - 61, center_y - 14, center_x + 61, center_y + 15), fill="white")
            bbox = draw.textbbox((0, 0), LABEL, font=font)
            width = bbox[2] - bbox[0]
            height = bbox[3] - bbox[1]
            draw.text(
                (center_x - width / 2, center_y - height / 2 - bbox[1]),
                LABEL,
                font=font,
                fill=(180, 25, 25),
            )

    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination, dpi=(150, 150), compress_level=4)
    print(destination)


if __name__ == "__main__":
    main()
