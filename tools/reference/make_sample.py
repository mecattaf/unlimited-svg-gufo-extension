"""Draw the two synthetic sample images of tests/fixtures deterministically.

Usage: python3 make_sample.py OUT_DIR

Writes OUT_DIR/sample-diagram.png (800x500 RGB: three labelled rounded boxes,
two arrows, a dashed border and one coloured circle on white) and
OUT_DIR/sample-logo-rgba.png (256x256 RGBA: two overlapping semi-transparent
shapes on a transparent background). Pillow only, fixed coordinates, no
randomness, Pillow's built-in bitmap font (not FreeType), and no metadata
chunks, so the same Pillow version writes the same bytes.
"""

import pathlib
import sys

from PIL import Image, ImageDraw, ImageFont

INK = (33, 37, 41)
BOXES = (
    ((60, 190, 230, 290), (222, 235, 247), "Input image"),
    ((315, 190, 485, 290), (229, 245, 224), "Encoder"),
    ((570, 190, 740, 290), (254, 230, 206), "SVG text"),
)


def arrow(draw, start, end):
    draw.line([start, end], fill=INK, width=3)
    x, y = end
    draw.polygon([(x, y), (x - 14, y - 8), (x - 14, y + 8)], fill=INK)


def dashed_rectangle(draw, box, dash=12, gap=8):
    left, top, right, bottom = box
    step = dash + gap
    for x in range(left, right, step):
        draw.line([(x, top), (min(x + dash, right), top)], fill=INK, width=2)
        draw.line([(x, bottom), (min(x + dash, right), bottom)], fill=INK, width=2)
    for y in range(top, bottom, step):
        draw.line([(left, y), (left, min(y + dash, bottom))], fill=INK, width=2)
        draw.line([(right, y), (right, min(y + dash, bottom))], fill=INK, width=2)


def diagram():
    image = Image.new("RGB", (800, 500), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default_imagefont()
    dashed_rectangle(draw, (20, 20, 779, 479))
    for box, fill, label in BOXES:
        draw.rounded_rectangle(box, radius=18, fill=fill, outline=INK, width=3)
        left, top, right, bottom = box
        text_left, text_top, text_right, text_bottom = draw.textbbox((0, 0), label, font=font)
        x = (left + right - (text_right - text_left)) // 2
        y = (top + bottom - (text_bottom - text_top)) // 2
        draw.text((x, y), label, fill=INK, font=font)
    arrow(draw, (230, 240), (313, 240))
    arrow(draw, (485, 240), (568, 240))
    draw.ellipse((370, 70, 430, 130), fill=(214, 69, 65), outline=INK, width=3)
    draw.text((60, 400), "Synthetic sample, drawn by make_sample.py", fill=INK, font=font)
    return image


def logo():
    base = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    first = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    ImageDraw.Draw(first).ellipse((28, 40, 168, 180), fill=(33, 102, 172, 170))
    second = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    ImageDraw.Draw(second).rounded_rectangle(
        (96, 88, 228, 220), radius=24, fill=(240, 140, 30, 140)
    )
    return Image.alpha_composite(Image.alpha_composite(base, first), second)


def main(argv):
    if len(argv) != 2:
        raise SystemExit("usage: make_sample.py OUT_DIR")
    out = pathlib.Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    diagram().save(out / "sample-diagram.png", format="PNG", optimize=False)
    logo().save(out / "sample-logo-rgba.png", format="PNG", optimize=False)


if __name__ == "__main__":
    main(sys.argv)
