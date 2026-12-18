"""Slide theme: colours, fonts and decoration, applied to a finished deck.

build_slides.py builds the content and then calls apply_theme(). The theme lives in the
`theme:` block of report/meta.yaml, so changing colours or fonts needs no code change, and an
existing deck can be restyled without rebuilding it (no results or matplotlib needed):

    python report/theme.py report/JSSP_GNN_RL_Slides.pptx

The default theme is a vintage postage stamp: a navy background with white halftone dots, figures
and tables on cream stamp panels with perforated edges, serif titles, a large serif slide number
in the corner like a stamp's value, and a vertical label along the left edge. Running it twice
gives the same result: everything it adds is named "theme:..." and is replaced on each run.
"""
from __future__ import annotations

import argparse
import math
import tempfile
from pathlib import Path

import yaml
from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
DPI = 100  # resolution of the drawn background and panels
EMU_PER_INCH = 914400

DEFAULT = {
    "name": "stamp",
    "background": "2B3247",  # navy
    "panel": "EFE6CC",       # warm cream
    "panel_rule": "2B3247",  # thin rule inside each panel
    "text": "EFE6CC",        # text on the background
    "ink": "2B3247",         # text on panels and in table cells
    "header": "2B3247",      # table header fill
    "header_text": "EFE6CC",
    "row_alt": "E4D8B8",     # every other table row
    "halftone": "FFFFFF",
    "title_font": "Baskerville",
    "body_font": "Gill Sans",
    "numeral_font": "Baskerville",
    "side_label": "JOB-SHOP SCHEDULING  ·  AID 428  ·  E-JUST",
    "panel_margin": 0.14,    # inches of panel around a figure or table
}


def load_theme(meta_path: Path = ROOT / "report" / "meta.yaml") -> dict:
    meta = yaml.safe_load(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    theme = dict(DEFAULT)
    theme.update((meta or {}).get("theme") or {})
    return theme


def rgb(hex_colour: str) -> RGBColor:
    return RGBColor.from_string(str(hex_colour).lstrip("#").upper())


def rgba(hex_colour: str, alpha: int = 255) -> tuple:
    h = str(hex_colour).lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4)) + (alpha,)


def inches(value: int) -> float:
    return value / EMU_PER_INCH


# ---------------------------------------------------------------- drawn images

def background_image(width: float, height: float, theme: dict, path: Path) -> Path:
    """Navy background with halftone dots growing towards two corners."""
    w, h = int(width * DPI), int(height * DPI)
    img = Image.new("RGBA", (w, h), rgba(theme["background"]))
    dots = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(dots)
    step = 18
    for cx, cy, reach, alpha in ((w, h, 3.6 * DPI, 70), (0, 0, 2.4 * DPI, 45)):
        for y in range(step // 2, h, step):
            for x in range(step // 2, w, step):
                d = math.hypot(x - cx, y - cy)
                if d < reach:
                    r = 0.42 * step * (1 - d / reach)
                    if r > 0.6:
                        draw.ellipse((x - r, y - r, x + r, y + r), fill=rgba(theme["halftone"], alpha))
    img = Image.alpha_composite(img, dots)
    img.convert("RGB").save(path)
    return path


def stamp_image(width: float, height: float, theme: dict, path: Path) -> Path:
    """A cream panel with perforated (scalloped) edges and a thin rule inside, like a stamp."""
    w, h = max(int(width * DPI), 20), max(int(height * DPI), 20)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, w - 1, h - 1), fill=rgba(theme["panel"]))
    r = 0.045 * DPI      # radius of a perforation hole
    pitch = 0.16 * DPI   # distance between holes
    for length, horizontal in ((w, True), (h, False)):
        n = max(int(length // pitch), 2)
        gap = length / n
        for i in range(n + 1):
            t = i * gap
            for edge in (0, h if horizontal else w):
                cx, cy = (t, edge) if horizontal else (edge, t)
                draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(0, 0, 0, 0))
    inset = int(0.075 * DPI)
    draw.rectangle((inset, inset, w - 1 - inset, h - 1 - inset), outline=rgba(theme["panel_rule"], 150),
                   width=2)
    img.save(path)
    return path


def postmark_image(size: float, theme: dict, path: Path) -> Path:
    """Two rings and wavy cancellation lines, in the text colour, half transparent."""
    s = int(size * DPI)
    img = Image.new("RGBA", (int(s * 2.4), s), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    colour = rgba(theme["text"], 170)
    draw.ellipse((3, 3, s - 3, s - 3), outline=colour, width=4)
    draw.ellipse((int(0.12 * s), int(0.12 * s), int(0.88 * s), int(0.88 * s)), outline=colour, width=2)
    for k in range(4):
        y0 = s * (0.26 + 0.16 * k)
        points = [(x, y0 + 0.05 * s * math.sin(x / (0.09 * s))) for x in range(int(0.95 * s), int(2.4 * s), 3)]
        draw.line(points, fill=colour, width=4)
    img.save(path)
    return path


# ---------------------------------------------------------------- deck editing

def _remove_theme_shapes(slide) -> None:
    for shape in list(slide.shapes):
        if shape.name.startswith("theme:"):
            shape._element.getparent().remove(shape._element)


def _send_to_back(slide, shape, position: int) -> None:
    tree = slide.shapes._spTree
    tree.remove(shape._element)
    tree.insert(2 + position, shape._element)


def _panel_groups(slide, margin: float, cover: bool) -> list[list[float]]:
    """Rectangles (inches) for the stamp panels: around every figure and table, with figures and
    tables that touch merged into one panel. On the title slide (cover) one panel holds everything."""
    def rect(shape, m):
        return [inches(shape.left) - m, inches(shape.top) - m,
                inches(shape.left + shape.width) + m, inches(shape.top + shape.height) + m]

    shapes = [s for s in slide.shapes if not s.name.startswith("theme:")]
    if cover:
        boxes = [rect(s, margin) for s in shapes]
        return [[min(b[0] for b in boxes), min(b[1] for b in boxes),
                 max(b[2] for b in boxes), max(b[3] for b in boxes)]] if boxes else []
    boxes = [rect(s, margin) for s in shapes
             if s.shape_type == MSO_SHAPE_TYPE.PICTURE or getattr(s, "has_table", False)]
    boxes = _merge(boxes, 0.5)
    # A one-line caption that touches a panel (a table's heading) goes on the panel too.
    for s in shapes:
        if s.has_text_frame and s != slide.shapes.title and inches(s.height) <= 0.5:
            r = rect(s, 0)
            if any(r[0] < b[2] and b[0] < r[2] and r[1] < b[3] and b[1] < r[3] for b in boxes):
                boxes.append(rect(s, 0.04))
    return _merge(boxes, 0.0)


def _merge(boxes: list[list[float]], tolerance: float) -> list[list[float]]:
    boxes = [list(b) for b in boxes]
    merged = True
    while merged and len(boxes) > 1:
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                t = tolerance
                if a[0] <= b[2] + t and b[0] <= a[2] + t and a[1] <= b[3] + t and b[1] <= a[3] + t:
                    boxes[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    del boxes[j]
                    merged = True
                    break
            if merged:
                break
    return boxes


def _inside(shape, boxes) -> bool:
    cx = inches(shape.left + shape.width // 2)
    cy = inches(shape.top + shape.height // 2)
    return any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in boxes)


def _style_text(frame, font: str, colour: RGBColor) -> None:
    for paragraph in frame.paragraphs:
        paragraph.font.name = font
        paragraph.font.color.rgb = colour
        for run in paragraph.runs:
            run.font.name = font
            run.font.color.rgb = colour


def _style_table(table, theme: dict) -> None:
    for r, row in enumerate(table.rows):
        for cell in row.cells:
            cell.fill.solid()
            if r == 0:
                cell.fill.fore_color.rgb = rgb(theme["header"])
                colour = rgb(theme["header_text"])
            else:
                cell.fill.fore_color.rgb = rgb(theme["panel"] if r % 2 else theme["row_alt"])
                colour = rgb(theme["ink"])
            _style_text(cell.text_frame, theme["body_font"], colour)


def apply_theme(prs, theme: dict, tmp: Path) -> None:
    width, height = inches(prs.slide_width), inches(prs.slide_height)
    bg = background_image(width, height, theme, tmp / "theme_background.png")
    margin = float(theme["panel_margin"])
    for number, slide in enumerate(prs.slides, start=1):
        _remove_theme_shapes(slide)
        cover = number == 1
        if cover:  # title and details together on one large stamp in the middle of the slide
            for shape in slide.shapes:
                if shape.name.startswith("theme:") or not shape.has_text_frame:
                    continue
                if shape == slide.shapes.title:
                    shape.left, shape.top, shape.width, shape.height = (
                        Inches(1.4), Inches(1.45), Inches(width - 2.8), Inches(1.3))
                    shape.text_frame.word_wrap = True
                else:
                    shape.left, shape.top, shape.width = Inches(1.4), Inches(3.05), Inches(width - 2.8)
        boxes = _panel_groups(slide, 0.45 if cover else margin, cover)

        pic = slide.shapes.add_picture(str(bg), 0, 0, prs.slide_width, prs.slide_height)
        pic.name = "theme:background"
        _send_to_back(slide, pic, 0)
        for k, (x0, y0, x1, y1) in enumerate(boxes, start=1):
            panel_png = stamp_image(x1 - x0, y1 - y0, theme, tmp / f"theme_panel_{number}_{k}.png")
            panel = slide.shapes.add_picture(str(panel_png), Inches(x0), Inches(y0),
                                             Inches(x1 - x0), Inches(y1 - y0))
            panel.name = "theme:panel"
            _send_to_back(slide, panel, k)

        for shape in slide.shapes:
            if shape.name.startswith("theme:"):
                continue
            if getattr(shape, "has_table", False) and shape.has_table:
                _style_table(shape.table, theme)
            elif shape.has_text_frame:
                is_title = shape == slide.shapes.title
                if is_title and not cover:
                    shape.left, shape.width = Inches(0.6), Inches(width - 2.3)
                colour = rgb(theme["ink"] if _inside(shape, boxes) else theme["text"])
                _style_text(shape.text_frame, theme["title_font" if is_title else "body_font"], colour)

        # The slide number, large and in serif, like the value printed on a stamp.
        box = slide.shapes.add_textbox(Inches(width - 1.55), Inches(0.12), Inches(1.4), Inches(1.0))
        box.name = "theme:numeral"
        p = box.text_frame.paragraphs[0]
        p.text, p.alignment = str(number), PP_ALIGN.RIGHT
        p.font.size, p.font.name = Pt(46), theme["numeral_font"]
        p.font.color.rgb = rgb(theme["text"])

        # A small vertical label along the left edge, like "Postage" on a stamp.
        label = slide.shapes.add_textbox(Inches(-3.6 + 0.16), Inches(height / 2 - 0.13), Inches(7.2), Inches(0.26))
        label.name = "theme:side-label"
        label.rotation = 270
        label.text_frame.margin_top = label.text_frame.margin_bottom = 0
        p = label.text_frame.paragraphs[0]
        p.text, p.alignment = str(theme["side_label"]), PP_ALIGN.CENTER
        p.font.size, p.font.name = Pt(10), theme["body_font"]
        p.font.color.rgb = rgb(theme["text"])

        if cover:
            mark = postmark_image(1.5, theme, tmp / "theme_postmark.png")
            x1, y1 = boxes[0][2], boxes[0][3]
            pm = slide.shapes.add_picture(str(mark), Inches(x1 - 2.6), Inches(y1 - 0.85), Inches(3.6), Inches(1.5))
            pm.name = "theme:postmark"
            pm.rotation = -8


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("deck", type=Path, help=".pptx file to restyle in place")
    parser.add_argument("--meta", type=Path, default=ROOT / "report" / "meta.yaml")
    args = parser.parse_args()
    prs = Presentation(args.deck)
    with tempfile.TemporaryDirectory() as tmp:
        apply_theme(prs, load_theme(args.meta), Path(tmp))
        prs.save(args.deck)
    print(f"restyled {args.deck} with the '{load_theme(args.meta)['name']}' theme")


if __name__ == "__main__":
    main()
