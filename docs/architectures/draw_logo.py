"""Draw the project logo used at the top of README.md.

    python docs/architectures/draw_logo.py      # writes docs/logo.png and docs/logo.txt

The word ខ្មែរ ("Khmer") in handwriting, drawn as monochrome ASCII art on a plain card inside a
camera-focus frame, with an orange "OCR" in its bottom-right corner.
Khmer needs shaping (subscript ្ម, vowel ែ), so the word is shaped with HarfBuzz and its glyph outlines are
rasterised; each character cell then gets an ASCII character by how deep inside a stroke it is, heavy
in the middle of a stroke and light at its edges.

Needs: pip install uharfbuzz pillow matplotlib opencv-python, a Khmer font (Windows: Khmer OS Freehand) and a
monospace font (Windows: Consolas).
"""
import os

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import PathPatch
from PIL import Image, ImageDraw, ImageFont
import uharfbuzz as hb

DOCS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORD = "ខ្មែរ"
KHMER_FONTS = ["C:/Windows/Fonts/KhmerOSfreehand.ttf", "C:/Windows/Fonts/KhmerOSfasthand.ttf",
               "C:/Windows/Fonts/KhmerOS.ttf"]       # handwriting fonts first
MONO_FONTS = ["C:/Windows/Fonts/consolab.ttf", "C:/Windows/Fonts/consola.ttf", "DejaVuSansMono-Bold.ttf"]
COLS = 120                     # width of the ASCII art in characters
BOLDEN = 34                    # extra stroke width (points) so strokes are several characters thick
RAMP = " .:-=+*#%@"            # light to dark
BG, BORDER = "#fafaf8", "#e6e6e3"            # card
EDGE, CORE = (190, 190, 186), (20, 20, 20)     # character colour at a stroke's edge and along its middle
FRAME = "#141414"                              # camera-focus corner brackets around the word
TAG, TAG_COLOUR = "OCR", "#ff4a1c"             # label in the frame's bottom-right corner


def first(paths):
    for p in paths:
        try:
            ImageFont.truetype(p, 10)
            return p
        except OSError:
            pass
    raise SystemExit(f"none of these fonts found: {paths}")


class PathPen:
    """Collects a HarfBuzz glyph outline as matplotlib path vertices and codes."""

    def __init__(self, dx, dy):
        self.dx, self.dy, self.v, self.c = dx, dy, [], []

    def _add(self, code, *pts):
        for x, y in pts:
            self.v.append((x + self.dx, y + self.dy))
            self.c.append(code)

    def moveTo(self, p):
        self._add(Path.MOVETO, p)

    def lineTo(self, p):
        self._add(Path.LINETO, p)

    def qCurveTo(self, c, p):
        self._add(Path.CURVE3, c, p)

    def curveTo(self, c1, c2, p):
        self._add(Path.CURVE4, c1, c2, p)

    def closePath(self):
        self._add(Path.CLOSEPOLY, (0, 0))


def word_path(font_file, text=WORD):
    font = hb.Font(hb.Face(hb.Blob.from_file_path(font_file)))
    buf = hb.Buffer()
    buf.add_str(text)
    buf.guess_segment_properties()
    hb.shape(font, buf)
    verts, codes, x = [], [], 0
    for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
        pen = PathPen(x + pos.x_offset, pos.y_offset)
        font.draw_glyph_with_pen(info.codepoint, pen)
        verts += pen.v
        codes += pen.c
        x += pos.x_advance
    return Path(verts, codes)


def ink_maps(path, cell_aspect):
    """Rasterise the word and reduce it to a COLS-wide grid of (ink coverage, stroke depth), both in [0, 1].

    Stroke depth is the distance to the nearest stroke edge, so it peaks along the middle of each stroke.
    """
    (x0, y0), (x1, y1) = path.get_extents().get_points()
    pad = 0.04 * (x1 - x0)
    x0, x1, y0, y1 = x0 - pad, x1 + pad, y0 - pad, y1 + pad
    w = 2400
    h = int(w * (y1 - y0) / (x1 - x0))
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.axis("off")
    ax.add_patch(PathPatch(path, fc="black", ec="black", lw=BOLDEN, joinstyle="round"))
    fig.canvas.draw()
    ink = 255 - np.asarray(fig.canvas.buffer_rgba())[..., 0]
    plt.close(fig)
    depth = cv2.distanceTransform((ink > 127).astype(np.uint8), cv2.DIST_L2, 5)
    rows = max(1, round(COLS * (h / w) / cell_aspect))
    ys = np.linspace(0, h, rows + 1).astype(int)
    xs = np.linspace(0, w, COLS + 1).astype(int)
    cov = np.zeros((rows, COLS))
    dep = np.zeros((rows, COLS))
    for r in range(rows):
        for c in range(COLS):
            cov[r, c] = ink[ys[r]:ys[r + 1], xs[c]:xs[c + 1]].mean() / 255.0
            dep[r, c] = depth[ys[r]:ys[r + 1], xs[c]:xs[c + 1]].max()
    return cov, dep / np.percentile(dep[dep > 0], 97)


def to_ascii(cov, dep):
    """Heavy characters along the middle of each stroke, light ones at its edges."""
    idx = np.clip(dep ** 0.85 * (len(RAMP) - 1), 1, len(RAMP) - 1).round().astype(int)
    idx[cov < 0.12] = 0
    return ["".join(RAMP[i] for i in row) for row in idx]


def render(lines, mono_file, scale=2):
    """Lines on a plain card; each character is shaded from EDGE (light) to CORE (ink) by its weight in RAMP."""
    size = 11 * scale
    font = ImageFont.truetype(mono_file, size)
    cw = font.getlength("M")
    ch = int(size * 1.18)
    margin = 64 * scale
    W, H = int(COLS * cw + 2 * margin), len(lines) * ch + 2 * margin
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, W - 1, H - 1), radius=28 * scale, fill=BG, outline=BORDER, width=scale)
    top = len(RAMP) - 1
    for r, line in enumerate(lines):
        for c, chr_ in enumerate(line):
            if chr_ != " ":
                t = (RAMP.index(chr_) / top) ** 0.9
                colour = tuple(round(e + (k - e) * t) for e, k in zip(EDGE, CORE))
                d.text((margin + c * cw, margin + r * ch), chr_, font=font, fill=colour)
    focus_frame(d, lines, margin, cw, ch, scale, mono_file)
    return img


def focus_frame(d, lines, margin, cw, ch, scale, mono_file):
    """Thin corner brackets around the word, like a camera's autofocus frame, with TAG inside its
    bottom-right corner."""
    used = [(r, c) for r, line in enumerate(lines) for c, x in enumerate(line) if x != " "]
    r0, r1 = min(r for r, _ in used), max(r for r, _ in used) + 1
    c0, c1 = min(c for _, c in used), max(c for _, c in used) + 1
    pad = 22 * scale
    x0, y0 = margin + c0 * cw - pad, margin + r0 * ch - pad
    x1, y1 = margin + c1 * cw + pad, margin + r1 * ch + pad
    arm, w = 56 * scale, 3 * scale
    for x, y, dx, dy in [(x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)]:
        d.line([(x, y + dy * arm), (x, y), (x + dx * arm, y)], fill=FRAME, width=w, joint="curve")
    tag = ImageFont.truetype(mono_file, 56 * scale)
    inset = 16 * scale
    d.text((x1 - inset, y1 - inset), TAG, font=tag, fill=TAG_COLOUR, anchor="rs")


def main():
    mono = first(MONO_FONTS)
    cell_aspect = int(100 * 1.18) / ImageFont.truetype(mono, 100).getlength("M")   # cell height / width
    lines = to_ascii(*ink_maps(word_path(first(KHMER_FONTS)), cell_aspect))
    rows = len(lines)
    with open(os.path.join(DOCS, "logo.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(line.rstrip() for line in lines) + "\n")
    render(lines, mono).save(os.path.join(DOCS, "logo.png"))
    print(f"wrote docs/logo.png and docs/logo.txt ({COLS}x{rows} characters)")


if __name__ == "__main__":
    main()
