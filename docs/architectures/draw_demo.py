"""Draw the demo page flow used in README.md: upload -> read -> resize -> pad -> model -> decode -> result.

    python docs/architectures/draw_demo.py      # writes docs/architectures/demo.png

Same style as draw_architectures.py. Khmer text is shaped with HarfBuzz (draw_logo.word_path), because
matplotlib cannot shape Khmer on its own. Needs: pip install uharfbuzz
"""
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, PathPatch, Rectangle
from matplotlib.transforms import Affine2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from draw_architectures import ACC, BG, FILL, INK, MUT, arrow, canvas   # noqa: E402
from draw_logo import first, word_path                                      # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
KHMER = first(["C:/Windows/Fonts/KhmerOSsiemreap.ttf", "C:/Windows/Fonts/KhmerOS.ttf",
               "C:/Windows/Fonts/KhmerUI.ttf", "NotoSansKhmer-Regular.ttf"])
TEXT = "កុំចង់មកលួច។"            # a public test-set line (SoyVitou/Thareah); A2 reads it exactly
BW, BH, GAP, PAD, LANE = 206, 178, 46, 28, 96   # box width/height, gap, padding, lane-label width
HEAD, ROW = 92, 270                              # title height, distance between the two lanes


def khmer(ax, text, x, y, height, color=INK):
    """Shaped Khmer text, left edge x, baseline y, about `height` px from top of the tallest glyph."""
    p = word_path(KHMER, text)
    ext = p.get_extents()
    s = height / max(1, ext.y1)                            # glyph units -> px (above the baseline)
    t = Affine2D().translate(-ext.x0, 0).scale(s, -s).translate(x, y) + ax.transData
    ax.add_patch(PathPatch(p, transform=t, fc=color, ec="none"))
    return (ext.x1 - ext.x0) * s


def handwriting(ax, x, y, w, h, lines=1, lw=1.8):
    """A filled image rectangle with wavy 'handwriting' strokes."""
    ax.add_patch(Rectangle((x, y), w, h, fc=FILL, ec=INK, lw=1.4))
    for k in range(lines):
        yy = y + h * (k + 1) / (lines + 1)
        n = max(2, int(w - 16))
        xs = [x + 8 + i for i in range(n)]
        ax.plot(xs, [yy - min(4.5, h / 6) * math.sin(i / 6.5) for i in range(n)], color=INK, lw=lw,
                solid_capstyle="round")


def box(ax, x, y, title, lines, hi=False, dashed=False):
    if hi:
        ax.add_patch(Rectangle((x, y), BW, BH, fc=ACC, ec="none"))
    else:
        ax.add_patch(Rectangle((x, y), BW, BH, fc=BG, ec=INK, lw=1.8, ls=(0, (5, 3)) if dashed else "-"))
    ax.text(x + 14, y + 28, title, fontsize=13, fontweight="bold", color=INK, va="baseline")
    for k, line in enumerate(lines):
        ax.text(x + 14, y + 52 + k * 19, line, fontsize=10.5, color=INK if hi else MUT, va="baseline")


def main():
    n = 5
    w = PAD + LANE + n * BW + (n - 1) * GAP + PAD
    h = HEAD + ROW + BH + 40
    fig, ax = canvas(w, h)
    ax.text(PAD, 40, "Demo page: from upload to prediction", fontsize=21, fontweight="bold", color=INK,
            va="baseline")
    ax.text(PAD, 66, "python demo/app.py   ·   browser: demo/index.html   ·   server: demo/app.py (FastAPI)",
            fontsize=11.5, color=MUT, va="baseline")

    xs = [PAD + LANE + i * (BW + GAP) for i in range(n)]
    yb, ys = HEAD, HEAD + ROW                               # browser lane, server lane
    for y, name, sub in ((yb, "Browser", "index.html"), (ys, "Server", "app.py")):
        ax.text(PAD, y + BH / 2 - 4, name, fontsize=13, fontweight="bold", color=INK, va="baseline")
        ax.text(PAD, y + BH / 2 + 16, sub, fontsize=10.5, color=MUT, va="baseline")
    ax.plot([PAD, w - PAD], [yb + BH + (ROW - BH) / 2] * 2, color="#dcdcd8", lw=1, ls=(0, (2, 3)))

    # browser lane ------------------------------------------------------------------------------------
    box(ax, xs[0], yb, "1  Upload", ["choose, drag or paste", "one text-line image;", "pick a model (or all)"])
    handwriting(ax, xs[0] + 14, yb + 112, 150, 50, lines=1)
    box(ax, xs[2], yb, "Model list", ["GET /models: every run", "in experiments/ with", "config + best.pt"],
        dashed=True)
    for k, label in enumerate(("A1 SVTR-T", "A2 WaveNet-SVTR", "…")):
        ax.text(xs[2] + 24, yb + 128 + k * 17, ("▸ " if k == 1 else "   ") + label, fontsize=10,
                color=ACC if k == 1 else MUT, fontweight="bold" if k == 1 else "normal", va="baseline")
    box(ax, xs[4], yb, "7  Result", ["text · confidence · ms", "checkpoint epoch;", "what the model saw"])
    khmer(ax, TEXT, xs[4] + 14, yb + 150, 22)
    ax.add_patch(Rectangle((xs[4] + 14, yb + 158), BW - 28, 9, fc=FILL, ec="none"))
    ax.add_patch(Rectangle((xs[4] + 14, yb + 158), (BW - 28) * 0.99, 9, fc="#1f7a4d", ec="none"))
    ax.text(xs[4] + BW - 14, yb + 120, "99%", fontsize=10, color="#1f7a4d", fontweight="bold", ha="right",
            va="baseline")
    arrow(ax, xs[2] - 6, yb + BH / 2, xs[0] + BW + 6, yb + BH / 2, color=MUT, lw=1.2)
    ax.text((xs[0] + BW + xs[2]) / 2, yb + BH / 2 - 10, "fills the model menu", fontsize=10, color=MUT,
            ha="center", va="baseline")

    # server lane -------------------------------------------------------------------------------------
    box(ax, xs[0], ys, "2  Read", ["any image format;", "EXIF rotation fixed,", "converted to RGB"])
    handwriting(ax, xs[0] + 14, ys + 112, 150, 50, lines=1)

    box(ax, xs[1], ys, "3  Resize", ["to the model's height", "(48 px for SVTR), keep", "aspect; width capped"])
    handwriting(ax, xs[1] + 14, ys + 122, 112, 30, lines=1, lw=1.5)
    ax.text(xs[1] + 14 + 116, ys + 142, "48 px", fontsize=9.5, color=MUT, va="baseline")

    box(ax, xs[2], ys, "4  Pad + scale", ["right-pad to the model's", "width, pixels to [-1, 1]", "SVTR: 3 × 48 × 1100"])
    ax.add_patch(Rectangle((xs[2] + 14, ys + 128), BW - 28, 22, fc="#e7e7e4", ec=INK, lw=1.2, hatch="////"))
    handwriting(ax, xs[2] + 14, ys + 128, 70, 22, lines=1, lw=1.3)
    ax.text(xs[2] + 14 + 74, ys + 165, "padding", fontsize=9.5, color=MUT, va="baseline")

    box(ax, xs[3], ys, "5  Model", ["the run's best.pt,", "loaded on first use,", "kept in memory"], hi=True)
    ax.text(xs[3] + 14, ys + 128, "CTC: steps × 1,871", fontsize=10.5, color=INK, va="baseline")
    ax.text(xs[3] + 14, ys + 147, "TrOCR: tokens", fontsize=10.5, color=INK, va="baseline")
    ax.text(xs[3] + 14, ys + 166, "same image_to_tensor()", fontsize=9.5, color=INK, va="baseline",
            style="italic")

    box(ax, xs[4], ys, "6  Decode", ["greedy CTC: best class", "per step, drop blanks", "and repeats (TrOCR:", ])
    ax.text(xs[4] + 14, ys + 109, "generate); confidence", fontsize=10.5, color=MUT, va="baseline")
    khmer(ax, TEXT, xs[4] + 14, ys + 158, 22)

    # flow --------------------------------------------------------------------------------------------
    for i in range(n - 1):
        arrow(ax, xs[i] + BW + 6, ys + BH / 2, xs[i + 1] - 6, ys + BH / 2)
    ax.annotate("", xy=(xs[0] + BW / 2, ys - 6), xytext=(xs[0] + BW / 2, yb + BH + 6),
                arrowprops=dict(arrowstyle="-|>", color=ACC, lw=2, shrinkA=0, shrinkB=0, mutation_scale=16))
    ax.text(xs[0] + BW / 2 + 12, yb + BH + (ROW - BH) / 2 - 6, "POST /predict", fontsize=10.5, color=INK,
            fontweight="bold", va="baseline")
    ax.text(xs[0] + BW / 2 + 12, yb + BH + (ROW - BH) / 2 + 12, "image + model id", fontsize=10, color=MUT,
            va="baseline")
    ax.annotate("", xy=(xs[4] + BW / 2, yb + BH + 6), xytext=(xs[4] + BW / 2, ys - 6),
                arrowprops=dict(arrowstyle="-|>", color=ACC, lw=2, shrinkA=0, shrinkB=0, mutation_scale=16))
    ax.text(xs[4] + BW / 2 - 12, yb + BH + (ROW - BH) / 2 - 6, "JSON response", fontsize=10.5, color=INK,
            fontweight="bold", ha="right", va="baseline")
    ax.text(xs[4] + BW / 2 - 12, yb + BH + (ROW - BH) / 2 + 12, "one result per model", fontsize=10,
            color=MUT, ha="right", va="baseline")

    fig.savefig(os.path.join(OUT, "demo.png"), dpi=200, facecolor=BG)
    plt.close(fig)
    print("wrote", os.path.join(OUT, "demo.png"))


if __name__ == "__main__":
    main()
