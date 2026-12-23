"""Draw the architecture diagrams used in README.md (one PNG per model + the shared pipeline).

    python docs/architectures/draw_architectures.py      # writes docs/architectures/*.png

Shapes were traced by running each model's code on one input (batch dimension left out; C x H x W for
feature maps, steps x features for sequences), with the lines_v2 vocabulary of 1,871 graphemes.
Update the STEPS below when a model changes, then re-run this script.

draw_paper(out_dir) writes print versions for the paper (docs/paper/make_figures.py calls it): Times New
Roman, labels large enough to read at about 6.5 pt when Figure 2 is printed at full text width, author
names in the paper's order without GitHub handles, and no internal file names in the pipeline.
"""
import math
import os
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

OUT = os.path.dirname(os.path.abspath(__file__))
INK, MUT, FILL, ACC, BG = "#141414", "#5a5a5a", "#f1f1f1", "#ff4a1c", "#ffffff"
BW, GAP, PAD = 124, 46, 28            # block width, gap, side padding (px)
SANS = ["Segoe UI", "Arial", "DejaVu Sans"]
plt.rcParams["font.family"] = SANS
# README style; the paper style (draw_paper) wraps labels and uses larger type
STYLE = dict(title=22, who=12, name=12, detail=10.5, shape=12, wrap=None, cap=150)
PAPER_STYLE = dict(title=27, who=19, name=19, detail=18, shape=18, wrap=13, cap=95)

# (name, detail, output shape, feature-map height -> block height, kind)
# kinds: in = input image, conv = feature extractor, pool = pooling/merging, lin = reshape/linear,
#        ctx = reads the whole line in context (vermilion), out = classifier, end = decoded text
MODELS = {
    "svtr": dict(title="SVTR-T", who="Phal Sovandy (@Phal-Sovandy)", cols=5, steps=[
        ("Line image", "RGB", "3×48×1100", 48, "in"),
        ("Patch embed", "2× conv, stride 2", "64 × 12×275", 12, "conv"),
        ("Stage 1", "3× local attention", "64 × 12×275", 12, "conv"),
        ("Merge", "conv, stride (2,1)", "128 × 6×275", 6, "pool"),
        ("Stage 2", "3 local + 3 global", "128 × 6×275", 6, "ctx"),
        ("Merge", "conv, stride (2,1)", "256 × 3×275", 3, "pool"),
        ("Stage 3", "3× global attention", "256 × 3×275", 3, "ctx"),
        ("Height average", "+ Linear 192", "275 × 192", 1, "lin"),
        ("CTC head", "Linear", "275 × 1,871", 1, "out"),
        ("Decode", "greedy CTC", "text", 1, "end")]),
    "trocr": dict(title="TrOCR", who="Vann Vat (@monotai)", cols=6, loop=(5, 3, "next token fed back"), steps=[
        ("Line image", "resized", "3×384×384", 384, "in"),
        ("Patches", "16×16 each", "576 × 768", 24, "conv"),
        ("ViT encoder", "12 layers, 12 heads", "576 × 768", 24, "ctx"),
        ("Decoder", "12 layers, cross-attn", "tokens × 1024", 1, "ctx"),
        ("LM head", "Linear", "tokens × 50,265", 1, "out"),
        ("Generate", "until end token", "text", 1, "end")]),
    "crnn": dict(title="CRNN", who="Mony Meakputsoktheara (@araeht)", cols=5, steps=[
        ("Line image", "RGB", "3×32×1100", 32, "in"),
        ("Conv 64", "ReLU, pool 2×2", "64×16×550", 16, "conv"),
        ("Conv 128", "ReLU, pool 2×2", "128×8×275", 8, "conv"),
        ("Conv 256 ×2", "BN, pool (2,1)", "256×4×275", 4, "conv"),
        ("Conv 512 ×2", "BN, pool (2,1)", "512×2×275", 2, "conv"),
        ("Conv 2×1", "BN, ReLU", "512×1×275", 1, "conv"),
        ("BiLSTM ×2", "256 per direction", "275 × 512", 1, "ctx"),
        ("Linear", "CTC classes", "275 × 1,871", 1, "out"),
        ("Decode", "greedy CTC", "text", 1, "end")]),
    "cnn_bilstm": dict(title="CNN-BiLSTM", who="Chim Panhaprasith (@CPS168)", cols=5, steps=[
        ("Line image", "to grayscale", "1×64×1464", 64, "in"),
        ("Conv 64", "BN, pool 2×2", "64×32×732", 32, "conv"),
        ("Conv 128", "BN, pool 2×2", "128×16×366", 16, "conv"),
        ("Conv 256 ×2", "BN, pool (2,1)", "256×8×366", 8, "conv"),
        ("Conv 384 ×2", "BN, pool (2,1)", "384×4×366", 4, "conv"),
        ("Flatten", "channels × rows", "366 × 1,536", 1, "lin"),
        ("Projection", "Linear 256, ReLU", "366 × 256", 1, "lin"),
        ("BiLSTM ×2", "256 per direction", "366 × 512", 1, "ctx"),
        ("Linear", "CTC classes", "366 × 1,871", 1, "out"),
        ("Decode", "greedy CTC", "text", 1, "end")]),
    "resnet_crnn": dict(title="ResNet-18 CRNN", who="Chhi Hangcheav (@Hangcheavchhi)", cols=5, steps=[
        ("Line image", "to grayscale", "1×64×1464", 64, "in"),
        ("Stem", "7×7 conv, stride 2", "64×32×732", 32, "conv"),
        ("Max-pool", "3×3, stride 2", "64×16×366", 16, "pool"),
        ("layer1", "2 residual blocks", "64×16×366", 16, "conv"),
        ("layer2", "stride (2,1)", "128×8×366", 8, "conv"),
        ("layer3", "stride (2,1)", "256×4×366", 4, "conv"),
        ("Height average", "mean of 4 rows", "366 × 256", 1, "lin"),
        ("BiLSTM ×2", "128 per direction", "366 × 256", 1, "ctx"),
        ("Linear", "CTC classes", "366 × 1,871", 1, "out"),
        ("Decode", "greedy CTC", "text", 1, "end")]),
}


def bh(h, cap=150):
    """Block height in px: shows the feature-map height (square-root scale)."""
    return min(cap, 24 + math.sqrt(h) * 16 * cap / 150)


def lines(text, width):
    return textwrap.wrap(text, width) if width else [text]


def arrow(ax, x1, y1, x2, y2, color=INK, lw=1.6):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=14))


def block(ax, x, cy, h, kind):
    y = cy - h / 2
    if kind == "in":
        ax.add_patch(Rectangle((x, y), BW, h, fc=FILL, ec=INK, lw=1.6))
        for k, yy in enumerate((cy - h * 0.14, cy + h * 0.2)):
            if k and h < 50:
                break
            xs = [x + 12 + i for i in range(BW - 24)]
            ax.plot(xs, [yy - 5 * math.sin((i) / 7.5) for i in range(BW - 24)], color=INK, lw=2, solid_capstyle="round")
    elif kind == "conv":
        ax.add_patch(Rectangle((x, y), BW, h, fc=FILL, ec=INK, lw=1.6))
    elif kind == "pool":
        ax.add_patch(Rectangle((x, y), BW, h, fc="none", ec=INK, lw=1.6, ls=(0, (4, 3))))
    elif kind == "lin":
        ax.add_patch(Rectangle((x, y), BW, h, fc=FILL, ec=MUT, lw=1.6))
    elif kind == "ctx":
        ax.add_patch(Rectangle((x, y), BW, h, fc=ACC, ec="none"))
    elif kind == "out":
        ax.add_patch(Rectangle((x, y), BW, h, fc=INK, ec="none"))
    else:
        ax.add_patch(FancyBboxPatch((x, y), BW, h, boxstyle=f"round,pad=0,rounding_size={h / 2}", fc="none", ec=ACC, lw=2))


def canvas(w, h):
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.axis("off")
    fig.patch.set_facecolor(BG)
    return fig, ax


def draw_model(key, m, out=OUT, st=STYLE, name=None, who=None, cols=None):
    steps, cols, loop = m["steps"], cols or m["cols"], m.get("loop")
    cap, wrap = st["cap"], st["wrap"]
    lh_n, lh_d, lh_s = st["name"] * 1.4, st["detail"] * 1.4, st["shape"] * 1.4    # line heights, px
    nn = max(len(lines(s[0], wrap and wrap - 2)) for s in steps)                # bold names wrap sooner
    nd = max(len(lines(s[1], wrap)) for s in steps)
    ns = max(len(lines(s[2], wrap)) for s in steps)
    maxh = max(bh(s[3], cap) for s in steps)
    rows = math.ceil(len(steps) / cols)
    who = m["who"] if who is None else who                                     # "" = no author line
    head = st["title"] * 1.6 + (st["who"] * 1.9 if who else st["title"] * 0.3)
    top = 8 + nn * lh_n + nd * lh_d + 16
    rowh = top + maxh + 14 + ns * lh_s + (60 if loop else 26)
    w = 2 * PAD + cols * BW + (cols - 1) * GAP + 20
    h = head + rows * rowh
    fig, ax = canvas(w, h)
    ax.text(PAD, st["title"] * 1.45, m["title"], fontsize=st["title"], fontweight="bold", color=INK,
            va="baseline")
    if who:
        ax.text(PAD, st["title"] * 1.45 + st["who"] * 1.6, who, fontsize=st["who"], color=MUT,
                va="baseline")
    pos = []
    for i, (nm, detail, shape, fh, kind) in enumerate(steps):
        r, c = divmod(i, cols)
        y0 = head + r * rowh
        x = PAD + c * (BW + GAP)
        cy = y0 + top + maxh / 2
        pos.append((x, cy, bh(fh, cap), y0, r))
        y = y0 + 4
        for t in lines(nm, wrap and wrap - 2):
            y += lh_n
            ax.text(x + BW / 2, y, t, fontsize=st["name"], fontweight="bold", color=INK, ha="center",
                    va="baseline")
        y = y0 + 4 + nn * lh_n
        for t in lines(detail, wrap):
            y += lh_d
            ax.text(x + BW / 2, y, t, fontsize=st["detail"], color=MUT, ha="center", va="baseline")
        block(ax, x, cy, bh(fh, cap), kind)
        y = cy + maxh / 2 + 6
        for t in lines(shape, wrap):
            y += lh_s
            ax.text(x + BW / 2, y, t, fontsize=st["shape"], color=INK, ha="center", va="baseline")
    for i in range(len(steps) - 1):
        x, cy, _, y0, r = pos[i]
        nx, ncy, _, _, nr = pos[i + 1]
        if r == nr:
            arrow(ax, x + BW + 4, cy, nx - 5, ncy)
        else:                                   # wrap to the next row through the gap between rows
            xe, yg = x + BW + 14, y0 + rowh - 10
            ax.plot([x + BW + 4, xe, xe, nx - 12, nx - 12], [cy, cy, yg, yg, ncy], color=INK, lw=1.6)
            arrow(ax, nx - 12, ncy, nx - 5, ncy)
    if loop:
        a, b, label = loop
        ax_, acy, ah, _, _ = pos[a]
        bx, bcy, bh_, _, _ = pos[b]
        yl = acy + maxh / 2 + 14 + ns * lh_s + 12                         # below the shape labels
        xg, yin = bx - GAP / 2, bcy + bh_ / 4                              # up through the gap before b
        ax.plot([ax_ + BW - 14, ax_ + BW - 14, xg, xg], [acy + ah / 2 + 3, yl, yl, yin], color=ACC, lw=2)
        arrow(ax, xg, yin, bx - 5, yin, color=ACC, lw=2)
        ax.text((ax_ + BW + xg) / 2, yl + st["detail"] * 1.5, label, fontsize=st["detail"], color=MUT,
                ha="center", va="baseline")
    fig.savefig(os.path.join(out, name or f"{key}.png"), dpi=200, facecolor=BG)
    plt.close(fig)


README_BOXES = [
    ("Data", ["lines_v2.yaml", "train 10,821 · val 935", "test 879 lines"], False),
    ("Preprocessing", ["resize to model height,", "pad to its width, [-1, 1];", "augment train only"], False),
    ("Model", ["one per member:", "SVTR-T · TrOCR", "CRNN · CNN-BiLSTM", "ResNet-18 CRNN"], True),
    ("Decoding", ["greedy CTC (4 models);", "token by token", "(TrOCR)"], False),
    ("Scoring", ["CER over graphemes;", "best.pt on val,", "test reported once"], False)]
PAPER_BOXES = [
    ("Data", ["four datasets,", "12,635 lines:", "train 10,821,", "val 935, test 879"], False),
    ("Preprocessing", ["resize to the", "model height,", "pad to its width;", "augment (train)"], False),
    ("Model", ["SVTR-T", "WaveNet-SVTR", "TrOCR · CRNN", "CNN-BiLSTM", "ResNet-18 CRNN"], True),
    ("Decoding", ["greedy CTC", "(5 CTC models);", "token by token", "(TrOCR)"], False),
    ("Scoring", ["CER over graphemes;", "checkpoint chosen", "on validation; test", "for reporting only"], False)]


def draw_pipeline(out=OUT, boxes=README_BOXES, paper=False):
    bw, gap = (262, 30) if paper else (232, 40)
    ft, fl, lh = (20, 17.5, 27) if paper else (13.5, 11.5, 22)
    nl = max(len(b[1]) for b in boxes)
    h, y = 62 + nl * lh + (8 if paper else 6), 30
    w = 2 * PAD + len(boxes) * bw + (len(boxes) - 1) * gap
    fig, ax = canvas(w, h + 2 * y)
    for i, (title, lns, hi) in enumerate(boxes):
        x = PAD + i * (bw + gap)
        ax.add_patch(Rectangle((x, y), bw, h, fc=ACC if hi else BG, ec=ACC if hi else INK, lw=1.8))
        ax.text(x + 16, y + 14 + ft * 1.3, title, fontsize=ft, fontweight="bold", color=INK, va="baseline")
        for k, line in enumerate(lns):
            ax.text(x + 16, y + 26 + ft * 1.3 + (k + 1) * lh, line, fontsize=fl, color=INK if hi else MUT,
                    va="baseline")
        if i:
            arrow(ax, x - gap + 6, y + h / 2, x - 6, y + h / 2)
    fig.savefig(os.path.join(out, "pipeline.png"), dpi=200, facecolor=BG)
    plt.close(fig)


def draw_paper(out):
    """Print versions for the paper: pipeline.png, trocr.png and arch_<model>.png for the CTC models."""
    plt.rcParams["font.family"] = ["Times New Roman"]
    try:
        draw_pipeline(out, PAPER_BOXES, paper=True)
        for key, m in MODELS.items():
            draw_model(key, m, out, PAPER_STYLE, name="trocr.png" if key == "trocr" else f"arch_{key}.png",
                       who="", cols=3 if key == "trocr" else None)
    finally:
        plt.rcParams["font.family"] = SANS


if __name__ == "__main__":
    draw_pipeline()
    for key, m in MODELS.items():
        draw_model(key, m)
    print("wrote", ", ".join(["pipeline.png"] + [f"{k}.png" for k in MODELS]), "to", OUT)
