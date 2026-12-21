"""Draw the architecture diagrams used in README.md (one PNG per model + the shared pipeline).

    python docs/architectures/draw_architectures.py      # writes docs/architectures/*.png

Shapes were traced by running each model's code on one input (batch dimension left out; C x H x W for
feature maps, steps x features for sequences), with the lines_v2 vocabulary of 1,871 graphemes.
Update the STEPS below when a model changes, then re-run this script.
"""
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

OUT = os.path.dirname(os.path.abspath(__file__))
INK, MUT, FILL, ACC, BG = "#141414", "#5a5a5a", "#f1f1f1", "#ff4a1c", "#ffffff"
BW, GAP, PAD = 124, 46, 28            # block width, gap, side padding (px)
plt.rcParams["font.family"] = ["Segoe UI", "Arial", "DejaVu Sans"]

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


def bh(h):
    """Block height in px: shows the feature-map height (square-root scale)."""
    return min(150, 24 + math.sqrt(h) * 16)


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


def draw_model(key, m):
    steps, cols, loop = m["steps"], m["cols"], m.get("loop")
    maxh = max(bh(s[3]) for s in steps)
    rows = math.ceil(len(steps) / cols)
    head, top = 74, 58
    rowh = top + maxh + (100 if loop else 70)
    w = 2 * PAD + cols * BW + (cols - 1) * GAP + 20
    h = head + rows * rowh
    fig, ax = canvas(w, h)
    ax.text(PAD, 38, m["title"], fontsize=22, fontweight="bold", color=INK, va="baseline")
    ax.text(PAD, 62, m["who"], fontsize=12, color=MUT, va="baseline")
    pos = []
    for i, (name, detail, shape, fh, kind) in enumerate(steps):
        r, c = divmod(i, cols)
        y0 = head + r * rowh
        x = PAD + c * (BW + GAP)
        cy = y0 + top + maxh / 2
        pos.append((x, cy, bh(fh), y0, r))
        ax.text(x + BW / 2, y0 + 20, name, fontsize=12, fontweight="bold", color=INK, ha="center", va="baseline")
        ax.text(x + BW / 2, y0 + 40, detail, fontsize=10.5, color=MUT, ha="center", va="baseline")
        block(ax, x, cy, bh(fh), kind)
        ax.text(x + BW / 2, cy + maxh / 2 + 30, shape, fontsize=12, color=INK, ha="center", va="baseline")
    for i in range(len(steps) - 1):
        x, cy, _, y0, r = pos[i]
        nx, ncy, _, _, nr = pos[i + 1]
        if r == nr:
            arrow(ax, x + BW + 4, cy, nx - 5, ncy)
        else:                                   # wrap to the next row through the gap between rows
            xe, yg = x + BW + 14, y0 + rowh - 14
            ax.plot([x + BW + 4, xe, xe, nx - 12, nx - 12], [cy, cy, yg, yg, ncy], color=INK, lw=1.6)
            arrow(ax, nx - 12, ncy, nx - 5, ncy)
    if loop:
        a, b, label = loop
        ax_, acy, ah, _, _ = pos[a]
        bx, bcy, bh_, _, _ = pos[b]
        yl, xg, yin = acy + maxh / 2 + 56, bx - GAP / 2, bcy + bh_ / 4   # up through the gap before b
        ax.plot([ax_ + BW - 14, ax_ + BW - 14, xg, xg], [acy + ah / 2 + 3, yl, yl, yin], color=ACC, lw=2)
        arrow(ax, xg, yin, bx - 5, yin, color=ACC, lw=2)
        ax.text((ax_ + BW + xg) / 2, yl + 22, label, fontsize=10.5, color=MUT, ha="center", va="baseline")
    fig.savefig(os.path.join(OUT, f"{key}.png"), dpi=200, facecolor=BG)
    plt.close(fig)


def draw_pipeline():
    boxes = [("Data", ["lines_v2.yaml", "train 10,821 · val 935", "test 879 lines"], False),
             ("Preprocessing", ["resize to model height,", "pad to its width, [-1, 1];", "augment train only"], False),
             ("Model", ["one per member:", "SVTR-T · TrOCR", "CRNN · CNN-BiLSTM", "ResNet-18 CRNN"], True),
             ("Decoding", ["greedy CTC (4 models);", "token by token", "(TrOCR)"], False),
             ("Scoring", ["CER over graphemes;", "best.pt on val,", "test reported once"], False)]
    bw, gap, h, y = 232, 40, 156, 30
    w = 2 * PAD + len(boxes) * bw + (len(boxes) - 1) * gap
    fig, ax = canvas(w, h + 2 * y)
    for i, (title, lines, hi) in enumerate(boxes):
        x = PAD + i * (bw + gap)
        ax.add_patch(Rectangle((x, y), bw, h, fc=ACC if hi else BG, ec=ACC if hi else INK, lw=1.8))
        ax.text(x + 16, y + 34, title, fontsize=13.5, fontweight="bold", color=INK, va="baseline")
        for k, line in enumerate(lines):
            ax.text(x + 16, y + 62 + k * 22, line, fontsize=11.5, color=INK if hi else MUT, va="baseline")
        if i:
            arrow(ax, x - gap + 6, y + h / 2, x - 6, y + h / 2)
    fig.savefig(os.path.join(OUT, "pipeline.png"), dpi=200, facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    draw_pipeline()
    for key, m in MODELS.items():
        draw_model(key, m)
    print("wrote", ", ".join(["pipeline.png"] + [f"{k}.png" for k in MODELS]), "to", OUT)
