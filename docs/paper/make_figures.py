"""Figures for the paper draft (docs/paper/), built from the real data recipe and the architecture diagrams.

    python docs/paper/make_figures.py        # writes docs/paper/figures/*.png

fig_samples.png   sample test lines from the three public datasets, with their ground truth
fig_data.png      label length and resized width per dataset (train split of configs/data/lines_v2.yaml)
fig_ctc.png       the four CTC model diagrams in a 2x2 grid (print versions, drawn here by draw_architectures)
pipeline.png, trocr.png   print versions of Figure 1 and Figure 3
fig_curves.png    validation CER per epoch of every CTC run (experiments/*/metrics.csv, not in Git)
The CADT gold set is course-only: its statistics appear in fig_data, its images never do.
"""
import io
import os
import sys

import numpy as np
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.transforms import Affine2D
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "docs", "architectures"))
from khmer_data.line_sources import load_lines            # noqa: E402
from khmer_data.preprocessing import tokenize              # noqa: E402
from draw_logo import word_path                           # noqa: E402
import draw_architectures                                 # noqa: E402

OUT = os.path.join(ROOT, "docs", "paper", "figures")
INK, MUT, ACC = "#141414", "#5a5a5a", "#ff4a1c"
NAMES = {"SoyVitou/khmer-handwritten-dataset-4.2k": "SoyVitou", "Thareah/khmer-handwriting": "Thareah",
         "laysopanha": "LaySopanha", "cadt_gold": "CADT gold"}
COLOURS = {"SoyVitou": "#141414", "Thareah": "#ff4a1c", "LaySopanha": "#8a8a8a", "CADT gold": "#d9a08b"}
PUBLIC = ["SoyVitou", "Thareah", "LaySopanha"]
KHMER_FONT = "C:/Windows/Fonts/KhmerOS.ttf"
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9})


def khmer_lines(text, k, max_width):
    """Split text at spaces into lines that fit max_width at scale k (one line if it already fits)."""
    words, out, cur = text.split(" "), [], ""
    for w in words:
        trial = f"{cur} {w}" if cur else w
        if cur and word_path(KHMER_FONT, trial).get_extents().width * k > max_width:
            out.append(cur)
            cur = w
        else:
            cur = trial
    return out + [cur]


def draw_khmer(ax, text, x, y, k):
    """Shaped Khmer text (HarfBuzz) with its baseline at y, left-aligned at x, scale k."""
    p = word_path(KHMER_FONT, text)
    t = Affine2D().translate(-p.get_extents().x0, 0).scale(k).translate(x, y)
    ax.add_patch(PathPatch(t.transform_path(p), fc=INK, ec="none"))


def fig_samples(dd):
    """Two test lines per public dataset (median and 70th-percentile length), ground truth underneath.
    Every ground truth uses the same type size; long ones wrap onto further lines instead of shrinking."""
    test = dd["test"]
    picks = []
    for name in PUBLIC:
        idx = [i for i, s in enumerate(test["source"]) if NAMES.get(s) == name]
        lens = [len(tokenize(test[i]["text"], "grapheme")) for i in idx]
        order = np.argsort(lens, kind="stable")
        picks += [(name, idx[order[len(order) // 2]]), (name, idx[order[int(len(order) * 0.7)]])]
    W, x0, span = 6.6, 150, 840                 # figure width (in); image/text area in x units (axes 0..1000)
    u = 0.0072                                  # inches per y unit (x unit: W / 1000 in)
    yx = u / (W / 1000)                         # 1 y unit = yx x units
    ref = word_path(KHMER_FONT, "ក្រុម").get_extents()   # cluster with sub- and superscript
    k = 17 * yx / ref.height                     # glyph scale: that cluster is 17 y units tall
    lh, img_h = 26, 40                          # text line height and maximum image height (y units)
    rows = []
    for name, i in picks:
        row = test[i]
        n = len(khmer_lines(row["text"], k, span))
        rows.append((name, row, n, img_h + 8 + n * lh))
    fig, axes = plt.subplots(len(rows), 1, figsize=(W, u * sum(r[3] for r in rows)),
                             gridspec_kw={"height_ratios": [r[3] for r in rows], "hspace": 0})
    for ax, (name, row, n, H) in zip(axes, rows):
        img = row["image"].convert("L")
        ax.set_xlim(0, 1000)
        ax.set_ylim(0, H)
        ax.axis("off")
        aspect_units = img.width / img.height / yx
        ih = min(img_h, span / aspect_units)
        iw = ih * aspect_units
        ax.imshow(np.asarray(img), cmap="gray", extent=(x0, x0 + iw, H - 4 - ih, H - 4), aspect="auto")
        ax.text(0, H - 4 - ih / 2, name, fontsize=9, color=MUT, va="center")
        for j, line in enumerate(khmer_lines(row["text"], k, span)):
            draw_khmer(ax, line, x0, H - 4 - ih - (j + 1) * lh + 7, k)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.995, bottom=0.005)
    fig.savefig(os.path.join(OUT, "fig_samples.png"), dpi=300)
    plt.close(fig)


def fig_data(dd, img_h, img_w):
    train = dd["train"]
    lens, widths = {}, {}
    for img, text, src in zip(train.cast_column("image", __import__("datasets").Image(decode=False))["image"],
                              train["text"], train["source"]):
        name = NAMES.get(src, src)
        b = io.BytesIO(img["bytes"]) if img.get("bytes") else img["path"]
        with Image.open(b) as f:
            w, h = f.size
        lens.setdefault(name, []).append(len(tokenize(text, "grapheme")))
        widths.setdefault(name, []).append(w * img_h / h)
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 2.2))
    order = ["SoyVitou", "Thareah", "LaySopanha", "CADT gold"]      # the order used in the text
    for name in order:                    # values past the last edge are counted in the last bin
        a.hist(np.minimum(lens[name], 71), bins=np.arange(0, 74, 2), histtype="step", lw=1.4,
               color=COLOURS[name], label=f"{name} (n={len(lens[name]):,})", density=True)
        b.hist(np.minimum(widths[name], 1500), bins=np.arange(0, 1521, 40), histtype="step", lw=1.4,
               color=COLOURS[name], density=True)
    b.axvline(img_w, color=INK, ls="--", lw=0.8)
    b.text(img_w - 20, b.get_ylim()[1] * 0.9, f"model width {img_w} px", ha="right", fontsize=7, color=INK)
    a.set_xticks([0, 10, 20, 30, 40, 50, 60, 70], ["0", "10", "20", "30", "40", "50", "60", "70+"])
    b.set_xticks([0, 250, 500, 750, 1000, 1250, 1500], ["0", "250", "500", "750", "1000", "1250", "1500+"])
    a.set_xlabel("label length (graphemes)")
    b.set_xlabel(f"width at {img_h} px height (px)")
    a.set_ylabel("density")
    a.legend(frameon=False, fontsize=7)
    a.set_title("(a) label length", fontsize=9)
    b.set_title("(b) resized line width", fontsize=9)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_data.png"), dpi=300)
    plt.close(fig)


def fig_ctc():
    draw_architectures.draw_paper(OUT)            # also writes pipeline.png and trocr.png for the paper
    files = ["svtr", "crnn", "cnn_bilstm", "resnet_crnn"]
    ims = [Image.open(os.path.join(OUT, f"arch_{f}.png")).convert("RGB") for f in files]
    w = max(i.width for i in ims)
    h = max(i.height for i in ims)
    pad = 40
    out = Image.new("RGB", (2 * w + pad, 2 * h + pad), "white")
    for k, im in enumerate(ims):
        out.paste(im, ((k % 2) * (w + pad), (k // 2) * (h + pad)))
    out.save(os.path.join(OUT, "fig_ctc.png"))


RUNS = [  # label, run dir (metrics.csv), colour, line style: style and colour both differ, for print
    ("CNN-BiLSTM", "experiments/cnn_bilstm/cnn_bilstm", "#d99a00", "-"),
    ("ResNet-18 CRNN", "experiments/resnet_crnn/resnet_crnn_s42", "#257de0", "--"),
    ("WaveNet-SVTR", "experiments/A2/wavenet_svtr_s42", ACC, "-"),
    ("SVTR-T", "experiments/A1/svtr_tiny_aug_s42", INK, ":"),
    ("CRNN", "experiments/crnn", "#00a383", "-."),
]


def fig_curves():
    """Validation CER per epoch of every CTC run (seed 42), read from each run's metrics.csv."""
    import csv
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    for name, run, colour, ls in RUNS:
        rows = list(csv.DictReader(open(os.path.join(ROOT, run, "metrics.csv"))))
        ep = [int(r["epoch"]) for r in rows]
        cer = [100 * float(r["val_cer"]) for r in rows]
        k = int(np.argmin(cer))
        ax.plot(ep, cer, ls, color=colour, lw=1.0, label=f"{name} ({cer[k]:.1f}%)")
        ax.plot(ep[k], cer[k], "o", ms=3, color=colour)
    ax.set_ylim(10, 40)
    ax.set_xlim(0, 300)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation CER (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#dddddd", lw=0.5)
    ax.legend(frameon=False, fontsize=6.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_curves.png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    fig_curves()
    d = yaml.safe_load(open(os.path.join(ROOT, "configs", "A1", "train.yaml")))["data"]
    dd = load_lines(d, verbose=False)
    fig_samples(dd)
    fig_data(dd, d["img_h"], d["img_w"])
    fig_ctc()
    print("wrote", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
