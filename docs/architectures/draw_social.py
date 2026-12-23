"""Draw the repository's social preview image (GitHub: Settings > General > Social preview).

    python docs/architectures/draw_logo.py      # first, if docs/logo.png is missing
    python docs/architectures/draw_social.py    # writes docs/social_preview.png (1280x640)

The logo card from draw_logo.py, centred on a background of Khmer words and OCR terms scattered at
random sizes, scales and rotations without touching each other. The seed is fixed, so the output is
reproducible.
"""
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.transforms import Affine2D
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from draw_logo import DOCS, word_path

W, H = 1280, 640
SEED = 7
N_WORDS = 400                     # upper bound; stops earlier when no free space is left
ATTEMPTS = 6000
GAP = 5                           # minimum space between two words, px
SIZES = [14, 18, 24, 30, 40, 54, 72, 96]   # text heights, px
BG = "#efefeb"
CARD_H = 560                      # height of the logo card on the image, px
KHMER_FONTS = [f"C:/Windows/Fonts/{f}.ttf" for f in
               ("KhmerOSfreehand", "KhmerOSfasthand", "KhmerOS", "KhmerUIb", "KhmerOSmuollight")]
LATIN_FONTS = [f"C:/Windows/Fonts/{f}.ttf" for f in ("consola", "consolab")]
KHMER_WORDS = ["ខ្មែរ", "អក្សរ", "សរសេរ", "ភាសា", "កម្ពុជា", "អាន", "ពាក្យ", "ប្រយោគ", "សៀវភៅ", "រៀន",
               "ចំណេះដឹង", "សួស្តី", "អរគុណ", "ថ្ងៃ", "ទឹក", "ផ្ទះ", "គ្រួសារ", "មិត្ត", "ក", "ខ", "គ", "ង",
               "ញ", "ឋ", "ណ", "ស", "ហ", "អ", "០", "១", "២", "៣", "៤", "៥", "៦", "៧", "៨", "៩"]
LATIN_WORDS = ["OCR", "CTC", "CER", "SVTR", "TrOCR", "CRNN", "BiLSTM", "ResNet", "@", "#", "%", "*", "+", "="]


def footprint(path, gap):
    """The path's ink in image pixels (y down), grown by `gap`: (x0, y0, mask) or None if off-image."""
    polys = [np.column_stack([q[:, 0], H - q[:, 1]]) for q in path.to_polygons() if len(q) > 2]
    if not polys:
        return None
    pts = np.vstack(polys)
    x0, y0 = int(pts[:, 0].min()) - gap, int(pts[:, 1].min()) - gap
    x1, y1 = int(pts[:, 0].max()) + gap + 1, int(pts[:, 1].max()) + gap + 1
    if x0 < -60 or y0 < -60 or x1 > W + 60 or y1 > H + 60:
        return None
    m = Image.new("L", (x1 - x0, y1 - y0), 0)
    d = ImageDraw.Draw(m)
    for q in polys:
        d.polygon([(x - x0, y - y0) for x, y in q], fill=255)
    if gap:
        m = m.filter(ImageFilter.MaxFilter(2 * gap + 1))
    return x0, y0, np.asarray(m) > 0


def place(occupied, fp):
    """Mark `fp` in `occupied` and return True, or return False if it touches anything already there."""
    x0, y0, m = fp
    pad = 80                                                   # occupied has an 80 px border off-image
    region = occupied[y0 + pad:y0 + pad + m.shape[0], x0 + pad:x0 + pad + m.shape[1]]
    if (region & m).any():
        return False
    region |= m
    return True


def background(card_box):
    rng = random.Random(SEED)
    khmer = [f for f in KHMER_FONTS if os.path.exists(f)]
    latin = [f for f in LATIN_FONTS if os.path.exists(f)]
    occupied = np.zeros((H + 160, W + 160), bool)
    cx0, cy0, cx1, cy1 = card_box
    occupied[cy0 + 80 - GAP:cy1 + 80 + GAP, cx0 + 80 - GAP:cx1 + 80 + GAP] = True   # keep the card's area free
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    fig.patch.set_facecolor(BG)
    placed = 0
    for attempt in range(ATTEMPTS):
        if placed >= N_WORDS:
            break
        if rng.random() < 0.75:
            path = word_path(rng.choice(khmer), rng.choice(KHMER_WORDS))
        else:
            path = word_path(rng.choice(latin), rng.choice(LATIN_WORDS))
        e = path.get_extents()
        if e.height == 0:
            continue
        # big sizes first, so the large words get space and the small ones fill the gaps
        sizes = SIZES[:max(2, len(SIZES) - attempt * len(SIZES) // (ATTEMPTS // 2))][::-1]
        size = rng.choice(sizes)                                         # text height, px
        stretch = rng.uniform(0.8, 1.3)                                  # horizontal scale
        k = size / e.height
        t = (Affine2D().translate(-(e.x0 + e.x1) / 2, -(e.y0 + e.y1) / 2)
             .scale(k * stretch, k).rotate_deg(rng.uniform(-90, 90))
             .translate(rng.uniform(-30, W + 30), rng.uniform(-30, H + 30)))
        shape = t.transform_path(path)
        fp = footprint(shape, GAP)
        if fp is None or not place(occupied, fp):
            continue
        grey = rng.uniform(0.66, 0.84)
        ax.add_patch(PathPatch(shape, fc=(grey, grey, grey * 0.98), alpha=rng.uniform(0.25, 0.55), ec="none"))
        placed += 1
    fig.canvas.draw()
    img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
    plt.close(fig)
    print(f"placed {placed} words without overlap")
    return img


def main():
    logo_file = os.path.join(DOCS, "logo.png")
    if not os.path.exists(logo_file):
        raise SystemExit("docs/logo.png not found: run draw_logo.py first")
    card = Image.open(logo_file).convert("RGBA")
    card = card.resize((round(card.width * CARD_H / card.height), CARD_H), Image.LANCZOS)
    x, y = (W - card.width) // 2, (H - card.height) // 2
    img = background((x, y, x + card.width, y + card.height))
    # soft shadow under the card
    shadow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    alpha = card.split()[3].point(lambda a: a * 0.22)
    shadow.paste((0, 0, 0, 255), (x, y + 8), alpha)
    img = Image.alpha_composite(img.convert("RGBA"), shadow.filter(ImageFilter.GaussianBlur(14)))
    img.alpha_composite(card, (x, y))
    out = os.path.join(DOCS, "social_preview.png")
    img.convert("RGB").save(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
