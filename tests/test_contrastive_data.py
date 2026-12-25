"""Contrastive-pretraining data checks: grapheme rendering + completeness, both contrastive datasets.

  python tests/test_contrastive_data.py [--out DIR]   (writes a few PNGs to DIR if given)
"""
import argparse
import glob
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from PIL import Image, ImageDraw, features

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "data"))
import generate_synthetic as gs  # noqa: E402
from khmer_data.augmentation import ContrastiveAugment, LineAugment, _ink_bbox, _background
from khmer_data.character_dataset import CharacterContrastiveDataset, make_balanced_sampler
from khmer_data.textline_contrastive_dataset import TextlineContrastiveDataset

GRAPHEMES = ["\u1780", "\u1780\u17D2\u179A\u17BB",            # ក  ក្រុ
             "\u179F\u17D2\u178F\u17D2\u179A\u17B8",           # ស្ត្រី
             "\u1789\u17D2\u1789\u17BE", "\u1781\u17C2"]       # ញ្ញើ  ខែ
FONT_GLOBS = ["C:/Windows/Fonts/KhmerUI*.ttf", "C:/Windows/Fonts/KhmerOS*.ttf",
              "C:/Windows/Fonts/daunpenh.ttf", "fonts/**/*.ttf", "fonts/**/*.otf",
              "/usr/share/fonts/**/*Khmer*.ttf"]


def fake_line(text, w=300, h=40):
    """Synthetic 'handwriting' without a font: random dark strokes on paper (shape-only tests)."""
    im = Image.new("RGB", (w, h), (235, 235, 230))
    d = ImageDraw.Draw(im)
    r = random.Random(hash(text) & 0xFFFF)
    for _ in range(25):
        x, y = r.randint(10, w - 20), r.randint(8, h - 12)
        d.line((x, y, x + r.randint(3, 15), y + r.randint(-5, 5)), fill=(20, 20, 30), width=2)
    return im


def test_completeness_logic():
    m = Image.new("L", (60, 48), 0)
    ImageDraw.Draw(m).rectangle((10, 10, 40, 30), fill=255)
    assert gs.check_complete(m) is None
    ImageDraw.Draw(m).rectangle((50, 20, 59, 25), fill=255)         # ink reaches the right edge
    assert gs.check_complete(m) == "clipped"
    assert gs.check_complete(Image.new("L", (20, 20), 0)) == "empty"
    print("completeness logic ok")


def test_render(out=None):
    raqm = features.check("raqm")
    if not raqm:
        print("[warn] Pillow has no raqm: Khmer shaping will be wrong, testing mechanics only")
    fonts = gs.FontBank(FONT_GLOBS, raqm)
    if not fonts.paths:
        print("SKIP render test: no Khmer font found (add one to fonts/)")
        return
    rng = random.Random(0)
    cfg = {"canvas_h": 48, "baseline_frac": 0.58, "margin_x": [2, 8]}
    path = fonts.paths[0]
    print("font:", fonts.name(path), "| fonttools:", gs.TTFont is not None)
    for k, g in enumerate(GRAPHEMES):
        assert not fonts.missing(path, g), (g, fonts.missing(path, g))
        win, reason = gs.render_unit(fonts, path, g, rng, cfg, 20)
        assert reason is None, (g, reason)
        assert win.size[1] == 48 and gs.check_complete(win) is None
        img = gs.compose(win, rng, {})
        if out:
            img.save(os.path.join(out, f"grapheme_{k}.png"))
    # a deliberately clipped render: huge font, crop that cuts the ink -> rejected
    big = gs.draw_mask(fonts.get(path, 60), GRAPHEMES[2], raqm)
    x0, y0, x1, y1 = gs.ink_bbox(big)
    assert gs.check_complete(big) is None
    assert gs.check_complete(big.crop((x0, y0 + 5, x1, y1))) == "clipped"   # top cut off
    # a too-small canvas: the font is shrunk until it fits, or the unit is rejected (never clipped)
    win, reason = gs.render_unit(fonts, path, GRAPHEMES[2], rng, dict(cfg, canvas_h=16), 60)
    assert (win is None and reason == "too_tall") or gs.check_complete(win) is None
    # a code point no font has -> notdef
    assert fonts.missing(path, "\U0010FFFD")
    # a line
    cfg_l = {"canvas_h": 70, "baseline_frac": 0.6, "margin_x": [4, 20]}
    line = "".join(GRAPHEMES) + " \u1781\u17D2\u1798\u17C2\u179A"
    win, reason = gs.render_unit(fonts, path, line, rng, cfg_l, 32)
    assert reason is None, reason
    img = gs.geometric(gs.compose(win, rng, {}), rng, {"p_affine": 1, "p_perspective": 1})
    if out:
        img.save(os.path.join(out, "line.png"))
    print("render ok")


def test_augment(out=None):
    random.seed(0)
    img = fake_line("x", 80, 48)
    for aug in (ContrastiveAugment.char(), ContrastiveAugment.line(), ContrastiveAugment(strength=0.5)):
        for _ in range(20):
            a = aug(img)
            assert a.mode == "RGB" and min(a.size) > 0
            # crop jitter never cuts ink: the ink box keeps >=1px of margin
            fill = _background(a)
            box = _ink_bbox(a, fill)
            assert box is not None
    # a crop that removes background only
    from khmer_data.augmentation import _safe_crop
    im = Image.new("RGB", (100, 50), (255, 255, 255))
    ImageDraw.Draw(im).rectangle((30, 10, 70, 40), fill=(0, 0, 0))
    for _ in range(50):
        c = _safe_crop(im, (255, 255, 255), 0.5)
        assert np.asarray(c.convert("L")).min() == 0
        b = _ink_bbox(c, (255, 255, 255))
        assert b[0] >= 1 and b[1] >= 1 and b[2] <= c.size[0] - 1 and b[3] <= c.size[1] - 1
    LineAugment()(img)                                   # unchanged class still works
    print("augment ok")


def test_datasets():
    from datasets import Dataset
    random.seed(0)
    torch.manual_seed(0)
    # characters
    gr = ["\u1780", "\u1780", "\u1781\u17C2", "\u1780\u17D2\u179A\u17BB", "\u1781\u17C2"]
    ds = Dataset.from_dict({"image": [fake_line(g, 40, 48) for g in gr], "grapheme": gr,
                            "font": ["f"] * len(gr)})
    cds = CharacterContrastiveDataset(ds, img_h=48, img_w=96, augment=True)
    v1, v2, gid = cds[0]
    assert v1.shape == v2.shape == (3, 48, 96) and v1.dtype == torch.float32
    assert isinstance(gid, int) and cds.grapheme_to_id["\u1780"] == gid == cds[1][2]
    assert cds.num_classes == 3
    assert any(not torch.equal(*cds[i][:2]) for i in range(len(cds))), "views never differ"
    batch = next(iter(torch.utils.data.DataLoader(cds, batch_size=4,
                                                  sampler=make_balanced_sampler(cds))))
    assert batch[0].shape == (4, 3, 48, 96) and batch[2].dtype == torch.long
    # text lines: two sources, duplicates within and across sources, one unlabeled row
    a = Dataset.from_dict({"image": [fake_line(t) for t in ["ab", "cd", "ab"]],
                           "text": ["ab", "cd", "ab "]})
    b = Dataset.from_dict({"image": [fake_line(t) for t in ["cd", "ef", "u"]],
                           "text": ["cd", "ef", None], "font": ["f"] * 3})
    u = Dataset.from_dict({"image": [fake_line("z")]})                      # no text column
    tds = TextlineContrastiveDataset([a, b, u], img_h=48, img_w=800, augment=True)
    ids = tds.labels
    assert ids[0] == ids[2], "duplicate (after normalize) must share an id"
    assert ids[1] == ids[3], "same text across sources must share an id"
    assert len({ids[0], ids[1], ids[4]}) == 3
    assert ids[5] not in ids[:5] and ids[6] not in ids[:6], "unlabeled rows need unique ids"
    assert tds.num_ids == 5
    v1, v2, tid = tds[0]
    assert v1.shape == v2.shape == (3, 48, 800) and isinstance(tid, int)
    assert any(not torch.equal(*tds[i][:2]) for i in range(len(tds))), "views never differ"
    batch = next(iter(torch.utils.data.DataLoader(tds, batch_size=7)))
    assert batch[0].shape == (7, 3, 48, 800) and batch[2].tolist() == ids
    tds2 = TextlineContrastiveDataset([a, b], augment=False, cross_sample=1.0)
    assert tds2[0][2] == tds2[2][2]
    print("datasets ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.out:
        os.makedirs(args.out, exist_ok=True)
    test_completeness_logic()
    test_render(args.out)
    test_augment(args.out)
    test_datasets()
    print("all ok")
