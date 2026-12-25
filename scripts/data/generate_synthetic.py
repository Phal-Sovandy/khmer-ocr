"""Synthetic Khmer data for contrastive pretraining (next steps B/C) (recognition only).

  python scripts/data/generate_synthetic.py --mode graphemes     # -> data/built/synth_graphemes_v1
  python scripts/data/generate_synthetic.py --mode lines         # -> data/built/synth_lines_v1
  options: --config configs/data/synth_v1.yaml  --out DIR  --limit N  --save-samples N
           --allow-basic-layout

graphemes: every grapheme cluster of a list (default: the Khmer units of the TRAIN split, via
  khmer_data.preprocessing.split_graphemes, plus optionally all units of a vocab.json) is rendered
  with every usable font x `variants_per_font` variants (size, weight, ink, paper, blur, noise) on
  a canvas of height `canvas_h`. A cluster is a base consonant + (coeng + consonant)* + vowels and
  signs, never a lone code point, so a crop always shows the complete visual grapheme.
  Completeness is checked on the clean ink mask BEFORE any background/noise is added:
    - "notdef":  the font lacks a code point (fontTools cmap check if fontTools is installed,
                 otherwise each code point is rendered and compared with the font's .notdef glyph)
    - "empty":   nothing was drawn
    - "clipped": ink touches the canvas border (the scratch canvas has generous margins, so this
                 only fires on a real overflow; the final crop is re-checked the same way)
  Output: HF dataset (save_to_disk) with columns image, grapheme, font + report.json.

lines: text lines from the TRAIN split (default) and/or plain-text corpus files (split into chunks
  of `chunk_graphemes` graphemes, broken at spaces when possible), each rendered `renders_per_text`
  times with random font/size/paper/ink/blur/noise/contrast and slight rotation, shear and
  perspective. Leakage guard: any line whose normalized text equals a val/test line, or contains a
  val/test line of >= `min_heldout_graphemes` graphemes, is dropped (counted in report.json).
  Output: HF dataset with columns image, text, font + report.json.

KHMER SHAPING / libraqm: Khmer needs complex text layout (coeng + consonant -> subscript form,
  pre-base vowels such as U+17C1..U+17C3 drawn left of the base, mark stacking). Pillow only does
  that with its RAQM layout engine (libraqm + FriBiDi + HarfBuzz). With the BASIC engine the output
  looks plausible but is WRONG (subscripts drawn as visible coeng signs next to the base, vowels in
  logical order). The script checks PIL.features.check("raqm") and refuses to run without it unless
  --allow-basic-layout is passed (only useful for smoke tests).
  Getting raqm: recent Pillow wheels ship raqm support but need a FriBiDi DLL at runtime on
  Windows (fribidi-0.dll on PATH or next to python.exe, e.g. from MSYS2 mingw-w64-x86_64-fribidi);
  on Linux `apt install libraqm0` (or libfribidi0) then reinstall Pillow; conda-forge `pillow` +
  `libraqm` also works. Check: python -c "from PIL import features; print(features.check('raqm'))"

Fonts: `fonts` in the yaml is a list of paths/globs (Windows Khmer fonts by default + the repo's
  optional fonts/ directory where Noto Sans/Serif Khmer, Battambang, Hanuman, Kantumruy, ... can be
  dropped). Fonts that cannot render a basic Khmer probe string are skipped and listed in the
  report. Optional dependency: fonttools (exact cmap checks); without it the notdef fallback is used.
"""
import argparse, glob, io, json, os, random, sys
from collections import Counter

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFilter, ImageFont, features

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
sys.path.insert(0, REPO)
from khmer_data.preprocessing import normalize, split_graphemes  # noqa: E402
from khmer_data.augmentation import _affine, _perspective  # noqa: E402

try:
    from fontTools.ttLib import TTFont
except ImportError:                       # optional
    TTFont = None

IGNORABLE = set(map(ord, "​‌‍﻿  "))
PROBE = "ក្រុម"      # ក្រុម: base, subscript, vowel
NOTDEF_PROBE = "\U0010FFFD"                    # never mapped -> .notdef


def is_khmer(unit):
    o = ord(unit[0])
    return 0x1780 <= o <= 0x17FF or 0x19E0 <= o <= 0x19FF


# ----------------------------------------------------------------------------- fonts

class FontBank:
    """Fonts, cached sizes, code-point coverage (fontTools cmap, or notdef-comparison fallback)."""

    def __init__(self, patterns, raqm, exclude=()):
        self.raqm = raqm
        self.layout = ImageFont.Layout.RAQM if raqm else ImageFont.Layout.BASIC
        self._cache, self._cmap, self._cov, self._notdef = {}, {}, {}, {}
        paths, seen = [], set()
        for p in patterns:
            p = p if os.path.isabs(p) else os.path.join(REPO, p)
            for f in sorted(glob.glob(p, recursive=True)):
                key = os.path.normcase(os.path.abspath(f))
                if key not in seen and not any(x.lower() in f.lower() for x in exclude):
                    seen.add(key)
                    paths.append(f)
        self.paths, self.rejected = [], {}
        for f in paths:
            try:
                self.get(f, 32)
            except OSError as e:
                self.rejected[f] = f"unreadable: {e}"
                continue
            missing = self.missing(f, PROBE)
            if missing:
                self.rejected[f] = f"no Khmer coverage (missing {missing})"
            else:
                self.paths.append(f)

    @staticmethod
    def name(path):
        return os.path.basename(path)

    def get(self, path, size):
        k = (path, int(size))
        if k not in self._cache:
            self._cache[k] = ImageFont.truetype(path, int(size), layout_engine=self.layout)
        return self._cache[k]

    def _glyph_mask(self, path, ch, size=40):
        font = self.get(path, size)
        im = Image.new("L", (size * 4, size * 4), 0)
        ImageDraw.Draw(im).text((size, size * 3), ch, font=font, fill=255, anchor="ls")
        return np.asarray(im)

    def has_cp(self, path, cp):
        if cp in IGNORABLE:
            return True
        if TTFont is not None:
            if path not in self._cmap:
                try:
                    tt = TTFont(path, lazy=True, fontNumber=0)
                    self._cmap[path] = set(tt.getBestCmap() or {})
                    tt.close()
                except Exception:
                    self._cmap[path] = None
            if self._cmap[path] is not None:
                return cp in self._cmap[path]
        k = (path, cp)                        # fallback: compare against the .notdef rendering
        if k not in self._cov:
            if path not in self._notdef:
                self._notdef[path] = self._glyph_mask(path, NOTDEF_PROBE)
            g = self._glyph_mask(path, chr(cp))
            self._cov[k] = bool(g.any()) and not np.array_equal(g, self._notdef[path])
        return self._cov[k]

    def missing(self, path, text):
        return [f"U+{ord(c):04X}" for c in dict.fromkeys(text) if not self.has_cp(path, ord(c))]

    def covering(self, text):
        return [p for p in self.paths if not self.missing(p, text)]


# ----------------------------------------------------------------------------- rendering

def draw_mask(font, text, raqm, stroke=0):
    """Clean ink mask (L, ink=255) of `text` on a scratch canvas with margins of >= 1 em on every
    side, so a correct render can never touch the border. Baseline at y = 2 em."""
    size = font.size
    kw = {"language": "km"} if raqm else {}
    try:
        tw = int(ImageDraw.Draw(Image.new("L", (1, 1))).textlength(text, font=font, **kw))
    except (TypeError, KeyError, ValueError):
        kw = {}
        tw = int(ImageDraw.Draw(Image.new("L", (1, 1))).textlength(text, font=font))
    w, h = tw + 3 * size + 2 * stroke, 4 * size
    im = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(im)
    try:
        d.text((int(1.5 * size), 2 * size), text, font=font, fill=255, anchor="ls",
               stroke_width=stroke, stroke_fill=255, **kw)
    except (TypeError, KeyError, ValueError):
        d.text((int(1.5 * size), 2 * size), text, font=font, fill=255, anchor="ls",
               stroke_width=stroke, stroke_fill=255)
    return im


def ink_bbox(mask, thr=40):
    a = np.asarray(mask) > thr
    ys, xs = np.where(a.any(1))[0], np.where(a.any(0))[0]
    if not len(xs):
        return None
    return int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1


def check_complete(mask, margin=1, thr=40):
    """None if the ink is complete, else the rejection reason ("empty" / "clipped").
    "clipped" = some ink lies within `margin` px of the canvas border, i.e. may have been cut."""
    box = ink_bbox(mask, thr)
    if box is None:
        return "empty"
    w, h = mask.size
    x0, y0, x1, y1 = box
    if x0 < margin or y0 < margin or x1 > w - margin or y1 > h - margin:
        return "clipped"
    return None


def place(mask, canvas_h, rng, baseline_frac, margin_x):
    """Cut a window of height canvas_h from the scratch mask containing the whole ink box, with the
    baseline near baseline_frac*canvas_h when it fits (shifted minimally otherwise).
    Returns None if the ink is taller than the canvas allows (caller shrinks the font)."""
    box = ink_bbox(mask)
    x0, y0, x1, y1 = box
    pad = 2
    if y1 - y0 > canvas_h - 2 * pad:
        return None
    base_y = mask.size[1] // 2                       # draw_mask puts the baseline at 2 em = h/2
    top = base_y - int(round(baseline_frac * canvas_h))
    top = min(max(top, y1 + pad - canvas_h), y0 - pad)
    l = max(0, x0 - rng.randint(*margin_x))
    r = min(mask.size[0], x1 + rng.randint(*margin_x))
    return mask.crop((l, top, r, top + canvas_h))


def paper(size, rng, cfg):
    """Light paper: base tone + optional tint, lighting gradient and low-frequency texture."""
    w, h = size
    lo, hi = cfg.get("paper_level", [200, 255])
    base = rng.uniform(lo, hi)
    tint = np.array([rng.uniform(-8, 8) for _ in range(3)]) if rng.random() < 0.5 else np.zeros(3)
    a = np.full((h, w, 3), base, np.float32) + tint
    if rng.random() < 0.5:                                    # lighting gradient
        g = np.linspace(0, rng.uniform(-25, 25), w if rng.random() < 0.7 else h, dtype=np.float32)
        a += g[None, :, None] if g.shape[0] == w else g[:, None, None]
    if rng.random() < 0.6:                                    # blotchy texture
        sw, sh = max(2, w // rng.randint(8, 30)), max(2, h // rng.randint(4, 12))
        tex = Image.fromarray((np.random.default_rng(rng.getrandbits(32)).random((sh, sw)) * 255)
                              .astype("uint8")).resize((w, h), Image.BICUBIC)
        a += (np.asarray(tex, np.float32)[..., None] / 255 - 0.5) * rng.uniform(5, 25)
    return a


def compose(mask, rng, cfg):
    """Ink mask -> RGB image on paper with ink colour/opacity, blur, noise, contrast."""
    m = np.asarray(mask, np.float32)[..., None] / 255
    bg = paper(mask.size, rng, cfg)
    if rng.random() < 0.6:
        ink = np.array([rng.uniform(0, 60)] * 3, np.float32)            # black / grey pencil
    else:
        ink = np.array([rng.uniform(0, 50), rng.uniform(0, 60), rng.uniform(80, 160)], np.float32)
    m = m * rng.uniform(0.75, 1.0)
    img = Image.fromarray((bg * (1 - m) + ink * m).clip(0, 255).astype("uint8"))
    if rng.random() < cfg.get("p_blur", 0.3):
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, cfg.get("max_blur", 1.0))))
    if rng.random() < cfg.get("p_noise", 0.4):
        a = np.asarray(img, np.float32)
        a += np.random.default_rng(rng.getrandbits(32)).normal(0, rng.uniform(2, cfg.get("max_noise", 10)), a.shape)
        img = Image.fromarray(a.clip(0, 255).astype("uint8"))
    if rng.random() < cfg.get("p_contrast", 0.5):
        a = np.asarray(img, np.float32)
        c = rng.uniform(*cfg.get("contrast", [0.6, 1.2]))
        img = Image.fromarray(((a - a.mean()) * c + a.mean()).clip(0, 255).astype("uint8"))
    return img


def geometric(img, rng, cfg):
    """Slight rotation / shear / perspective. All three expand or pad first: nothing is cut."""
    fill = tuple(int(v) for v in np.median(np.asarray(img).reshape(-1, 3)[:200], 0))
    if rng.random() < cfg.get("p_affine", 0.5):
        random.seed(rng.getrandbits(32))                  # augmentation helpers use `random`
        img = _affine(img, fill, cfg.get("max_rot", 2.0), cfg.get("max_shear", 0.25))
    if rng.random() < cfg.get("p_perspective", 0.3):
        random.seed(rng.getrandbits(32))
        img = _perspective(img, fill, cfg.get("perspective", 0.03))
    return img


def render_unit(fonts, path, text, rng, cfg, size, stroke=0):
    """-> (clean mask window, reason). Shrinks the font (up to 3x) if the ink is too tall."""
    canvas_h = cfg["canvas_h"]
    for _ in range(4):
        mask = draw_mask(fonts.get(path, size), text, fonts.raqm, stroke)
        reason = check_complete(mask)
        if reason:
            return None, reason
        win = place(mask, canvas_h, rng, cfg.get("baseline_frac", 0.6), cfg.get("margin_x", [2, 8]))
        if win is not None:
            reason = check_complete(win)
            return (None, reason) if reason else (win, None)
        size = max(6, int(size * 0.88))
    return None, "too_tall"


def png(img):
    b = io.BytesIO()
    img.save(b, format="PNG")
    return {"bytes": b.getvalue(), "path": None}


# ----------------------------------------------------------------------------- sources

def load_splits(cfg):
    """Train/val/test of the recognition data (configs/data/lines_v2.yaml), combined at load time."""
    if cfg.get("lines"):
        sys.path.insert(0, REPO)
        from khmer_data.line_sources import load_lines
        return load_lines({"lines": cfg["lines"], "img_w": cfg.get("img_w", 1100)})
    from datasets import load_from_disk
    p = cfg.get("splits_path")                            # legacy: one saved DatasetDict
    if not p:
        return None
    p = p if os.path.isabs(p) else os.path.join(REPO, p)
    if not os.path.exists(p):
        print(f"[warn] splits not found at {p}")
        return None
    return load_from_disk(p)


def split_texts(dd, name):
    if dd is None or name not in dd:
        return []
    return [normalize(t) for t in dd[name].select_columns(["text"])["text"] if isinstance(t, str)]


def grapheme_list(cfg, dd):
    g = cfg["graphemes"]
    units = Counter()
    if g.get("from_train", True):
        for t in split_texts(dd, "train"):
            units.update(split_graphemes(t))
    if g.get("vocab_json"):
        p = g["vocab_json"] if os.path.isabs(g["vocab_json"]) else os.path.join(REPO, g["vocab_json"])
        units.update(json.load(open(p, encoding="utf-8"))["units"])
    units.update(g.get("extra") or [])
    keep_other = g.get("include_non_khmer", False)
    return sorted(u for u in units if u.strip() and (keep_other or is_khmer(u)))


def corpus_chunks(paths, lo, hi, rng, limit):
    out = []
    for p in paths:
        p = p if os.path.isabs(p) else os.path.join(REPO, p)
        with open(p, encoding="utf-8") as f:
            for line in f:
                gs = split_graphemes(normalize(line))
                i = 0
                while i < len(gs):
                    n = rng.randint(lo, hi)
                    j = min(len(gs), i + n)
                    if j < len(gs):                           # prefer a break at a space
                        sp = [k for k in range(max(i + lo, j - 10), min(len(gs), j + 10)) if gs[k] == " "]
                        if sp:
                            j = min(sp, key=lambda k: abs(k - (i + n)))
                    t = "".join(gs[i:j]).strip()
                    if len(split_graphemes(t)) >= max(2, lo // 2):
                        out.append(t)
                    i = j + (1 if j < len(gs) and gs[j] == " " else 0)
                    if limit and len(out) >= limit:
                        return out
    return out


# ----------------------------------------------------------------------------- modes

def write(rows, features, out, report, n_samples):
    from datasets import Dataset
    os.makedirs(out, exist_ok=True)
    if n_samples:
        sd = os.path.join(out, "samples")
        os.makedirs(sd, exist_ok=True)
        for k, r in enumerate(rows[:n_samples]):
            with open(os.path.join(sd, f"{k:04d}.png"), "wb") as f:
                f.write(r["image"]["bytes"])
    cols = {c: [r[c] for r in rows] for c in features}
    ds = Dataset.from_dict(cols, features=features)
    ds.save_to_disk(out)
    report["rows"] = len(ds)
    json.dump(report, open(os.path.join(out, "report.json"), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in report.items() if k != "per_grapheme"}, indent=1, ensure_ascii=False))
    print(f"saved {len(ds)} rows -> {out}")


def run_graphemes(cfg, fonts, rng, a):
    from datasets import Features, Image as HFImage, Value
    g = cfg["graphemes"]
    gl = grapheme_list(cfg, load_splits(cfg))
    if a.limit:
        gl = gl[:a.limit]
    rcfg = dict(cfg.get("render", {}), **g)
    rows, rej, used = [], Counter(), Counter()
    per_g = {}
    for gi, gr in enumerate(gl):
        ok_fonts = 0
        for path in fonts.paths:
            if fonts.missing(path, gr):
                rej["notdef"] += g["variants_per_font"]
                continue
            ok_fonts += 1
            for _ in range(g["variants_per_font"]):
                size = int(g["canvas_h"] * rng.uniform(*g["size_frac"]))
                stroke = 1 if rng.random() < g.get("p_bold", 0.15) else 0
                win, reason = render_unit(fonts, path, gr, rng, rcfg, size, stroke)
                if reason:
                    rej[reason] += 1
                    continue
                rows.append({"image": png(compose(win, rng, rcfg)), "grapheme": gr,
                             "font": fonts.name(path)})
                used[fonts.name(path)] += 1
        per_g[gr] = ok_fonts
        if (gi + 1) % 200 == 0:
            print(f"{gi + 1}/{len(gl)} graphemes, {len(rows)} images")
    report = {"mode": "graphemes", "graphemes": len(gl),
              "graphemes_without_any_font": [x for x, n in per_g.items() if n == 0],
              "rejected": dict(rej), "images_per_font": dict(used),
              "fonts_used": [fonts.name(p) for p in fonts.paths], "fonts_rejected": fonts.rejected,
              "raqm": fonts.raqm, "fonttools": TTFont is not None, "config": g}
    feats = Features({"image": HFImage(), "grapheme": Value("string"), "font": Value("string")})
    write(rows, feats, a.out or g["out_dir"], report, a.save_samples)


def run_lines(cfg, fonts, rng, a):
    from datasets import Features, Image as HFImage, Value
    L = cfg["lines"]
    dd = load_splits(cfg)
    texts = []
    if L.get("from_train", True):
        texts += split_texts(dd, "train")
    lo, hi = L["chunk_graphemes"]
    texts += corpus_chunks(L.get("corpus_files") or [], lo, hi, rng, L.get("max_corpus_lines"))
    texts = list(dict.fromkeys(t for t in texts if t))
    if a.limit:
        texts = texts[:a.limit]

    heldout = set(split_texts(dd, "val")) | set(split_texts(dd, "test"))
    min_g = L.get("min_heldout_graphemes", 4)
    long_heldout = [h for h in heldout if len(split_graphemes(h)) >= min_g]
    rej = Counter()
    clean = []
    for t in texts:
        if t in heldout:
            rej["heldout_exact"] += 1
        elif L.get("drop_containing_heldout", True) and any(h in t for h in long_heldout):
            rej["heldout_contained"] += 1
        else:
            clean.append(t)
    print(f"{len(clean)} texts after leakage filter ({dict(rej)}), {len(heldout)} held-out lines")

    rcfg = dict(cfg.get("render", {}), **L)
    rows, used = [], Counter()
    for k, t in enumerate(clean):
        cands = fonts.covering(t)
        if not cands:
            rej["no_font_coverage"] += 1
            continue
        for _ in range(L["renders_per_text"]):
            path = rng.choice(cands)
            size = rng.randint(*L["font_size"])
            stroke = 1 if rng.random() < L.get("p_bold", 0.2) else 0
            rcfg["canvas_h"] = int(size * rng.uniform(*L["canvas_h_per_size"]))
            win, reason = render_unit(fonts, path, t, rng, rcfg, size, stroke)
            if reason:
                rej[reason] += 1
                continue
            img = geometric(compose(win, rng, rcfg), rng, rcfg)
            rows.append({"image": png(img), "text": t, "font": fonts.name(path)})
            used[fonts.name(path)] += 1
        if (k + 1) % 1000 == 0:
            print(f"{k + 1}/{len(clean)} texts, {len(rows)} images")
    report = {"mode": "lines", "texts_in": len(texts), "texts_rendered": len({r["text"] for r in rows}),
              "rejected": dict(rej), "images_per_font": dict(used),
              "fonts_used": [fonts.name(p) for p in fonts.paths], "fonts_rejected": fonts.rejected,
              "raqm": fonts.raqm, "fonttools": TTFont is not None,
              "config": {k: v for k, v in L.items() if k != "canvas_h"}}
    feats = Features({"image": HFImage(), "text": Value("string"), "font": Value("string")})
    write(rows, feats, a.out or L["out_dir"], report, a.save_samples)


def check_raqm(allow_basic):
    if features.check("raqm"):
        return True
    bar = "!" * 78
    print(f"{bar}\n  Pillow has NO libraqm support: Khmer would be rendered WITHOUT shaping\n"
          f"  (subscripts / pre-base vowels wrong). See this script's docstring to install it.\n"
          f"{bar}", file=sys.stderr)
    if not allow_basic:
        print("Stopping. Pass --allow-basic-layout to render anyway (smoke tests only).", file=sys.stderr)
        sys.exit(2)
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=["graphemes", "lines"], required=True)
    ap.add_argument("--config", default=os.path.join(REPO, "configs", "data", "synth_v1.yaml"))
    ap.add_argument("--out", default=None, help="override the output dir from the yaml")
    ap.add_argument("--limit", type=int, default=None, help="first N graphemes / texts (smoke test)")
    ap.add_argument("--save-samples", type=int, default=20, help="also write the first N PNGs to OUT/samples")
    ap.add_argument("--allow-basic-layout", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    if a.out is None:
        sec = cfg["graphemes" if a.mode == "graphemes" else "lines"]
        sec["out_dir"] = sec["out_dir"] if os.path.isabs(sec["out_dir"]) else os.path.join(REPO, sec["out_dir"])
    raqm = check_raqm(a.allow_basic_layout)
    fonts = FontBank(cfg["fonts"], raqm, cfg.get("exclude_fonts") or [])
    print(f"raqm={raqm} fontTools={TTFont is not None} fonts={[fonts.name(p) for p in fonts.paths]}")
    if fonts.rejected:
        print("fonts skipped:", json.dumps(fonts.rejected, indent=1))
    if not fonts.paths:
        sys.exit("No usable Khmer font found: check `fonts` in the yaml or drop .ttf files into fonts/.")
    rng = random.Random(cfg.get("seed", 0))
    (run_graphemes if a.mode == "graphemes" else run_lines)(cfg, fonts, rng, a)


if __name__ == "__main__":
    main()
