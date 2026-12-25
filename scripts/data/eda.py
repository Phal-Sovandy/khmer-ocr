"""EDA for the built HF line dataset: image sizes, aspect ratios, label lengths, vocab coverage,
and a table of candidate img_w values so the config can be picked from data instead of guessed.

    python scripts/data/eda.py --config configs/A1/train.yaml [--plots experiments/eda]
"""
import argparse
import io, os, sys
from collections import Counter

import numpy as np
import yaml
from datasets import Image as HFImage, load_from_disk
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
sys.path.insert(0, ROOT)
from khmer_data.preprocessing import tokenize

PCTS = [50, 90, 95, 99, 99.9, 100]
CANDIDATE_W = [256, 320, 400, 480, 560, 640, 800, 960, 1100, 1280]


def image_size(im):
    """(w, h) from the file header only, no full decode."""
    src = io.BytesIO(im["bytes"]) if im.get("bytes") else im["path"]
    with Image.open(src) as f:
        return f.size


def ctc_min_steps(units):
    """CTC needs T >= L + (number of adjacent repeats), since repeats need a blank between them."""
    return len(units) + sum(a == b for a, b in zip(units, units[1:]))


def pct_row(name, x):
    vals = np.percentile(x, PCTS)
    return f"  {name:<22}" + "".join(f"{v:>9.1f}" for v in vals) + f"   mean {np.mean(x):.1f}"


def split_stats(ds, unit, img_h):
    ds = ds.cast_column("image", HFImage(decode=False))
    sizes = np.array([image_size(im) for im in ds["image"]], dtype=np.float64)
    w, h = sizes[:, 0], sizes[:, 1]
    units = [tokenize(t, unit) for t in ds["text"]]
    return {
        "w": w, "h": h, "aspect": w / h,
        "scaled_w": np.round(w * img_h / h),          # width after resizing to img_h, as image_to_tensor does
        "n_units": np.array([len(u) for u in units]),
        "ctc_steps": np.array([ctc_min_steps(u) for u in units]),
        "units": units,
        "texts": ds["text"],
        "source": ds["source"] if "source" in ds.column_names else ["?"] * len(ds),
    }


def report_split(name, s, img_h, img_w):
    n = len(s["w"])
    T = img_w // 4
    print(f"\n=== {name}: {n} rows ===")
    print(f"  {'percentile':<22}" + "".join(f"{p:>9}" for p in PCTS))
    print(pct_row("orig width px", s["w"]))
    print(pct_row("orig height px", s["h"]))
    print(pct_row("aspect (w/h)", s["aspect"]))
    print(pct_row(f"width @ h={img_h}", s["scaled_w"]))
    print(pct_row("label length", s["n_units"]))
    print(pct_row("CTC min steps", s["ctc_steps"]))

    squashed = s["scaled_w"] > img_w
    too_long = s["ctc_steps"] > T
    pad = 1 - np.minimum(s["scaled_w"], img_w) / img_w
    print(f"\n  current config {img_h}x{img_w} (T={T} CTC steps):")
    print(f"    squashed (wider than {img_w}px):   {squashed.sum():>7}  ({squashed.mean():.2%})")
    print(f"    label too long for CTC:       {too_long.sum():>7}  ({too_long.mean():.2%})")
    print(f"    avg padding per image:        {pad.mean():.1%}")
    print(f"    tiny images (h < {img_h}px, upscaled): {(s['h'] < img_h).sum()}  ({(s['h'] < img_h).mean():.2%})")

    # density: px of scaled width per label unit. Very low = label probably doesn't match image
    dens = s["scaled_w"] / np.maximum(s["n_units"], 1)
    print(pct_row("px per unit @ h", dens).replace("  px", "\n  px"))

    by_src = Counter(s["source"])
    if len(by_src) > 1:
        print("\n  per source:")
        for src, c in by_src.most_common():
            m = np.array([x == src for x in s["source"]])
            print(f"    {src:<45} {c:>7}  med w@h {np.median(s['scaled_w'][m]):>6.0f}  "
                  f"p99 w@h {np.percentile(s['scaled_w'][m], 99):>6.0f}  "
                  f"med len {np.median(s['n_units'][m]):>4.0f}  max len {s['n_units'][m].max():>4}")
    return dens


def width_table(s, img_h):
    print(f"\n=== candidate img_w (train, h={img_h}) ===")
    print(f"  {'img_w':>6} {'T':>5} {'squashed':>10} {'label>T':>10} {'avg pad':>9} {'tokens':>7}")
    for W in CANDIDATE_W:
        T = W // 4
        sq = (s["scaled_w"] > W).mean()
        lt = (s["ctc_steps"] > T).mean()
        pad = (1 - np.minimum(s["scaled_w"], W) / W).mean()
        print(f"  {W:>6} {T:>5} {sq:>10.2%} {lt:>10.2%} {pad:>9.1%} {(img_h // 4) * T:>7}")
    p99 = np.percentile(s["scaled_w"], 99)
    need_T = np.percentile(s["ctc_steps"], 99.9)
    rec = max(p99, need_T * 4)
    rec = int(np.ceil(rec / 32) * 32)
    print(f"\n  suggestion: img_w ~ {rec}  (covers p99 width {p99:.0f}px and p99.9 CTC steps {need_T:.0f})")


def vocab_report(splits, unit):
    train_units = Counter(u for us in splits["train"]["units"] for u in us)
    print(f"\n=== vocab ({unit}) ===")
    print(f"  train vocab size: {len(train_units)}")
    singletons = [u for u, c in train_units.items() if c == 1]
    print(f"  units seen once in train: {len(singletons)}  e.g. {singletons[:15]}")
    print(f"  most common: {train_units.most_common(20)}")
    non_khmer = Counter({u: c for u, c in train_units.items()
                         if not any(0x1780 <= ord(ch) <= 0x17FF or 0x19E0 <= ord(ch) <= 0x19FF for ch in u)})
    print(f"  non-Khmer units ({len(non_khmer)}): {non_khmer.most_common(40)}")
    for name in ("val", "test"):
        if name not in splits:
            continue
        units = [u for us in splits[name]["units"] for u in us]
        oov = [u for u in units if u not in train_units]
        lines_oov = sum(any(u not in train_units for u in us) for us in splits[name]["units"])
        print(f"  {name}: OOV units {len(oov)}/{len(units)} ({len(oov) / max(len(units), 1):.2%}), "
              f"lines with OOV {lines_oov}/{len(splits[name]['units'])}, "
              f"distinct OOV {len(set(oov))} e.g. {list(Counter(oov))[:10]}")


def _label(s, i):
    """Label text for printing; CADT gold labels are course-only, so they are never printed."""
    if s.get("source") is not None and s["source"][i] == "cadt_gold":
        return "<cadt_gold label not shown>"
    return repr(s["texts"][i][:60])


def outliers(s, dens, k=10):
    print(f"\n=== outliers (train) — worth eyeballing ===")
    order = np.argsort(-s["scaled_w"])[:k]
    print("  widest after resize:")
    for i in order:
        print(f"    #{i:<7} {int(s['w'][i])}x{int(s['h'][i])} -> w {int(s['scaled_w'][i])}  len {s['n_units'][i]}  {_label(s, i)}")
    print("  longest labels:")
    for i in np.argsort(-s["n_units"])[:k]:
        print(f"    #{i:<7} len {s['n_units'][i]}  w@h {int(s['scaled_w'][i])}  {_label(s, i)}")
    print("  suspicious density (very few px per unit -> label/image mismatch?):")
    for i in np.argsort(dens)[:k]:
        print(f"    #{i:<7} {dens[i]:.1f} px/unit  w@h {int(s['scaled_w'][i])}  len {s['n_units'][i]}  {_label(s, i)}")
    print("  suspicious density (very many px per unit -> missing text in label?):")
    for i in np.argsort(-dens)[:k]:
        print(f"    #{i:<7} {dens[i]:.1f} px/unit  w@h {int(s['scaled_w'][i])}  len {s['n_units'][i]}  {_label(s, i)}")


def plots(s, img_h, img_w, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out, exist_ok=True)
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    ax[0, 0].hist(s["scaled_w"], bins=100)
    ax[0, 0].axvline(img_w, color="r", ls="--", label=f"img_w={img_w}")
    ax[0, 0].set_title(f"width after resize to h={img_h}")
    ax[0, 0].legend()
    ax[0, 1].hist(s["n_units"], bins=100)
    ax[0, 1].axvline(img_w // 4, color="r", ls="--", label=f"T={img_w // 4}")
    ax[0, 1].set_title("label length")
    ax[0, 1].legend()
    ax[1, 0].hist(s["h"], bins=100)
    ax[1, 0].axvline(img_h, color="r", ls="--", label=f"img_h={img_h}")
    ax[1, 0].set_title("original height px")
    ax[1, 0].legend()
    ax[1, 1].scatter(s["n_units"], s["scaled_w"], s=2, alpha=0.3)
    ax[1, 1].axhline(img_w, color="r", ls="--")
    ax[1, 1].axvline(img_w // 4, color="r", ls="--")
    ax[1, 1].set_xlabel("label length")
    ax[1, 1].set_ylabel(f"width @ h={img_h}")
    ax[1, 1].set_title("length vs width")
    fig.tight_layout()
    path = os.path.join(out, "eda_train.png")
    fig.savefig(path, dpi=120)
    print(f"\nplots saved to {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/A1/train.yaml")
    ap.add_argument("--hf_path", default=None, help="override data.hf_path from the config")
    ap.add_argument("--plots", default=None, help="directory to save histograms (needs matplotlib)")
    ap.add_argument("--limit", type=int, default=None, help="only look at the first N rows per split")
    a = ap.parse_args()

    d = yaml.safe_load(open(a.config))["data"]
    img_h, img_w, unit = d["img_h"], d["img_w"], d["unit"]
    if a.hf_path:
        dd = load_from_disk(a.hf_path)
    else:                                   # the recognition data recipe (all sources, combined at load time)
        from khmer_data.line_sources import load_lines
        dd = load_lines(d)

    splits = {}
    for name in dd:
        ds = dd[name] if not a.limit else dd[name].select(range(min(a.limit, len(dd[name]))))
        splits[name] = split_stats(ds, unit, img_h)
        dens = report_split(name, splits[name], img_h, img_w)
        if name == "train":
            train_dens = dens

    width_table(splits["train"], img_h)
    vocab_report(splits, unit)
    outliers(splits["train"], train_dens)
    if a.plots:
        plots(splits["train"], img_h, img_w, a.plots)


if __name__ == "__main__":
    main()
