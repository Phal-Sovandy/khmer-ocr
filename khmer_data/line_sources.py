"""Recognition data: several text-line datasets combined at LOAD time (nothing is copied or merged on disk).

A config points at one shared recipe, so every experiment sees exactly the same data:

    data:
      lines: configs/data/lines_v2.yaml      # recipe: list of sources (see that file)
      # legacy: hf_path: data/built/khmer_lines_v1/splits  (a single saved DatasetDict)

Source types in the recipe:
    hf_splits      a DatasetDict saved with save_to_disk (train/val/test), e.g. data/built/khmer_lines_v1/splits
    split_folders  <path>/<split>/metadata.csv (file_name,text,...) + images next to it, e.g. khmer_hw_ocr_v1.0_gold
    csv            one CSV (file_name,text) + an image dir and NO predefined split: split here by hashing a group
                   key (e.g. the page a crop came from), so all crops of one page land in the same split

Every source keeps its own split (predefined splits are respected, e.g. the gold set's writer-disjoint split).
Then, across sources:
    - text is normalized (same normalize() as labels and metrics), empty labels and labels longer than
      max_graphemes or data.max_label_len (default img_w // 4 = CTC time steps) are dropped,
      missing image files are dropped;
    - leakage: a val/test text that also appears in train (of ANY source) is removed from train, and a test
      text that appears in val is removed from val. Test is never changed.
Result: DatasetDict train/val/test with columns image, text, source. The report (counts, drops, per-split
fingerprints) is saved by scripts/train.py into each run dir as data_report.json.
"""
import csv
import hashlib
import os
import re
from collections import Counter

import yaml

from khmer_data.preprocessing import normalize, split_graphemes

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS = ("train", "val", "test")


def _abs(p):
    return p if os.path.isabs(p) else os.path.join(REPO, p)


def _bucket(key):
    return int(hashlib.sha1(key.encode("utf-8")).hexdigest()[:8], 16) % 10000 / 10000


def _from_rows(rows, source):
    """rows: [(image_path, text)] -> Dataset(image, text, source)."""
    from datasets import Dataset, Image
    ds = Dataset.from_dict({"image": [r[0] for r in rows], "text": [r[1] for r in rows],
                            "source": [source] * len(rows)})
    return ds.cast_column("image", Image())


def _read_csv(path, file_col="file_name", text_col="text"):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [(r[file_col], r[text_col]) for r in csv.DictReader(f)]


def _is_lfs_stub(p):
    """A Git LFS pointer file (repo cloned without `git lfs pull`) instead of the real image."""
    if os.path.getsize(p) > 1024:
        return False
    with open(p, "rb") as f:
        return f.read(40).startswith(b"version https://git-lfs")


def _rows_exist(rows, img_dir, drops):
    out = []
    for fn, t in rows:
        p = os.path.join(img_dir, fn)
        if not os.path.isfile(p):
            drops["missing_image"] += 1
        elif _is_lfs_stub(p):
            drops["git_lfs_stub"] += 1
        else:
            out.append((p, t))
    return out


def _load_source(s, drops):
    """-> {split: Dataset(image, text, source)}"""
    from datasets import Image, load_from_disk
    kind, name = s["type"], s["name"]
    if kind == "hf_splits":
        dd = load_from_disk(_abs(s["path"]))
        out = {}
        for k in SPLITS:
            ds = dd[k]
            keep_src = s.get("keep_source_column", True) and "source" in ds.column_names
            ds = ds.select_columns(["image", "text"] + (["source"] if keep_src else []))
            if not keep_src:
                ds = ds.add_column("source", [name] * len(ds))
            out[k] = ds.cast_column("image", Image())
        return out
    if kind == "split_folders":
        root = _abs(s["path"])
        out = {}
        for k in SPLITS:
            folder = os.path.join(root, (s.get("split_dirs") or {}).get(k, k))
            rows = _read_csv(os.path.join(folder, s.get("csv", "metadata.csv")),
                             s.get("file_col", "file_name"), s.get("text_col", "text"))
            out[k] = _from_rows(_rows_exist(rows, folder, drops), name)
        return out
    if kind == "csv":
        root = _abs(s["path"])
        rows = _read_csv(os.path.join(root, s.get("csv", "labels.csv")),
                         s.get("file_col", "file_name"), s.get("text_col", "text"))
        rows = _rows_exist(rows, os.path.join(root, s.get("image_dir", "")), drops)
        if len(rows) == 0:
            raise RuntimeError(f"source {name}: no images found under {root}"
                               + (" (only Git LFS stubs: run `git lfs pull` inside it)" if drops["git_lfs_stub"] else ""))
        rx = re.compile(s["group_regex"]) if s.get("group_regex") else None
        fr = s.get("split", {"val": 0.1, "test": 0.1})
        parts = {k: [] for k in SPLITS}
        for p, t in rows:
            fn = os.path.basename(p)
            m = rx.match(fn) if rx else None
            if rx and not m:
                drops["ungrouped_kept_as_own_group"] += 1   # not dropped: warns that group_regex missed it
            g = m.group(1) if m else fn             # group key: the page, so its crops stay together
            b = _bucket(f"{name}/{g}")
            parts["test" if b < fr["test"] else "val" if b < fr["test"] + fr["val"] else "train"].append((p, t))
        return {k: _from_rows(v, name) for k, v in parts.items()}
    raise ValueError(f"unknown source type {kind!r} for {name}")


def _clean(ds, max_len, drops):
    if len(ds) == 0:                       # map() on an empty dataset adds no columns
        return ds
    def prep(b):
        t = [normalize(x) if isinstance(x, str) else "" for x in b["text"]]
        return {"text": t, "_n": [len(split_graphemes(x)) for x in t]}
    ds = ds.map(prep, batched=True, batch_size=512, desc=None)
    n = len(ds)
    ds = ds.filter(lambda b: [g > 0 for g in b["_n"]], batched=True)
    drops["empty_label"] += n - len(ds)
    n = len(ds)
    ds = ds.filter(lambda b: [g <= max_len for g in b["_n"]], batched=True)
    drops["label_too_long"] += n - len(ds)
    return ds.remove_columns("_n")


def _drop_texts(ds, texts):
    keep = [i for i, t in enumerate(ds["text"]) if t not in texts]
    return ds.select(keep), len(ds) - len(keep)


def _fingerprint(ds):
    rows = sorted(f"{s}\t{t}" for s, t in zip(ds["source"], ds["text"]))
    return hashlib.sha1("\n".join(rows).encode("utf-8")).hexdigest()


def load_recipe(d):
    p = d["lines"]
    if isinstance(p, (list, dict)):
        return p if isinstance(p, dict) else {"sources": p}
    with open(_abs(p), encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_lines(d, return_report=False, verbose=True):
    """d = cfg["data"]. Returns DatasetDict(train/val/test: image, text, source) [, report]."""
    from datasets import DatasetDict, concatenate_datasets, load_from_disk
    if "lines" not in d:                                  # legacy: one saved DatasetDict
        dd = load_from_disk(_abs(d["hf_path"]))
        if any("source" not in dd[k].column_names for k in dd):
            dd = DatasetDict({k: v.add_column("source", [d["hf_path"]] * len(v))
                              if "source" not in v.column_names else v for k, v in dd.items()})
        rep = {"recipe": None, "hf_path": d["hf_path"], "per_split": {k: len(v) for k, v in dd.items()}}
        return (dd, rep) if return_report else dd

    rec = load_recipe(d)
    # length cap: CTC needs label <= time steps (img_w // 4). A model without that limit (TrOCR) sets
    # data.max_label_len to the CTC configs' value, so it trains and is tested on exactly the same lines.
    max_len = min(rec.get("max_graphemes") or 10 ** 9, d.get("max_label_len") or d["img_w"] // 4)
    drops = Counter()
    per_source = {}
    parts = {k: [] for k in SPLITS}
    for s in rec["sources"]:
        if s.get("enabled", True) is False:
            continue
        sd = Counter()
        got = _load_source(s, sd)
        for k in SPLITS:
            ds = _clean(got[k], max_len, sd)
            parts[k].append(ds)
        per_source[s["name"]] = {"rows": {k: sum(len(x) for x in parts[k][-1:]) for k in SPLITS},
                                 "dropped": dict(sd)}
        drops.update(sd)
    dd = {k: concatenate_datasets(v) for k, v in parts.items()}

    # cross-source leakage: test is fixed; remove its texts from val and train, then val texts from train
    test_t = set(dd["test"]["text"])
    dd["val"], n_val = _drop_texts(dd["val"], test_t)
    dd["train"], n_tr = _drop_texts(dd["train"], test_t | set(dd["val"]["text"]))
    drops["val_text_in_test"] += n_val
    drops["train_text_in_val_or_test"] += n_tr

    dd = DatasetDict(dd)
    rep = {"recipe": d["lines"] if isinstance(d["lines"], str) else "inline",
           "version": rec.get("version"), "max_graphemes": max_len,
           "per_split": {k: len(v) for k, v in dd.items()},
           "per_source_per_split": {k: dict(Counter(v["source"])) for k, v in dd.items()},
           "sources": per_source, "dropped": dict(drops),
           "fingerprint": {k: _fingerprint(v) for k, v in dd.items()}}
    if verbose:
        print(f"data {rep['version'] or rep['recipe']}: " +
              ", ".join(f"{k} {n}" for k, n in rep["per_split"].items()) +
              (f" | dropped {dict(drops)}" if drops else ""))
    return (dd, rep) if return_report else dd
