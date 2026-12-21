"""
Build the OCR dataset from the local CV-course release (khmer_hw_ocr_v1.0, imagefolder layout)
and/or Hugging Face sources.

Example data_v1.yaml:

    out_dir: data/khmer_lines_v1
    max_graphemes: 120
    dedup_text: false          # keep false for the course data: repeated sentences are normal
    split_mode: keep           # keep = use the release's writer-disjoint train/val/test
                               # text_hash = re-split everything by hash of the text
    split: {val: 0.1, test: 0.1}   # only used when split_mode: text_hash
    extra_cols: [writer_id, page_id, script, legibility]
    sources:
      - name: cv_course_v1
        data_dir: khmer_hw_ocr_v1.0          # local folder with train/ val/ test/ + metadata.csv
        image_col: image
        text_col: text
      # - name: Thareah/khmer-handwriting     # HF sources still work
      #   image_col: image
      #   text_col: text
      #   splits: [val]
"""
import argparse, hashlib, importlib.util, json, os
from collections import Counter

import yaml
from datasets import DatasetDict, Dataset, Image, Value, concatenate_datasets, load_dataset

SPLIT_ALIASES = {"train": "train", "val": "val", "validation": "val", "dev": "val", "test": "test"}


def load_pre(repo):
    """Load our preprocessing.py by path (it lives in khmer_data/), so nothing shadows Hugging Face's datasets."""
    spec = importlib.util.spec_from_file_location("khmer_pre", os.path.join(repo, "khmer_data", "preprocessing.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def load_source(s, extra_cols):
    """Load one source (local imagefolder or HF hub) into columns: image, text, source, orig_split, + extra_cols."""
    if s.get("data_dir"):
        dd = load_dataset("imagefolder", data_dir=s["data_dir"])          # reads each split's metadata.csv
    else:
        dd = load_dataset(s["name"], revision=s.get("revision"))
    if isinstance(dd, Dataset):
        dd = {"train": dd}
    keys = s.get("splits") or list(dd.keys())

    parts = []
    for k in keys:
        d = dd[k]
        keep = [s["image_col"], s["text_col"]] + [c for c in extra_cols if c in d.column_names]
        d = d.select_columns(keep)
        d = d.rename_columns({s["image_col"]: "image", s["text_col"]: "text"})
        for c in extra_cols:                                               # make columns match across sources
            if c not in d.column_names:
                d = d.add_column(c, [""] * len(d))
            else:
                d = d.cast_column(c, Value("string"))
        d = d.cast_column("image", Image(decode=False))                    # raw bytes/path, so we can hash without decoding
        d = d.add_column("source", [s["name"]] * len(d))
        d = d.add_column("orig_split", [SPLIT_ALIASES.get(k, k)] * len(d))
        parts.append(d)
    ds = concatenate_datasets(parts)
    print(f"{s['name']}: {len(ds)} rows | splits: {dict(Counter(ds['orig_split']))} | sample labels: {ds['text'][:3]}")
    return ds


def sha(b):
    return hashlib.sha1(b).hexdigest()


def image_hash(im):
    """Hash the pixel file's bytes. Local imagefolder gives only a path, so read the file."""
    b = im.get("bytes")
    if b is None and im.get("path") and os.path.isfile(im["path"]):
        with open(im["path"], "rb") as f:
            b = f.read()
    return sha(b) if b else sha((im.get("path") or "").encode())


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(os.path.dirname(here))
    ap.add_argument("--config", default=os.path.join(repo, "configs", "data", "data_self.yaml"))
    ap.add_argument("--repo", default=repo, help="path to the khmer-ocr repo")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    extra = cfg.get("extra_cols", [])
    mode = cfg.get("split_mode", "keep")
    pre = load_pre(a.repo)
    report = {"dropped": Counter()}

    # relative paths in the config are relative to the repo root, not to wherever you run the script from
    for s in cfg["sources"]:
        if s.get("data_dir") and not os.path.isabs(s["data_dir"]):
            s["data_dir"] = os.path.join(a.repo, s["data_dir"])
    if not os.path.isabs(cfg["out_dir"]):
        cfg["out_dir"] = os.path.join(a.repo, cfg["out_dir"])

    ds = concatenate_datasets([load_source(s, extra) for s in cfg["sources"]])
    report["rows_loaded"] = len(ds)

    def prep(batch):
        texts = [pre.normalize(t) if isinstance(t, str) else "" for t in batch["text"]]
        return {"text": texts,
                "img_hash": [image_hash(im) for im in batch["image"]],
                "n_graphemes": [len(pre.split_graphemes(t)) for t in texts]}
    ds = ds.map(prep, batched=True, batch_size=256, desc="normalize + hash")

    n = len(ds)
    ds = ds.filter(lambda b: [g > 0 for g in b["n_graphemes"]], batched=True)
    report["dropped"]["empty_label"] = n - len(ds)
    n = len(ds)
    ds = ds.filter(lambda b: [g <= cfg["max_graphemes"] for g in b["n_graphemes"]], batched=True)
    report["dropped"]["label_too_long"] = n - len(ds)
    n = len(ds)

    seen, keep = set(), []
    for i, h in enumerate(ds["img_hash"]):
        if h not in seen:
            seen.add(h)
            keep.append(i)
    ds = ds.select(keep)
    report["dropped"]["duplicate_image"] = n - len(ds)
    n = len(ds)

    if cfg.get("dedup_text"):
        seen, keep = set(), []
        for i, t in enumerate(ds["text"]):
            if t not in seen:
                seen.add(t)
                keep.append(i)
        ds = ds.select(keep)
        report["dropped"]["duplicate_text"] = n - len(ds)

    ds = ds.cast_column("image", Image())                       # back to decodable images
    out = cfg["out_dir"]
    os.makedirs(out, exist_ok=True)
    ds.save_to_disk(os.path.join(out, "all"))

    idx = {"train": [], "val": [], "test": []}
    if mode == "keep":
        # keep the release's own writer-disjoint splits
        for i, sp in enumerate(ds["orig_split"]):
            if sp not in idx:
                raise ValueError(f"unknown split '{sp}'; use split_mode: text_hash or fix the source splits")
            idx[sp].append(i)
    else:
        # split by hash of the TEXT: the same sentence can never land in two splits
        vt, tt = cfg["split"]["val"], cfg["split"]["test"]
        def bucket(t):
            return int(hashlib.sha1(t.encode("utf-8")).hexdigest()[:8], 16) % 10000 / 10000
        for i, t in enumerate(ds["text"]):
            b = bucket(t)
            idx["test" if b < tt else "val" if b < tt + vt else "train"].append(i)
    dd = DatasetDict({k: ds.select(v) for k, v in idx.items()})
    dd.save_to_disk(os.path.join(out, "splits"))

    # leakage checks
    texts = {k: set(dd[k]["text"]) for k in dd}
    hashes = {k: set(dd[k]["img_hash"]) for k in dd}
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    assert not any(hashes[x] & hashes[y] for x, y in pairs), "image leakage across splits"
    if mode == "text_hash":
        assert not any(texts[x] & texts[y] for x, y in pairs), "text leakage"
    else:
        # writer-disjoint splits do not make text disjoint (students copy the same notes), so report it
        report["text_overlap"] = {f"{x}&{y}": len(texts[x] & texts[y]) for x, y in pairs}
        if "writer_id" in extra:
            writers = {k: set(dd[k]["writer_id"]) for k in dd}
            assert not any(writers[x] & writers[y] for x, y in pairs), "writer leakage across splits"
            report["writers_per_split"] = {k: len(writers[k]) for k in dd}

    report["rows_final"] = len(ds)
    report["per_split"] = {k: len(dd[k]) for k in dd}
    report["per_source_per_split"] = {k: dict(Counter(dd[k]["source"])) for k in dd}
    report["grapheme_vocab_train"] = len({g for t in texts["train"] for g in pre.split_graphemes(t)})
    report["grapheme_unseen_in_train"] = {k: len({g for t in texts[k] for g in pre.split_graphemes(t)}
                                                 - {g for t in texts["train"] for g in pre.split_graphemes(t)})
                                          for k in ("val", "test")}
    report["split_hashes"] = {k: sha("\n".join(sorted(dd[k]["img_hash"])).encode()) for k in dd}
    report["dropped"] = dict(report["dropped"])
    json.dump(report, open(os.path.join(out, "report.json"), "w"), indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()