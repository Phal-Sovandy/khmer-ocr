# from khmer_data import load_dataset, concatenate_datasets

# names = ["SoyVitou/khmer-handwritten-dataset-4.2k", "Thareah/khmer-handwriting"]

# parts = []
# for n in names:
#     d = load_dataset(n)["val"]
#     d = d.select_columns(["image", "text"])
#     parts.append(d)

# full = concatenate_datasets(parts)
# full.save_to_disk("data/khmer_lines_all")
# print(full)




import argparse, hashlib, importlib.util, json, os
from collections import Counter

import yaml
from datasets import DatasetDict, Dataset, Image, concatenate_datasets, load_dataset


def load_pre(repo):
    """Load our preprocessing.py by path (it lives in khmer_data/), so nothing shadows Hugging Face's datasets."""
    spec = importlib.util.spec_from_file_location("khmer_pre", os.path.join(repo, "khmer_data", "preprocessing.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def load_source(s):
    dd = load_dataset(s["name"], revision=s.get("revision"))
    if isinstance(dd, Dataset):
        parts = [dd]
    else:
        parts = [dd[k] for k in (s.get("splits") or list(dd.keys()))]
    ds = concatenate_datasets(parts)
    ds = ds.select_columns([s["image_col"], s["text_col"]])
    ds = ds.rename_columns({s["image_col"]: "image", s["text_col"]: "text"})
    ds = ds.cast_column("image", Image(decode=False))          # raw bytes, so we can hash without decoding
    ds = ds.add_column("source", [s["name"]] * len(ds))
    print(f"{s['name']}: {len(ds)} rows | sample labels: {ds['text'][:3]}")
    return ds


def sha(b):
    return hashlib.sha1(b).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--config", default=os.path.join(repo, "configs", "data", "data_v1.yaml"))
    ap.add_argument("--repo", default=repo, help="path to the khmer-ocr repo")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    pre = load_pre(a.repo)
    report = {"dropped": Counter()}

    ds = concatenate_datasets([load_source(s) for s in cfg["sources"]])
    report["rows_loaded"] = len(ds)

    def prep(batch):
        texts = [pre.normalize(t) if isinstance(t, str) else "" for t in batch["text"]]
        hashes = [sha(im["bytes"]) if im.get("bytes") else sha((im.get("path") or "").encode())
                  for im in batch["image"]]
        return {"text": texts, "img_hash": hashes,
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

    # split by hash of the TEXT: the same sentence can never land in two splits
    vt, tt = cfg["split"]["val"], cfg["split"]["test"]
    def bucket(t):
        return int(hashlib.sha1(t.encode("utf-8")).hexdigest()[:8], 16) % 10000 / 10000
    idx = {"train": [], "val": [], "test": []}
    for i, t in enumerate(ds["text"]):
        b = bucket(t)
        idx["test" if b < tt else "val" if b < tt + vt else "train"].append(i)
    dd = DatasetDict({k: ds.select(v) for k, v in idx.items()})
    dd.save_to_disk(os.path.join(out, "splits"))

    texts = {k: set(dd[k]["text"]) for k in dd}
    assert not (texts["train"] & texts["val"] or texts["train"] & texts["test"] or texts["val"] & texts["test"]), "text leakage"
    report["rows_final"] = len(ds)
    report["per_split"] = {k: len(dd[k]) for k in dd}
    report["per_source_per_split"] = {k: dict(Counter(dd[k]["source"])) for k in dd}
    report["grapheme_vocab_train"] = len({g for t in texts["train"] for g in pre.split_graphemes(t)})
    report["split_hashes"] = {k: sha("\n".join(sorted(dd[k]["img_hash"])).encode()) for k in dd}
    report["dropped"] = dict(report["dropped"])
    json.dump(report, open(os.path.join(out, "report.json"), "w"), indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
