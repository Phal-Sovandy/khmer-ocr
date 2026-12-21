"""Experiment C: text-line level contrastive pretraining.

    python -m training.pretrain_textline --config configs/C1/pretrain.yaml [--seed N] [--resume PATH|auto] [--init-from ENC.pt]

data.lines: the recognition data recipe (configs/data/lines_v2.yaml, same as fine-tuning); only its TRAIN
split is used. data.sources (optional, extra data): list of {hf_path, split}; split is required for a
DatasetDict and may only be "train" (val/test are refused: no leakage into pretraining). Plain Datasets
(e.g. synthetic lines data/built/synth_lines_v1) are used whole. Other data keys: img_h, img_w, augment, aug_strength,
limit (per source), dataset_kwargs (e.g. cross_sample).
pretrain.init_from (or --init-from) starts from an earlier encoder, e.g. B's for "B then C".
See training/pretrain.py for the full CLI contract and outputs.
"""
from datasets import DatasetDict, load_from_disk

from training.pretrain import main

FORBIDDEN_SPLITS = {"val", "valid", "validation", "test", "dev"}


def build_dataset(cfg):
    from khmer_data.augmentation import ContrastiveAugment
    from khmer_data.textline_contrastive_dataset import TextlineContrastiveDataset
    d = cfg["data"]
    sources = []
    if d.get("lines"):                                     # the fine-tuning data, TRAIN split only
        from khmer_data.line_sources import load_lines
        ds = load_lines(d)["train"]
        if d.get("limit"):
            ds = ds.select(range(min(len(ds), d["limit"])))
        print(f"lines {d['lines']}[train]: {len(ds)} lines")
        sources.append(ds)
    for src in d.get("sources") or []:
        split = src.get("split")
        if split and split.lower() in FORBIDDEN_SPLITS:      # checked before touching the data
            raise ValueError(f"refusing to pretrain on held-out split {split!r} of {src['hf_path']}")
        ds = load_from_disk(src["hf_path"])
        if isinstance(ds, DatasetDict):
            if not split:
                raise ValueError(f"{src['hf_path']} is a DatasetDict: set split: train")
            ds = ds[split]
        if d.get("limit"):
            ds = ds.select(range(min(len(ds), d["limit"])))
        print(f"source {src['hf_path']}[{split or '-'}]: {len(ds)} lines")
        sources.append(ds)
    augment = d.get("augment", True)
    if augment is True and d.get("aug_strength", 1.0) != 1.0:
        augment = ContrastiveAugment.line(d["aug_strength"])
    out = TextlineContrastiveDataset(sources, d["img_h"], d["img_w"], augment=augment,
                                     **(d.get("dataset_kwargs") or {}))
    print(f"distinct ids: {out.num_ids}")
    return out


if __name__ == "__main__":
    main(build_dataset, "Text-line-level contrastive pretraining (experiment C)")
