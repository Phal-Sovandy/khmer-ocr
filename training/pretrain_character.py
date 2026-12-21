"""Experiment B: character (grapheme) level contrastive pretraining.

    python -m training.pretrain_character --config configs/B1/pretrain.yaml [--seed N] [--resume PATH|auto]

data keys: hf_path (HF dataset with columns image, grapheme; a DatasetDict uses data.split,
default "train"), img_h, img_w, augment, aug_strength, limit, dataset_kwargs (e.g. cross_sample),
balance_power (optional: draw graphemes ~equally often via make_balanced_sampler; null = shuffle).
See training/pretrain.py for the full CLI contract and outputs.
"""
from datasets import DatasetDict, load_from_disk

from training.pretrain import main


def build_dataset(cfg):
    from khmer_data.augmentation import ContrastiveAugment
    from khmer_data.character_dataset import CharacterContrastiveDataset, make_balanced_sampler
    d = cfg["data"]
    ds = load_from_disk(d["hf_path"])
    if isinstance(ds, DatasetDict):
        ds = ds[d.get("split", "train")]
    if d.get("limit"):
        ds = ds.select(range(min(len(ds), d["limit"])))
    augment = d.get("augment", True)
    if augment is True and d.get("aug_strength", 1.0) != 1.0:
        augment = ContrastiveAugment.char(d["aug_strength"])
    out = CharacterContrastiveDataset(ds, d["img_h"], d["img_w"], augment=augment,
                                      **(d.get("dataset_kwargs") or {}))
    print(f"graphemes: {out.num_classes}")
    if d.get("balance_power"):
        return out, make_balanced_sampler(out, power=d["balance_power"])
    return out


if __name__ == "__main__":
    main(build_dataset, "Character-level contrastive pretraining (experiment B)")
