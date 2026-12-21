import argparse
import os
import shutil

import torch
import yaml
from torch.utils.data import DataLoader

import sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
sys.path.insert(0, ROOT)

from khmer_data.preprocessing import Vocab, read_list, check_split_leakage
from khmer_data.recognition_dataset import RecognitionDataset, collate
from models.factory import build_model          # re-exported for evaluate.py
from training.trainer import Trainer, get_device, set_seed


def make_loader(rows, cfg, vocab, shuffle):
    d = cfg["data"]
    ds = RecognitionDataset(rows, d["root"], vocab, d["img_h"], d["img_w"], max_len=d["img_w"] // 4,
                            augment=shuffle and d.get("augment", False))   # train only
    print(f"{len(ds)} samples, {ds.skipped} skipped (empty / longer than T)")
    return DataLoader(ds, cfg["train"]["batch_size"], shuffle=shuffle, collate_fn=collate,
                      num_workers=cfg["train"]["num_workers"], pin_memory=torch.cuda.is_available(), drop_last=shuffle)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    set_seed(cfg["seed"], cfg["train"]["deterministic"])

    out = os.path.join(cfg["out_dir"], cfg["name"])
    os.makedirs(out, exist_ok=True)
    shutil.copy(args.config, os.path.join(out, "config.yaml"))   # automatic config record

    d = cfg["data"]
    tr, va, te = read_list(d["train_list"]), read_list(d["val_list"]), read_list(d["test_list"])
    check_split_leakage(train=tr, val=va, test=te)

    vp = os.path.join(out, "vocab.json")
    if os.path.exists(vp):
        vocab = Vocab.load(vp)
    else:
        vocab = Vocab.build([t for _, t in tr], d["unit"])
        vocab.save(vp)
    print("vocab size (incl. blank):", len(vocab))

    device = get_device()
    model = build_model(cfg, vocab)
    print("params (M):", sum(p.numel() for p in model.parameters()) / 1e6)

    trainer = Trainer(model, vocab, cfg, out, device)
    if args.resume:
        trainer.resume(args.resume)
    trainer.fit(make_loader(tr, cfg, vocab, True), make_loader(va, cfg, vocab, False))


if __name__ == "__main__":
    main()
