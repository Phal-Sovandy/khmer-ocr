import argparse
import os

import torch
import yaml
from torch.utils.data import DataLoader

from khmer_data.preprocessing import Vocab, read_list, check_split_leakage
from khmer_data.recognition_dataset import RecognitionDataset, collate
from models.factory import build_model          # re-exported for evaluate.py
from training.trainer import Trainer, get_device, set_seed


def make_loader(rows, cfg, vocab, shuffle):
    d = cfg["data"]
    ds = RecognitionDataset(rows, d["root"], vocab, d["img_h"], d["img_w"], max_len=d["img_w"] // 4)
    print(f"{len(ds)} samples, {ds.skipped} skipped (empty / longer than T)")
    return DataLoader(ds, cfg["train"]["batch_size"], shuffle=shuffle, collate_fn=collate,
                      num_workers=cfg["train"]["num_workers"], pin_memory=torch.cuda.is_available(), drop_last=shuffle)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--data-root", default=None, help="Override data.root from the config")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    if args.data_root:
        cfg["data"]["root"] = os.path.abspath(args.data_root)
    set_seed(cfg["seed"], cfg["train"]["deterministic"])

    out = os.path.join(cfg["out_dir"], cfg["name"])
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

    d = cfg["data"]
    tr = read_list(d["train_list"], image_prefix="train", root=d["root"])
    va = read_list(d["val_list"], image_prefix="val", root=d["root"])
    if d.get("check_text_leakage", True):
        te = read_list(d["test_list"], image_prefix="test", root=d["root"])
        check_split_leakage(train=tr, val=va, test=te)
    else:
        check_split_leakage(check_text=False, train=tr, val=va)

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
