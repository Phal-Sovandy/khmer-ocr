import argparse
import json
import os
import time

import torch
import yaml

import sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
sys.path.insert(0, ROOT)

from khmer_data.preprocessing import Vocab, read_list
from train_tsv import build_model, make_loader   # same folder
from training.trainer import Trainer, get_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", default="best.pt")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    out = os.path.join(cfg["out_dir"], cfg["name"])
    vocab = Vocab.load(os.path.join(out, "vocab.json"))
    device = get_device()

    model = build_model(cfg, vocab)
    ck_path = os.path.join(out, args.ckpt)
    model.load_state_dict(torch.load(ck_path, map_location=device)["model"])
    trainer = Trainer(model, vocab, cfg, out, device)

    loader = make_loader(read_list(cfg["data"]["test_list"]), cfg, vocab, False)
    t0 = time.time()
    m = trainer.evaluate(loader)
    m["sec_per_image"] = (time.time() - t0) / len(loader.dataset)
    m["params"] = sum(p.numel() for p in model.parameters())
    m["ckpt_mb"] = os.path.getsize(ck_path) / 1e6
    print(json.dumps(m, indent=1))
    json.dump(m, open(os.path.join(out, "test_results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
