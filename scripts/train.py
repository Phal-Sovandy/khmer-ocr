import argparse, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root
sys.path.insert(0, ROOT)

import torch, yaml
from torch.utils.data import DataLoader

from khmer_data.line_sources import load_lines
from khmer_data.preprocessing import Vocab
from khmer_data.recognition_dataset import HFRecognitionDataset, collate
from models.factory import build_model
from training.trainer import Trainer, get_device, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--seed", type=int, default=None, help="override cfg seed; run name gets _s<seed>")
    ap.add_argument("--name", default=None, help="override cfg name")
    ap.add_argument("--init-from", default=None, help="pretrained encoder checkpoint (B/C fine-tuning)")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.name:
        cfg["name"] = a.name
    if a.seed is not None:
        cfg["seed"] = a.seed
        cfg["name"] = f"{cfg['name']}_s{a.seed}"
    if a.init_from:
        cfg["model"]["init_from"] = a.init_from
    set_seed(cfg["seed"], cfg["train"]["deterministic"])
    d, t = cfg["data"], cfg["train"]

    out = os.path.join(cfg["out_dir"], cfg["name"])
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)   # the config actually used

    splits, data_report = load_lines(d, return_report=True)   # sources combined at load time
    with open(os.path.join(out, "data_report.json"), "w", encoding="utf-8") as f:
        json.dump(data_report, f, ensure_ascii=False, indent=1)
    if d.get("limit"):                                    # smoke test on a small subset
        splits = {k: v.select(range(min(len(v), d["limit"]))) for k, v in splits.items()}

    vp = os.path.join(out, "vocab.json")
    if os.path.exists(vp):
        vocab = Vocab.load(vp)
    else:
        vocab = Vocab.build(splits["train"]["text"], d["unit"])   # train labels only
        vocab.save(vp)
    print("vocab size (incl. blank):", len(vocab))

    def loader(name, shuffle):
        ds = HFRecognitionDataset(splits[name], vocab, d["img_h"], d["img_w"],
                                  augment=shuffle and d.get("augment", False))   # train only
        return DataLoader(ds, t["batch_size"], shuffle=shuffle, collate_fn=collate,
                          num_workers=t["num_workers"], pin_memory=device.type == "cuda", drop_last=shuffle)

    device = get_device()
    print("device:", device)
    model = build_model(cfg, vocab)
    print("params (M):", sum(p.numel() for p in model.parameters()) / 1e6)

    trainer = Trainer(model, vocab, cfg, out, device)
    if a.resume:
        trainer.resume(a.resume)
    trainer.fit(loader("train", True), loader("val", False))


if __name__ == "__main__":
    main()