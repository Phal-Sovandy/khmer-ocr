import argparse, os, shutil
import torch, yaml
from datasets import load_from_disk
from torch.utils.data import DataLoader

from khmer_data.preprocessing import Vocab
from khmer_data.recognition_dataset import HFRecognitionDataset, collate
from models.factory import build_model
from training.trainer import Trainer, get_device, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", default=None)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    set_seed(cfg["seed"], cfg["train"]["deterministic"])
    d, t = cfg["data"], cfg["train"]

    out = os.path.join(cfg["out_dir"], cfg["name"])
    os.makedirs(out, exist_ok=True)
    shutil.copy(a.config, os.path.join(out, "config.yaml"))

    splits = load_from_disk(d["hf_path"])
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