"""The other members' CTC models (crnn, cnn_bilstm, resnet_crnn) through our factory, Trainer and scripts/evaluate.py.
    python tests/test_member_models.py
"""
import importlib.util
import os
import shutil
import sys
import tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch
import yaml
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from khmer_data.preprocessing import Vocab
from khmer_data.recognition_dataset import HFRecognitionDataset, collate
from models.factory import build_model
from training.trainer import Trainer, get_device

TEXTS = ["សួស្តី", "ខ្មែរ", "ភាសា ខ្មែរ", "កម្ពុជា", "សាលារៀន", "សៀវភៅ"]


def load_cfg(name):
    with open(os.path.join(ROOT, "configs", name, "train.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_shapes_and_params():
    """Real configs: output (B, img_w/4, classes); parameter counts as reported by their authors."""
    expected_m = {"crnn": (8.0, 9.5), "cnn_bilstm": (5.0, 7.0), "resnet_crnn": (3.5, 3.7)}
    for name, (lo, hi) in expected_m.items():
        cfg = load_cfg(name)
        cfg["model"]["pretrained"] = False
        d = cfg["data"]
        m = build_model(cfg, 168, load_pretrained=False).eval()     # 168 classes: the ResNet README's vocab
        n = sum(p.numel() for p in m.parameters()) / 1e6
        with torch.no_grad():
            out = m(torch.randn(2, 3, d["img_h"], d["img_w"]))
        assert out.shape == (2, d["img_w"] // 4, 168), (name, out.shape)
        assert d["img_w"] // 4 >= d.get("max_label_len", d["img_w"] // 4) >= 275 or name == "crnn"
        assert lo <= n <= hi, (name, n)
        print(f"  ok: {name:12s} {d['img_h']}x{d['img_w']} -> {tuple(out.shape)}  {n:.2f}M params")


def test_backbone_lr():
    cfg = load_cfg("resnet_crnn")
    m = build_model(cfg, 50, load_pretrained=False)
    tr = Trainer(m, None, cfg, tempfile.mkdtemp(), torch.device("cpu"))
    lrs = [g["lr"] for g in tr.opt.param_groups]
    assert lrs == [cfg["train"]["lr"], cfg["model"]["backbone_lr"]], lrs
    n_bb = sum(p.numel() for p in tr.opt.param_groups[1]["params"])
    assert n_bb == sum(p.numel() for p in m.backbone.parameters())
    print(f"  ok: resnet_crnn param groups head lr {lrs[0]}, backbone lr {lrs[1]}")


def make_dataset(tmp):
    from datasets import Dataset, DatasetDict
    def rows(texts):
        imgs = []
        for t in texts:
            im = Image.new("RGB", (400, 40), "white")
            ImageDraw.Draw(im).rectangle([5, 10, 20 + 25 * len(t), 30], fill="black")
            imgs.append(im)
        return Dataset.from_dict({"image": imgs, "text": texts, "source": ["toy"] * len(texts)})
    path = os.path.join(tmp, "splits")
    DatasetDict(train=rows(TEXTS), val=rows(TEXTS[:4]), test=rows(TEXTS[2:])).save_to_disk(path)
    return path


def test_train_and_evaluate(tmp):
    """2 epochs with our Trainer (bf16 on CUDA), then scripts/evaluate.py reloads best.pt and matches."""
    from datasets import load_from_disk
    spec = importlib.util.spec_from_file_location("evaluate_script", os.path.join(ROOT, "scripts", "evaluate.py"))
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    hf = make_dataset(tmp)
    dd = load_from_disk(hf)
    device = get_device()
    vocab = Vocab.build(TEXTS, "grapheme")
    for name in ("crnn", "cnn_bilstm", "resnet_crnn"):
        cfg = load_cfg(name)
        h = cfg["data"]["img_h"]
        cfg["data"] = {"hf_path": hf, "unit": "grapheme", "img_h": h, "img_w": 128, "augment": True}
        cfg["model"]["pretrained"] = False
        cfg["train"].update(epochs=2, batch_size=3, warmup_epochs=0, restart_epochs=2, num_workers=0)
        cfg["out_dir"], cfg["name"] = tmp, name
        run = os.path.join(tmp, name)
        os.makedirs(run)
        with open(os.path.join(run, "config.yaml"), "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, allow_unicode=True)
        vocab.save(os.path.join(run, "vocab.json"))
        torch.manual_seed(0)
        model = build_model(cfg, vocab)
        loader = lambda s, aug: DataLoader(HFRecognitionDataset(dd[s], vocab, h, 128, augment=aug), 3,
                                           shuffle=aug, collate_fn=collate)
        tr = Trainer(model, vocab, cfg, run, device)
        tr.fit(loader("train", True), loader("val", False))
        m = tr.evaluate(loader("val", False))
        res = ev.main(["--exp", run, "--device", device.type, "--batch-size", "3", "--split", "val"])[0]
        # evaluate.py runs without autocast, the Trainer with bf16 on CUDA: allow small differences there
        assert abs(res["cer"] - m["cer"]) < (1e-9 if tr.amp_dtype is None else 0.05), (name, res["cer"], m["cer"])
        print(f"  ok: {name:12s} trained 2 epochs on {device} (amp {tr.amp_dtype}), val CER {res['cer']:.3f}")


def main():
    test_shapes_and_params()
    test_backbone_lr()
    tmp = tempfile.mkdtemp(prefix="khmer_member_models_test_")
    try:
        test_train_and_evaluate(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("all tests passed")


if __name__ == "__main__":
    main()
