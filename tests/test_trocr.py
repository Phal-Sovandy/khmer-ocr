"""TrOCR through our pipeline (models/trocr.py + factory + Trainer + scripts/evaluate.py).

Uses a tiny randomly initialised TrOCR (64x64 ViT, 2-layer decoder) built locally, so only the tokenizer
(~1 MB) is downloaded, not the 1.3 GB pretrained weights.
    python tests/test_trocr.py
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

TEXTS = ["សួស្តី", "ខ្មែរ", "ភាសា ខ្មែរ", "កម្ពុជា", "សាលារៀន", "សៀវភៅ"]


def make_tiny_trocr(path):
    from transformers import (TrOCRConfig, TrOCRProcessor, ViTConfig, VisionEncoderDecoderConfig,
                              VisionEncoderDecoderModel)
    processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
    processor.image_processor.size = {"height": 64, "width": 64}
    enc = ViTConfig(image_size=64, patch_size=16, hidden_size=32, num_hidden_layers=2,
                    num_attention_heads=2, intermediate_size=64)
    dec = TrOCRConfig(vocab_size=len(processor.tokenizer), d_model=32, decoder_layers=2,
                      decoder_attention_heads=2, decoder_ffn_dim=64, max_position_embeddings=64)
    torch.manual_seed(0)
    model = VisionEncoderDecoderModel(VisionEncoderDecoderConfig.from_encoder_decoder_configs(enc, dec))
    model.save_pretrained(path)
    processor.save_pretrained(path)


def make_dataset(tmp):
    from datasets import Dataset, DatasetDict
    def rows(texts):
        imgs = []
        for t in texts:
            im = Image.new("RGB", (160, 40), "white")
            ImageDraw.Draw(im).rectangle([5, 10, 20 + 15 * len(t), 30], fill="black")
            imgs.append(im)
        return Dataset.from_dict({"image": imgs, "text": texts, "source": ["toy"] * len(texts)})
    dd = DatasetDict(train=rows(TEXTS), val=rows(TEXTS[:4]), test=rows(TEXTS[2:]))
    path = os.path.join(tmp, "splits")
    dd.save_to_disk(path)
    return path


def main():
    from khmer_data.preprocessing import Vocab
    from khmer_data.recognition_dataset import HFRecognitionDataset, collate
    from models.factory import build_model
    from training.trainer import Trainer

    tmp = tempfile.mkdtemp(prefix="khmer_trocr_test_")
    try:
        pre = os.path.join(tmp, "tiny_trocr")
        make_tiny_trocr(pre)
        hf = make_dataset(tmp)
        cfg = {"name": "tiny", "seed": 0, "out_dir": tmp,
               "data": {"hf_path": hf, "unit": "grapheme", "img_h": 64, "img_w": 64},
               "model": {"arch": "trocr", "pretrained": pre, "max_target_length": 40},
               "train": {"epochs": 2, "batch_size": 3, "lr": 1e-3, "weight_decay": 0.0, "warmup_epochs": 0,
                         "restart_epochs": 2, "restart_mult": 1, "min_lr": 1e-6, "grad_clip": 1.0,
                         "num_workers": 0}}
        run = os.path.join(tmp, "tiny")
        os.makedirs(run)
        with open(os.path.join(run, "config.yaml"), "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, allow_unicode=True)
        vocab = Vocab.build(TEXTS, "grapheme")
        vocab.save(os.path.join(run, "vocab.json"))

        # 1. factory -> seq2seq model; tokenizer round-trips Khmer; labels padded with -100
        model = build_model(cfg, vocab)
        assert model.seq2seq
        tok = model.tokenizer
        for t in TEXTS:
            assert tok.decode(tok(t).input_ids, skip_special_tokens=True,
                              clean_up_tokenization_spaces=False) == t, t
        lab = model.labels(TEXTS[:2])
        assert (lab == -100).any() or lab.shape[1] == len(tok(TEXTS[0]).input_ids)
        print("  ok: factory, tokenizer round-trip, labels")

        # 2. our dataset/collate (any image size; resized to the encoder's 64x64 inside the model)
        from datasets import load_from_disk
        dd = load_from_disk(hf)
        x, _, _, texts = collate([HFRecognitionDataset(dd["train"], vocab, 40, 160)[i] for i in range(3)])
        loss = model.loss(x, texts)
        loss.backward()
        assert torch.isfinite(loss) and any(p.grad is not None for p in model.parameters())
        preds, conf = model.decode(x, return_conf=True)
        assert len(preds) == 3 and all(isinstance(p, str) for p in preds) and all(0 <= c <= 1 for c in conf)
        print(f"  ok: loss {loss.item():.2f}, decode {len(preds)} strings")

        # 3. our Trainer: 2 epochs, CER selection, best.pt/last.pt, log
        loader = lambda s, sh: DataLoader(HFRecognitionDataset(dd[s], vocab, 64, 64), 3, shuffle=sh,
                                          collate_fn=collate)
        tr = Trainer(model, vocab, cfg, run, torch.device("cpu"))
        assert tr.seq2seq
        tr.fit(loader("train", True), loader("val", False))
        for f in ("best.pt", "last.pt", "log.jsonl"):
            assert os.path.isfile(os.path.join(run, f)), f
        m = tr.evaluate(loader("test", False))
        print(f"  ok: Trainer fit 2 epochs, test CER {m['cer']:.3f}")

        # 4. scripts/evaluate.py: rebuild from config only (no pretrained download), load best.pt
        spec = importlib.util.spec_from_file_location("evaluate_script", os.path.join(ROOT, "scripts", "evaluate.py"))
        ev = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ev)
        res = ev.main(["--exp", run, "--device", "cpu", "--batch-size", "3", "--split", "val"])[0]
        assert res["n"] == 4 and "oov_units" not in res
        loaded, _, _, _ = ev.load_run(run)
        best = torch.load(os.path.join(run, "best.pt"), map_location="cpu", weights_only=False)
        model.load_state_dict(best["model"])
        model.eval()
        xv, _, _, tv = next(iter(loader("val", False)))
        assert loaded.decode(xv) == model.decode(xv), "checkpoint reload changes predictions"
        assert abs(res["cer"] - tr.evaluate(loader("val", False))["cer"]) < 1e-9
        print(f"  ok: evaluate.py val CER {res['cer']:.3f}, reload identical")

        # 5. OCR pipeline recognizer
        from pipeline.recognizer import Recognizer
        import numpy as np
        out = Recognizer(run, device=torch.device("cpu")).recognize([np.asarray(dd["val"][0]["image"])])
        assert len(out) == 1 and isinstance(out[0][0], str)
        print("  ok: pipeline Recognizer")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("all tests passed")


if __name__ == "__main__":
    main()
