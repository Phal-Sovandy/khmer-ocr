"""Package the six trained recognizers for the Hugging Face Hub (weights only, no optimizer state).

    python scripts/hf/export_models.py --repo <user>/khmer-ocr-models      # -> hf_export/models/<name>/
    hf upload <user>/khmer-ocr-models hf_export/models . --repo-type model

Each folder gets model.safetensors (fp32 weights), config.yaml, vocab.json and meta.json (display name,
member, checkpoint epoch, aggregate test numbers). Nothing per-line is copied: test_predictions.tsv holds
CADT gold labels, which are course-only. The model card README.md comes from scripts/hf/model_card.md.
"""
import argparse
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import torch
from safetensors.torch import save_file

from scripts.evaluate import torch_load

# folder on the Hub -> (run dir under experiments/, display name, member)
RUNS = {
    "cnn_bilstm": ("cnn_bilstm/cnn_bilstm", "CNN-BiLSTM", "Chim Panhaprasith"),
    "resnet18_crnn": ("resnet_crnn/resnet_crnn_s42", "ResNet-18 CRNN", "Chhi Hangcheav"),
    "wavenet_svtr": ("A2/wavenet_svtr_s42", "WaveNet-SVTR", "Phal Sovandy"),
    "svtr_t": ("A1/svtr_tiny_aug_s42", "SVTR-T", "Phal Sovandy"),
    "trocr": ("trocr/trocr_base_ft", "TrOCR", "Vann Vat"),
    "crnn": ("crnn", "CRNN", "Mony Meakputsoktheara"),
}


def export(out_dir, repo):
    os.makedirs(out_dir, exist_ok=True)
    for name, (run, display, member) in RUNS.items():
        src = os.path.join(ROOT, "experiments", run)
        dst = os.path.join(out_dir, name)
        os.makedirs(dst, exist_ok=True)
        ck = torch_load(os.path.join(src, "best.pt"))
        sd = ck["model"] if "model" in ck else ck
        # clone: safetensors refuses tensors that share memory (TrOCR ties its embeddings)
        sd = {k: v.detach().float().contiguous().clone() if v.is_floating_point() else v.contiguous().clone()
              for k, v in sd.items()}
        save_file(sd, os.path.join(dst, "model.safetensors"))
        for f in ("config.yaml", "vocab.json"):
            if os.path.isfile(os.path.join(src, f)):
                shutil.copy2(os.path.join(src, f), dst)
        res = json.load(open(os.path.join(src, "test_results.json")))
        meta = {"name": display, "member": member, "epoch": ck.get("epoch", res.get("ckpt_epoch")),
                "best_val_cer": ck.get("best_cer", res.get("ckpt_val_cer")),
                "test_cer": res["cer"], "test_exact_match": res["exact_acc"],
                "test_cer_by_source": {k: v["cer"] for k, v in res["by_source"].items()},
                "params": sum(v.numel() for v in sd.values())}
        json.dump(meta, open(os.path.join(dst, "meta.json"), "w"), indent=2)
        mb = os.path.getsize(os.path.join(dst, "model.safetensors")) / 2**20
        print(f"{name:14s} {display:15s} {mb:8.1f} MB  test CER {res['cer']:.2%}")
    card = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_card.md"), encoding="utf-8").read()
    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(card.replace("{repo}", repo))
    print("wrote", out_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, help="model repo on the Hub, <user>/khmer-ocr-models (for the card)")
    ap.add_argument("--out", default=os.path.join(ROOT, "hf_export", "models"))
    a = ap.parse_args()
    export(a.out, a.repo)
