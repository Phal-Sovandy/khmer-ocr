import argparse
import csv
import json
import os
import time

import torch
import yaml
from torch.utils.data import DataLoader

from evaluation.metrics import compute_metrics
from khmer_data.preprocessing import Vocab, read_list
from khmer_data.recognition_dataset import RecognitionDataset, collate
from models.factory import build_model
from training.trainer import get_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--data-root", default=None, help="Override data.root from the config")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    if args.data_root:
        cfg["data"]["root"] = args.data_root
    out = os.path.join(cfg["out_dir"], cfg["name"])
    vocab = Vocab.load(os.path.join(out, "vocab.json"))
    device = get_device()

    model = build_model(cfg, vocab)
    ck_path = os.path.join(out, args.ckpt)
    model.load_state_dict(torch.load(ck_path, map_location=device)["model"])
    model.to(device).eval()

    d, t = cfg["data"], cfg["train"]
    rows = read_list(d["test_list"], image_prefix="test", root=d["root"])
    dataset = RecognitionDataset(rows, d["root"], vocab, d["img_h"], d["img_w"],
                                 max_len=d["img_w"] // 4)
    print(f"{len(dataset)} samples, {dataset.skipped} skipped (empty / longer than T)")
    loader = DataLoader(dataset, t["batch_size"], shuffle=False, collate_fn=collate,
                        num_workers=t["num_workers"], pin_memory=device.type == "cuda")

    metadata_path = d["test_list"]
    if not os.path.isabs(metadata_path):
        metadata_path = os.path.join(d["root"], metadata_path)
    with open(metadata_path, encoding="utf-8-sig", newline="") as f:
        metadata = csv.DictReader(f)
        if not metadata.fieldnames or not {"file_name", "script"}.issubset(metadata.fieldnames):
            raise ValueError(f"{metadata_path} must have file_name and script columns")
        scripts = {
            os.path.join("test", row["file_name"]): row["script"]
            for row in metadata
        }

    t0 = time.time()
    predictions, references = [], []
    with torch.no_grad():
        for imgs, _, _, texts in loader:
            logits = model(imgs.to(device))
            predictions.extend(vocab.decode_greedy(seq) for seq in logits.argmax(-1).cpu().tolist())
            references.extend(texts)

    paths = [item[0] for item in dataset.items]
    if len(paths) != len(predictions):
        raise RuntimeError("Prediction count does not match the retained test samples")
    grouped = {}
    for path, pred, ref in zip(paths, predictions, references):
        grouped.setdefault(scripts[path], ([], []))
        grouped[scripts[path]][0].append(pred)
        grouped[scripts[path]][1].append(ref)

    results = {
        "overall": compute_metrics(predictions, references, vocab.unit),
        "by_script": {
            script: {"lines": len(refs), **compute_metrics(preds, refs, vocab.unit)}
            for script, (preds, refs) in sorted(grouped.items())
        },
        "lines": len(references),
        "skipped": dataset.skipped,
        "sec_per_image": (time.time() - t0) / max(1, len(dataset)),
        "params": sum(p.numel() for p in model.parameters()),
        "ckpt_mb": os.path.getsize(ck_path) / 1e6,
    }

    predictions_path = os.path.join(out, "test_predictions.csv")
    with open(predictions_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["line_id", "predicted_text"])
        writer.writerows((os.path.basename(path), pred) for path, pred in zip(paths, predictions))
    print(json.dumps(results, ensure_ascii=False, indent=2))
    with open(os.path.join(out, "test_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
