"""Evaluate a fine-tuned TrOCR model. Use --split test once, after training is final.

    python evaluate_trocr.py --config configs/trocr/trocr_hf.yaml --split val
"""
import argparse
import json
from pathlib import Path

import torch

from vat.trocr_common import (LineDataset, collate, load_config, load_model, load_split,
                          score, set_generation)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    args = ap.parse_args()

    cfg = load_config(args.config)
    exp = Path(cfg["output_dir"]) / cfg["experiment"]
    device = "cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu")
    processor, model = load_model(str(exp / "best"))
    tok = processor.tokenizer
    set_generation(model, tok,
                   min(cfg["data"]["max_target_length"],
                       model.config.decoder.max_position_embeddings - 2),
                   cfg["train"]["num_beams"])
    model.to(device).eval()

    rows = load_split(cfg, args.split)
    loader = torch.utils.data.DataLoader(LineDataset(rows, processor), collate_fn=collate,
                                         batch_size=cfg["train"]["eval_batch_size"])
    preds = []
    with torch.inference_mode():
        for batch in loader:
            ids = model.generate(pixel_values=batch["pixel_values"].to(device))
            preds += tok.batch_decode(ids, skip_special_tokens=True,
                                      clean_up_tokenization_spaces=False)

    refs = list(rows["text"])
    metrics = score(preds, refs)
    print(args.split, metrics)
    with open(exp / f"eval_{args.split}.json", "w", encoding="utf-8") as f:
        json.dump({"metrics": metrics,
                   "samples": [{"ref": r, "pred": p} for r, p in zip(refs, preds)]},
                  f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
