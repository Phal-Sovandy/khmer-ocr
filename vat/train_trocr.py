"""Fine-tune TrOCR on the khmer_lines_v1 splits.

    python train_trocr.py --config configs/trocr/trocr_hf.yaml [--resume]
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import yaml
from transformers import (EarlyStoppingCallback, Seq2SeqTrainer,
                          Seq2SeqTrainingArguments, TrainerCallback, set_seed)
from transformers.trainer_utils import get_last_checkpoint

from vat.trocr_common import (LineDataset, collate, load_config, load_model, load_split,
                          score, set_generation, token_lengths)


class SaveBest(TrainerCallback):
    """Save the lowest-val-CER model ourselves, with save_pretrained.

    load_best_model_at_end is avoided on purpose: in transformers 5.x its reload does not
    convert the ViT encoder weight names, so the encoder silently keeps the last weights.
    """

    def __init__(self, path, processor):
        self.path, self.processor = path, processor

    def on_evaluate(self, args, state, control, metrics, model, **kwargs):
        best_file = self.path / "best_cer.txt"
        best = float(best_file.read_text()) if best_file.exists() else float("inf")
        if metrics["eval_cer"] < best:
            model.save_pretrained(self.path)
            self.processor.save_pretrained(self.path)
            best_file.write_text(str(metrics["eval_cer"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    t = cfg["train"]
    set_seed(cfg["seed"])
    out = Path(cfg["output_dir"]) / cfg["experiment"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")

    last = get_last_checkpoint(str(out)) if args.resume else None
    if args.resume and last is None:
        raise SystemExit(f"--resume: no checkpoint in {out}")
    if not args.resume and ((out / "best").exists() or get_last_checkpoint(str(out))):
        raise SystemExit(f"{out} already has a run: use --resume, or delete the folder")
    # On resume, load weights with from_pretrained (same encoder-name issue as above).
    processor, model = load_model(last or cfg["model"]["name"])
    tok = processor.tokenizer
    train_rows, val_rows = load_split(cfg, "train"), load_split(cfg, "val")

    # Token budget check: Khmer can need several tokens per character.
    limit = min(cfg["data"]["max_target_length"],
                model.config.decoder.max_position_embeddings - 2)
    train_len, val_len = token_lengths(train_rows, tok), token_lengths(val_rows, tok)
    keep = [i for i, n in enumerate(train_len) if n <= limit]
    print(f"label tokens: train max {max(train_len)}, val max {max(val_len)}, limit {limit}")
    print(f"dropped {len(train_rows) - len(keep)} train lines over the limit; "
          f"{sum(n > limit for n in val_len)} val lines exceed it (kept, will score as errors)")
    train_rows = train_rows.select(keep)

    sample = val_rows[0]["text"]
    decoded = tok.decode(tok(sample).input_ids, skip_special_tokens=True,
                         clean_up_tokenization_spaces=False)
    if decoded != sample:
        raise SystemExit(f"Tokenizer does not round-trip Khmer:\n  {sample!r}\n  {decoded!r}")

    set_generation(model, tok, limit, t["num_beams"])

    refs = list(val_rows["text"])

    def compute_metrics(p):
        ids = np.where(p.predictions < 0, tok.pad_token_id, p.predictions)
        preds = tok.batch_decode(ids, skip_special_tokens=True,
                                 clean_up_tokenization_spaces=False)
        return score(preds, refs)

    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()
    steps_per_epoch = -(-len(train_rows) // (t["batch_size"] * t["grad_accum"]))
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(out),
        num_train_epochs=t["epochs"],
        per_device_train_batch_size=t["batch_size"],
        per_device_eval_batch_size=t["eval_batch_size"],
        gradient_accumulation_steps=t["grad_accum"],
        gradient_checkpointing=t["gradient_checkpointing"],
        learning_rate=t["lr"],
        weight_decay=t["weight_decay"],
        lr_scheduler_type="cosine",
        warmup_steps=int(t["warmup_ratio"] * steps_per_epoch * t["epochs"]),
        bf16=bf16,
        fp16=cuda and not bf16,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        save_total_limit=2,
        metric_for_best_model="cer",
        greater_is_better=False,
        predict_with_generate=True,
        dataloader_num_workers=t["num_workers"],
        remove_unused_columns=False,
        report_to="none",
        seed=cfg["seed"],
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=LineDataset(train_rows, processor),
        eval_dataset=LineDataset(val_rows, processor),
        data_collator=collate,
        processing_class=processor,
        compute_metrics=compute_metrics,
        callbacks=[SaveBest(out / "best", processor),
                   EarlyStoppingCallback(t["early_stopping_patience"])],
    )
    trainer.train(resume_from_checkpoint=last)
    trainer.save_state()
    print("best val CER:", (out / "best" / "best_cer.txt").read_text(), "->", out / "best")


if __name__ == "__main__":
    main()
