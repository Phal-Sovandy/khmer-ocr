"""Evaluate a trained recognition run on a Hugging Face split (default: test).

    python scripts/evaluate.py --exp experiments/A1/svtr_tiny_aug
    python scripts/evaluate.py --exp experiments/A1/svtr_tiny_aug_s42 experiments/A2/wavenet_svtr_s42 --split test

Reads <exp>/config.yaml, <exp>/vocab.json and <exp>/<ckpt> (default best.pt, selected on val by the
trainer). Writes:
    <exp>/<split>_results.json      cer, wer, exact_acc, loss, n, OOV statistics, checkpoint info
    <exp>/<split>_predictions.tsv   idx, gt, pred, cer (per sample, grapheme CER)
    (with --limit N both names get a _limitN suffix, so a debugging run never overwrites the real result)
A checkpoint other than best.pt gets a suffix (test_results_last.json) so the reported result stays
the val-selected one. Rule: report test ONCE per experiment; do not tune on these numbers.

OOV: graphemes in the references that are not in the (train-only) vocab can never be predicted as
that unit, so each one costs at least one edit. oov_cer_lower_bound = OOV units / reference units
(same denominator as CER). It is approximate: a CTC output made of several vocab units can, after
re-segmentation into graphemes, merge into a cluster that is not itself in the vocab.
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root
sys.path.insert(0, ROOT)

from evaluation.metrics import compute_metrics, edit_distance
from khmer_data.preprocessing import Vocab, normalize, tokenize
from khmer_data.recognition_dataset import HFRecognitionDataset, collate
from models.factory import build_model


def pick_device(name=None):
    if name and name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:                                  # older checkpoints with non-tensor objects
        return torch.load(path, map_location="cpu", weights_only=False)


def load_run(exp_dir, ckpt="best.pt", device="cpu", with_weights=True):
    """Experiment dir -> (model in eval mode, vocab, cfg, checkpoint dict or None).
    Weights come from the checkpoint, so the pretrained encoder (model.init_from) is not loaded."""
    cfg = yaml.safe_load(open(os.path.join(exp_dir, "config.yaml"), encoding="utf-8"))
    vocab = Vocab.load(os.path.join(exp_dir, "vocab.json"))
    model = build_model(cfg, vocab, load_pretrained=False)
    ck = None
    if with_weights:
        ck = torch_load(os.path.join(exp_dir, ckpt))
        model.load_state_dict(ck["model"] if "model" in ck else ck)
    return model.to(device).eval(), vocab, cfg, ck


def oov_stats(refs, vocab):
    """Reference units missing from the vocab, and the CER lower bound they imply."""
    oov_units, total, samples, kinds = 0, 0, 0, {}
    for r in refs:
        units = tokenize(normalize(r), vocab.unit)
        miss = [u for u in units if u not in vocab.stoi]
        oov_units += len(miss)
        total += max(1, len(units))                    # same denominator as compute_metrics
        samples += bool(miss)
        for u in miss:
            kinds[u] = kinds.get(u, 0) + 1
    top = sorted(kinds.items(), key=lambda kv: -kv[1])[:20]
    return {"oov_units": oov_units, "ref_units": total, "oov_samples": samples,
            "oov_distinct": len(kinds), "oov_cer_lower_bound": oov_units / max(1, total),
            "oov_top": [[u, c] for u, c in top]}


def sample_cer(pred, ref, unit):
    p, r = tokenize(normalize(pred), unit), tokenize(normalize(ref), unit)
    return edit_distance(p, r) / max(1, len(r))


@torch.no_grad()
def predict(model, loader, device):
    """Greedy CTC decoding over a loader. Returns (preds, refs, mean CTC loss).
    Seq2seq models (TrOCR) decode with their own decode() and report their own (cross-entropy) loss."""
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)     # same as training/trainer.py
    preds, refs, tot, n = [], [], 0.0, 0
    vocab = loader.dataset.vocab
    for imgs, tgts, tlens, texts in loader:
        if getattr(model, "seq2seq", False):
            imgs = imgs.to(device)
            tot += model.loss(imgs, texts).item() * imgs.size(0)
            n += imgs.size(0)
            preds += model.decode(imgs)
            refs += texts
            continue
        logits = model(imgs.to(device)).float()
        lp = logits.log_softmax(-1).transpose(0, 1)
        ilens = torch.full((lp.size(1),), lp.size(0), dtype=torch.long)
        tot += ctc(lp.cpu(), tgts, ilens, tlens).item() * imgs.size(0)
        n += imgs.size(0)
        preds += [vocab.decode_greedy(s) for s in logits.argmax(-1).cpu().tolist()]
        refs += texts
    return preds, refs, tot / max(1, n)


def _clean(s):
    return s.replace("\t", " ").replace("\n", " ")


def evaluate_run(exp_dir, ckpt="best.pt", split="test", batch_size=64, device=None,
                 hf_path=None, num_workers=0, limit=None, quiet=False):
    from khmer_data.line_sources import load_lines
    device = pick_device(device)
    model, vocab, cfg, ck = load_run(exp_dir, ckpt, device)
    d = cfg["data"]
    dsrc = {k: v for k, v in d.items() if k != "lines"} | {"hf_path": hf_path} if hf_path else d
    splits = load_lines(dsrc, verbose=not quiet)
    if split not in splits:
        raise KeyError(f"split {split!r} not in {list(splits)}")
    ds = splits[split]
    if limit:
        ds = ds.select(range(min(len(ds), limit)))
    data = HFRecognitionDataset(ds, vocab, d["img_h"], d["img_w"], augment=False)
    loader = DataLoader(data, batch_size, shuffle=False, collate_fn=collate, num_workers=num_workers)

    t0 = time.time()
    preds, refs, loss = predict(model, loader, device)
    sec = time.time() - t0
    m = compute_metrics(preds, refs, vocab.unit)      # identical to Trainer.evaluate
    sources = ds["source"]
    by_source = {}
    for s in sorted(set(sources)):                    # e.g. report the gold test set on its own
        ix = [i for i, x in enumerate(sources) if x == s]
        ms = compute_metrics([preds[i] for i in ix], [refs[i] for i in ix], vocab.unit)
        by_source[s] = {"n": len(ix), "cer": ms["cer"], "exact_acc": ms["exact_acc"], "wer": ms["wer"]}
    res = {"exp": exp_dir.replace("\\", "/"), "split": split, "ckpt": ckpt,
           "ckpt_epoch": (ck or {}).get("epoch"), "ckpt_val_cer": (ck or {}).get("best_cer"),
           "cer": m["cer"], "wer": m["wer"], "exact_acc": m["exact_acc"], "loss": loss,
           "n": len(refs), "by_source": by_source, "unit": vocab.unit, "vocab_size": len(vocab),
           **({} if getattr(model, "seq2seq", False) else oov_stats(refs, vocab)),
           "arch": cfg["model"].get("arch", "svtr"), "seed": cfg.get("seed"),
           "init_from": cfg["model"].get("init_from"), "data": hf_path or d.get("lines") or d.get("hf_path"),
           "limit": limit, "device": str(device), "sec": sec,
           "date": time.strftime("%Y-%m-%d %H:%M:%S")}

    tag = "" if ckpt == "best.pt" else "_" + os.path.splitext(os.path.basename(ckpt))[0]
    if limit:                                         # a debugging subset never replaces the real result
        tag += f"_limit{limit}"
    rp = os.path.join(exp_dir, f"{split}_results{tag}.json")
    pp = os.path.join(exp_dir, f"{split}_predictions{tag}.tsv")
    if split == "test" and os.path.exists(rp) and not quiet:
        print(f"note: overwriting {rp} (test should be reported once per experiment)")
    with open(rp, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    with open(pp, "w", encoding="utf-8") as f:
        f.write("idx\tgt\tpred\tcer\tsource\n")
        for i, (r, p) in enumerate(zip(refs, preds)):
            f.write(f"{i}\t{_clean(normalize(r))}\t{_clean(normalize(p))}\t{sample_cer(p, r, vocab.unit):.4f}"
                    f"\t{sources[i]}\n")
    if not quiet:
        print(f"{exp_dir} [{split}, {ckpt}, epoch {res['ckpt_epoch']}] n={res['n']} "
              f"CER={res['cer']:.4f} exact={res['exact_acc']:.4f} WER={res['wer']:.4f} (indicative) "
              f"loss={loss:.4f} | " + (f"OOV units {res['oov_units']}/{res['ref_units']} "
              f"-> CER lower bound {res['oov_cer_lower_bound']:.4f} | " if "oov_units" in res else "")
              + f"{sec:.1f}s on {device}")
        for s, v in by_source.items():
            print(f"  {s:45s} n={v['n']:5d} CER={v['cer']:.4f} exact={v['exact_acc']:.4f}")
        print(f"  wrote {rp} and {pp}")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", nargs="+", required=True, help="one or more run dirs")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    ap.add_argument("--hf-path", default=None, help="evaluate on this saved DatasetDict instead of the run's data")
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="first N samples only (debugging)")
    a = ap.parse_args(argv)
    out = []
    for e in a.exp:
        if not os.path.isfile(os.path.join(e, a.ckpt)):
            sys.exit(f"missing checkpoint: {os.path.join(e, a.ckpt)}")
        out.append(evaluate_run(e, a.ckpt, a.split, a.batch_size, a.device, a.hf_path,
                                a.num_workers, a.limit))
    return out


if __name__ == "__main__":
    main()
