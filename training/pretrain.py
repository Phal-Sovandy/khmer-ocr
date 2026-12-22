"""Contrastive pretraining loop shared by experiments B (character level) and C (text-line level).

CLI CONTRACT (used by scripts/run_experiments.py)
-----------------------------------------
Pretrain:
    python -m training.pretrain_character --config configs/B1/pretrain.yaml      [--seed N] [--resume PATH|auto] [--name NAME]
    python -m training.pretrain_textline  --config configs/C1/pretrain.yaml      [--seed N] [--resume PATH|auto] [--name NAME] [--init-from ENC.pt]

  Run dir   = <cfg.out_dir>/<cfg.name>; with --seed N the name gets the suffix _s<N>
              (same rule as scripts/train.py), e.g. experiments/B1/pretrain_char_s1.
  --resume  continue from a last.pt; "auto" = <run dir>/last.pt if it exists, else start fresh.
  --init-from  overrides pretrain.init_from (start from a previously pretrained encoder; the
              pos_embed is interpolated if the input size differs, e.g. 48x96 -> 48x1100).
              The config's init_from is NOT seed-aware: with --seed, pass the seeded path.
  Outputs in the run dir:
      encoder.pt          final encoder (factory.save_encoder format) -> the one to fine-tune from
      encoder_best.pt     encoder with the best monitoring retrieval accuracy (diagnostic, see below)
      last.pt             full state (encoder + head + optimizer + scheduler + scaler) for --resume
      log.jsonl           one JSON record per epoch
      config.yaml         the config actually used (after CLI overrides)
  The run is finished when encoder.pt exists.

Fine-tune (CTC, identical settings to the from-scratch counterpart; only the init differs):
    python scripts/train.py --config configs/B1/finetune.yaml [--seed N --init-from experiments/B1/pretrain_char_sN/encoder.pt]
  configs/<ID>/finetune.yaml already sets model.init_from to the UNSEEDED encoder; with --seed N
  the orchestrator must pass the seeded encoder via --init-from (scripts/train.py does not rewrite it).

Config (pretrain.yaml)
----------------------
    name, seed, out_dir
    data:     img_h, img_w, augment, aug_strength (scales ContrastiveAugment, 1.0 = preset), limit,
              dataset_kwargs (extra kwargs for the dataset constructor, e.g. cross_sample) +
              level-specific source keys (see pretrain_character.py / pretrain_textline.py)
    model:    identical to the fine-tuning counterpart's model block (A1 or A2)
    pretrain: temperature, same_id (mask|positive|none), proj_dim, proj_hidden, pool (mean|meanmax),
              init_from, tensor_aug (null or {erase_p, erase_scale, erase_ratio}: extra random
              erasing per view on top of the dataset augmentation; "strong augmentation" ablation)
    train:    epochs, batch_size, lr, weight_decay, warmup_epochs, min_lr, grad_clip, num_workers,
              amp (CUDA only), amp_dtype (auto|bf16|fp16), deterministic,
              max_steps_per_epoch (optional cap for huge datasets)
    monitor:  n (pairs; 0 disables), every (epochs), batch_size

Model selection: no val/test data is touched. encoder.pt is the LAST epoch (standard SimCLR
practice; the fine-tuning experiments use it, so no selection happens on anything downstream).
For diagnostics, a fixed subset of `monitor.n` TRAINING samples is re-augmented with a fixed seed
at each check, and cross-view top-1 retrieval (view-1 embedding -> nearest view-2 embedding, a
hit if the ids match) is measured on the pooled encoder features h; the best epoch is saved as
encoder_best.pt. It uses only the self-supervised ids (no text labels), but the subset is also
trained on, so it measures augmentation invariance, not generalisation.
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Subset

from losses.contrastive_loss import contrastive_stats, nt_xent
from models.contrastive_encoder import ContrastiveModel
from models.factory import build_encoder, load_encoder, save_encoder
from training.trainer import append_csv, get_device, set_seed


# ----------------------------------------------------------------------------- config / CLI
def load_config(path, seed=None, name=None, init_from=None):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if name:
        cfg["name"] = name
    if seed is not None:
        cfg["seed"] = seed
        cfg["name"] = f"{cfg['name']}_s{seed}"
    cfg.setdefault("pretrain", {})
    if init_from:
        cfg["pretrain"]["init_from"] = init_from
    return cfg


def run_dir(cfg):
    return os.path.join(cfg["out_dir"], cfg["name"])


def main(build_dataset, description, argv=None):
    """Shared CLI. build_dataset(cfg) -> Dataset of (view1, view2, int id), or (dataset, sampler)."""
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None, help="override cfg seed; run name gets _s<seed>")
    ap.add_argument("--name", default=None, help="override cfg name")
    ap.add_argument("--resume", default=None, help="last.pt to resume from, or 'auto'")
    ap.add_argument("--init-from", default=None, help="start from this encoder.pt (overrides pretrain.init_from)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.seed, a.name, a.init_from)
    resume = a.resume
    if resume == "auto":
        p = os.path.join(run_dir(cfg), "last.pt")
        resume = p if os.path.exists(p) else None
    set_seed(cfg["seed"], cfg["train"].get("deterministic", False))
    ds = build_dataset(cfg)
    ds, sampler = ds if isinstance(ds, tuple) else (ds, None)
    print(f"pretraining samples: {len(ds)}")
    return run_pretraining(cfg, ds, resume=resume, sampler=sampler)


# ----------------------------------------------------------------------------- helpers
def _schedule(opt, t, steps_per_epoch):
    """Linear warmup then a single cosine decay to min_lr, stepped per batch."""
    warm = int(t.get("warmup_epochs", 0) * steps_per_epoch)
    total = max(1, t["epochs"] * steps_per_epoch)
    floor = t.get("min_lr", 0.0) / t["lr"]

    def f(step):
        if step < warm:
            return 1e-3 + (1 - 1e-3) * step / warm
        p = min(1.0, (step - warm) / max(1, total - warm))
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * p))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


class TensorAug:
    """Extra per-view random erasing on the batch tensor (strong-augmentation ablation)."""
    def __init__(self, erase_p=0.5, erase_scale=(0.02, 0.1), erase_ratio=(0.3, 3.3)):
        from torchvision.transforms import RandomErasing
        self.op = RandomErasing(p=erase_p, scale=tuple(erase_scale), ratio=tuple(erase_ratio), value=0)

    def __call__(self, x):
        return torch.stack([self.op(im) for im in x])


def _amp(cfg, device):
    """(autocast dtype or None, GradScaler or None). AMP only on CUDA; bf16 when supported."""
    t = cfg["train"]
    if device.type != "cuda" or not t.get("amp", True):
        return None, None
    want = t.get("amp_dtype", "auto")
    bf16 = want == "bf16" or (want == "auto" and torch.cuda.is_bf16_supported())
    dtype = torch.bfloat16 if bf16 else torch.float16
    scaler = None if bf16 else torch.amp.GradScaler("cuda")
    return dtype, scaler


@torch.no_grad()
def monitor_retrieval(model, ds, device, batch_size=128, seed=0):
    """Cross-view top-1 retrieval on a fixed subset with a fixed augmentation seed (global RNG
    state is restored afterwards). Accuracy on pooled encoder features (h) and projections (z)."""
    state = random.getstate(), np.random.get_state(), torch.get_rng_state()
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    was_training = model.training
    model.eval()
    H1, H2, Z1, Z2, I = [], [], [], [], []
    try:
        for v1, v2, ids in DataLoader(ds, batch_size, shuffle=False, num_workers=0):
            for v, H, Z in ((v1, H1, Z1), (v2, H2, Z2)):
                h = model.features(v.to(device)).float()
                H.append(nn.functional.normalize(h, dim=1))
                Z.append(nn.functional.normalize(model.head(h).float(), dim=1))
            I.append(torch.as_tensor(ids).to(device))
    finally:
        random.setstate(state[0]); np.random.set_state(state[1]); torch.set_rng_state(state[2])
        model.train(was_training)
    ids = torch.cat(I)
    out = {}
    for key, A, B in (("h", H1, H2), ("z", Z1, Z2)):
        a, b = torch.cat(A), torch.cat(B)
        out[f"mon_top1_{key}"] = (ids[(a @ b.t()).argmax(1)] == ids).float().mean().item()
    return out


# ----------------------------------------------------------------------------- main loop
def run_pretraining(cfg, train_ds, resume=None, device=None, sampler=None):
    """sampler: optional torch Sampler replacing the default seeded shuffle (e.g. class-balanced)."""
    d, t, p = cfg["data"], cfg["train"], cfg.get("pretrain", {}) or {}
    mon = cfg.get("monitor", {}) or {}
    device = device or get_device()
    out = run_dir(cfg)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)   # the config actually used

    img_size = (d["img_h"], d["img_w"])
    encoder = build_encoder(cfg, img_size)
    if p.get("init_from") and not resume:          # on resume the weights come from last.pt
        load_encoder(encoder, p["init_from"])
    model = ContrastiveModel(encoder, p.get("proj_dim", 128), p.get("proj_hidden", 512),
                             p.get("pool", "mean")).to(device)
    print(f"device: {device}  encoder params (M): {sum(q.numel() for q in encoder.parameters()) / 1e6:.2f}")

    workers = t.get("num_workers", 0)
    shuffle_gen = torch.Generator().manual_seed(cfg["seed"])
    loader = DataLoader(train_ds, t["batch_size"], shuffle=sampler is None, sampler=sampler, drop_last=True,
                        generator=None if sampler is not None else shuffle_gen,
                        num_workers=workers, pin_memory=device.type == "cuda",
                        persistent_workers=workers > 0)
    if len(loader) == 0:
        raise ValueError(f"dataset ({len(train_ds)}) is smaller than one batch ({t['batch_size']})")
    spe = min(len(loader), t.get("max_steps_per_epoch") or len(loader))

    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    sched = _schedule(opt, t, spe)
    amp_dtype, scaler = _amp(cfg, device)
    tensor_aug = TensorAug(**p["tensor_aug"]) if p.get("tensor_aug") else None
    temperature, same_id = p.get("temperature", 0.1), p.get("same_id", "mask")

    mon_ds = None
    if mon.get("n", 0) > 0:
        rng = np.random.default_rng(cfg["seed"])
        idx = sorted(rng.choice(len(train_ds), min(mon["n"], len(train_ds)), replace=False).tolist())
        mon_ds = Subset(train_ds, idx)

    epoch, step, best = 0, 0, -1.0
    if resume:
        ck = torch.load(resume, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        if scaler is not None and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        epoch, step, best = ck["epoch"], ck["step"], ck["best"]
        shuffle_gen.manual_seed(cfg["seed"] + epoch)   # don't replay epoch 1's order after resuming
        print(f"resumed from {resume} at epoch {epoch}")

    log = open(os.path.join(out, "log.jsonl"), "a", encoding="utf-8")
    while epoch < t["epochs"]:
        model.train()
        t0, sums, n, skipped = time.time(), {}, 0, 0
        for i, (v1, v2, ids) in enumerate(loader):
            if i >= spe:
                break
            if tensor_aug is not None:
                v1, v2 = tensor_aug(v1), tensor_aug(v2)
            x = torch.cat([v1, v2]).to(device, non_blocking=True)    # one pass: BN sees both views
            ids = torch.as_tensor(ids).to(device)
            if amp_dtype is not None:
                with torch.autocast("cuda", dtype=amp_dtype):
                    z = model(x)
            else:
                z = model(x)
            z1, z2 = z.float().chunk(2)
            loss = nt_xent(z1, z2, ids, temperature, same_id)        # computed in float32
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):                             # keep the schedule aligned
                skipped += 1
                sched.step(); step += 1
                continue
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
                opt.step()
            sched.step()
            step += 1
            for k, v in {"loss": loss.item(), **contrastive_stats(z1.detach(), z2.detach(), ids)}.items():
                sums[k] = sums.get(k, 0.0) + v
            n += 1
        epoch += 1
        rec = {"epoch": epoch, "step": step, **{k: v / max(1, n) for k, v in sums.items()},
               "lr": opt.param_groups[0]["lr"], "skipped_nonfinite": skipped}
        if mon_ds is not None and (epoch % mon.get("every", 1) == 0 or epoch == t["epochs"]):
            rec.update(monitor_retrieval(model, mon_ds, device, mon.get("batch_size", 128), cfg["seed"]))
            if rec["mon_top1_h"] > best:
                best = rec["mon_top1_h"]
                save_encoder(model.encoder, os.path.join(out, "encoder_best.pt"), cfg, img_size,
                             epoch=epoch, mon_top1_h=best)
        rec["sec"] = time.time() - t0
        print(json.dumps(rec))
        log.write(json.dumps(rec) + "\n")
        append_csv(os.path.join(out, "metrics.csv"), rec)
        log.flush()
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict() if scaler is not None else None,
                    "epoch": epoch, "step": step, "best": best, "cfg": cfg},
                   os.path.join(out, "last.pt"))
    log.close()
    save_encoder(model.encoder, os.path.join(out, "encoder.pt"), cfg, img_size, epoch=epoch, step=step)
    print(f"saved {os.path.join(out, 'encoder.pt')}")
    return out
