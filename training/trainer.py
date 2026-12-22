import contextlib
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn

from evaluation.metrics import compute_metrics


def append_csv(path, rec):
    """Append one epoch record to a CSV (same numbers as log.jsonl), for Excel / pandas / plotting.
    A key not seen before (e.g. a monitor that runs every few epochs) adds a column: the file is
    rewritten once with the wider header, earlier rows left blank there."""
    cols, rows = None, []
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, newline="", encoding="utf-8") as f:
            r = csv.DictReader(f)
            cols = list(r.fieldnames or [])
            extra = [k for k in rec if k not in cols]
            if extra:
                rows = list(r)
    new = cols is None
    cols = cols or list(rec)
    extra = [k for k in rec if k not in cols]
    if extra:                                        # rewrite with the new columns
        cols += extra
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: rec.get(k, "") for k in cols})


def native_bf16():
    """True only if the GPU computes bf16 in hardware (compute capability >= 8.0: A100, L4, RTX 30xx+).
    torch.cuda.is_bf16_supported() also returns True for emulated bf16 (e.g. T4, sm_75), where
    cuDNN has no bf16 convolution kernels ("unable to find an engine"); those GPUs use fp16."""
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


def get_device():
    """CUDA if available, else Apple GPU (MPS), else CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed, deterministic=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


class Trainer:
    def __init__(self, model, vocab, cfg, out_dir, device):
        self.model, self.vocab, self.cfg, self.dir = model.to(device), vocab, cfg, out_dir
        self.device = device
        t = cfg["train"]
        params = model.parameters()
        if cfg.get("model", {}).get("backbone_lr"):                # pretrained backbone: own LR
            if not hasattr(model, "param_groups"):
                raise ValueError(f"model.backbone_lr is set but {type(model).__name__} has no param_groups()")
            params = model.param_groups(t["lr"], cfg["model"]["backbone_lr"])   # group 0 = head (logged LR)
        self.opt = torch.optim.AdamW(params, lr=t["lr"], weight_decay=t["weight_decay"])
        self.ctc = nn.CTCLoss(blank=0, zero_infinity=True)
        self.seq2seq = getattr(model, "seq2seq", False)   # e.g. TrOCR: own loss + decoding instead of CTC
        self.epoch, self.best_cer = 0, float("inf")
        self.sched, self._pending_sched = None, None
        # mixed precision (CUDA only): the model runs in bf16 (fp16 + loss scaling if bf16 is unsupported),
        # the CTC loss always in float32. train.amp: false turns it off.
        self.amp_dtype, self.scaler = None, None
        if device.type == "cuda" and t.get("amp", True):
            bf16 = t.get("amp_dtype", "auto") == "bf16" or (
                t.get("amp_dtype", "auto") == "auto" and native_bf16())
            self.amp_dtype = torch.bfloat16 if bf16 else torch.float16
            self.scaler = None if bf16 else torch.amp.GradScaler("cuda")
        os.makedirs(out_dir, exist_ok=True)

    def _make_sched(self, steps_per_epoch):
        """Linear warmup, then cosine annealing with warm restarts. Stepped every batch,
        so cycle lengths are in steps: restart_epochs, restart_epochs * restart_mult, ... epochs."""
        t = self.cfg["train"]
        warm = t["warmup_epochs"] * steps_per_epoch
        cos = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.opt, T_0=t["restart_epochs"] * steps_per_epoch,
            T_mult=t["restart_mult"], eta_min=t["min_lr"])
        if warm == 0:
            return cos
        warmup = torch.optim.lr_scheduler.LinearLR(self.opt, start_factor=1e-3, total_iters=warm)
        return torch.optim.lr_scheduler.SequentialLR(self.opt, [warmup, cos], milestones=[warm])

    def _amp(self):
        return (contextlib.nullcontext() if self.amp_dtype is None
                else torch.autocast("cuda", dtype=self.amp_dtype))

    def _forward(self, imgs):
        with self._amp():
            return self.model(imgs)

    def save(self, name):
        torch.save({"model": self.model.state_dict(), "opt": self.opt.state_dict(),
                    "sched": self.sched.state_dict(), "epoch": self.epoch,
                    "best_cer": self.best_cer, "cfg": self.cfg,
                    "scaler": self.scaler.state_dict() if self.scaler else None},
                   os.path.join(self.dir, name))

    def resume(self, path):
        ck = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ck["model"])
        self.opt.load_state_dict(ck["opt"])
        self.epoch, self.best_cer = ck["epoch"], ck["best_cer"]
        if self.scaler is not None and ck.get("scaler"):
            self.scaler.load_state_dict(ck["scaler"])
        self._pending_sched = ck.get("sched")        # loaded in fit(), once steps per epoch is known

    def _loss(self, imgs, tgts, tlens, texts):
        if self.seq2seq:
            with self._amp():
                return self.model.loss(imgs, texts).float()
        logits = self._forward(imgs)
        lp = logits.float().log_softmax(-1).transpose(0, 1)     # (T,B,V), CTC in float32
        ilens = torch.full((lp.size(1),), lp.size(0), dtype=torch.long)
        return self.ctc(lp, tgts, ilens, tlens)

    def train_epoch(self, loader):
        self.model.train()
        tot, n = 0.0, 0
        for imgs, tgts, tlens, texts in loader:
            imgs = imgs.to(self.device, non_blocking=True)
            loss = self._loss(imgs, tgts, tlens, texts)
            self.opt.zero_grad(set_to_none=True)
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.opt)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg["train"]["grad_clip"])
                self.scaler.step(self.opt)
                self.scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg["train"]["grad_clip"])
                self.opt.step()
            self.sched.step()
            tot += loss.item() * imgs.size(0)
            n += imgs.size(0)
        return tot / max(1, n)

    @torch.no_grad()
    def evaluate(self, loader):
        self.model.eval()
        preds, refs, tot, n = [], [], 0.0, 0
        for imgs, tgts, tlens, texts in loader:
            imgs = imgs.to(self.device)
            if self.seq2seq:
                with self._amp():
                    tot += self.model.loss(imgs, texts).item() * imgs.size(0)
                    preds += self.model.decode(imgs)
            else:
                logits = self._forward(imgs).float()
                lp = logits.log_softmax(-1).transpose(0, 1)
                ilens = torch.full((lp.size(1),), lp.size(0), dtype=torch.long)
                tot += self.ctc(lp, tgts, ilens, tlens).item() * imgs.size(0)
                for seq in logits.argmax(-1).cpu().tolist():
                    preds.append(self.vocab.decode_greedy(seq))
            n += imgs.size(0)
            refs += texts
        m = compute_metrics(preds, refs, self.vocab.unit)
        m["loss"] = tot / max(1, n)
        return m

    def fit(self, train_loader, val_loader):
        self.sched = self._make_sched(len(train_loader))
        if self._pending_sched:
            self.sched.load_state_dict(self._pending_sched)
            for g, lr in zip(self.opt.param_groups, self.sched.get_last_lr()):
                g["lr"] = lr                         # load_state_dict doesn't restore the optimizer's LR
        log = open(os.path.join(self.dir, "log.jsonl"), "a", encoding="utf-8")
        while self.epoch < self.cfg["train"]["epochs"]:
            t0 = time.time()
            tr = self.train_epoch(train_loader)
            self.epoch += 1
            val = self.evaluate(val_loader)
            rec = {"epoch": self.epoch, "train_loss": tr, **{f"val_{k}": v for k, v in val.items()},
                   "lr": self.opt.param_groups[0]["lr"], "sec": time.time() - t0}
            print(json.dumps(rec))
            log.write(json.dumps(rec) + "\n")
            log.flush()
            append_csv(os.path.join(self.dir, "metrics.csv"), rec)
            if val["cer"] < self.best_cer:           # validation-based selection
                self.best_cer = val["cer"]
                self.save("best.pt")
            self.save("last.pt")
