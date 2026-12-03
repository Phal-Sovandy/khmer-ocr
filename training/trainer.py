import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn

from evaluation.metrics import compute_metrics


def get_device():
    """CUDA if available, else Apple GPU (MPS), else CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed, deterministic=False):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


class Trainer:
    def __init__(self, model, vocab, cfg, out_dir, device):
        self.model, self.vocab, self.cfg, self.dir = model.to(device), vocab, cfg, out_dir
        self.device = device
        t = cfg["train"]
        self.opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
        self.ctc = nn.CTCLoss(blank=0, zero_infinity=True)
        self.use_amp = bool(t["amp"]) and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.epoch, self.best_cer, self.sched = 0, float("inf"), None
        os.makedirs(out_dir, exist_ok=True)

    def _make_sched(self, steps_per_epoch):
        t = self.cfg["train"]
        total, warm = t["epochs"] * steps_per_epoch, t["warmup_epochs"] * steps_per_epoch

        def f(s):
            if s < warm:
                return (s + 1) / max(1, warm)
            return 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, f)

    def save(self, name):
        torch.save({"model": self.model.state_dict(), "opt": self.opt.state_dict(),
                    "sched": self.sched.state_dict() if self.sched else None,
                    "scaler": self.scaler.state_dict(), "epoch": self.epoch,
                    "best_cer": self.best_cer, "cfg": self.cfg},
                   os.path.join(self.dir, name))

    def resume(self, path):
        ck = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ck["model"]); self.opt.load_state_dict(ck["opt"])
        self.scaler.load_state_dict(ck["scaler"])
        self.epoch, self.best_cer = ck["epoch"], ck["best_cer"]
        self._pending_sched = ck["sched"]

    def _loss(self, imgs, tgts, tlens):
        with torch.autocast(self.device.type, enabled=self.use_amp):
            logits = self.model(imgs)
        lp = logits.float().log_softmax(-1).transpose(0, 1)     # (T,B,V)
        ilens = torch.full((lp.size(1),), lp.size(0), dtype=torch.long)
        return self.ctc(lp, tgts, ilens, tlens)

    def train_epoch(self, loader):
        self.model.train()
        tot, n = 0.0, 0
        for imgs, tgts, tlens, _ in loader:
            imgs = imgs.to(self.device, non_blocking=True)
            loss = self._loss(imgs, tgts, tlens)
            self.opt.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.opt)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg["train"]["grad_clip"])
            self.scaler.step(self.opt); self.scaler.update(); self.sched.step()
            tot += loss.item() * imgs.size(0); n += imgs.size(0)
        return tot / max(1, n)

    @torch.no_grad()
    def evaluate(self, loader):
        self.model.eval()
        preds, refs, tot, n = [], [], 0.0, 0
        for imgs, tgts, tlens, texts in loader:
            imgs = imgs.to(self.device)
            logits = self.model(imgs)
            lp = logits.float().log_softmax(-1).transpose(0, 1)
            ilens = torch.full((lp.size(1),), lp.size(0), dtype=torch.long)
            tot += self.ctc(lp, tgts, ilens, tlens).item() * imgs.size(0); n += imgs.size(0)
            for seq in logits.argmax(-1).cpu().tolist():
                preds.append(self.vocab.decode_greedy(seq))
            refs += texts
        m = compute_metrics(preds, refs, self.vocab.unit)
        m["loss"] = tot / max(1, n)
        return m

    def fit(self, train_loader, val_loader):
        self._make_sched(len(train_loader))
        if getattr(self, "_pending_sched", None):
            self.sched.load_state_dict(self._pending_sched)
        log = open(os.path.join(self.dir, "log.jsonl"), "a", encoding="utf-8")
        while self.epoch < self.cfg["train"]["epochs"]:
            t0 = time.time()
            tr = self.train_epoch(train_loader)
            self.epoch += 1
            val = self.evaluate(val_loader)
            rec = {"epoch": self.epoch, "train_loss": tr, **{f"val_{k}": v for k, v in val.items()},
                   "lr": self.opt.param_groups[0]["lr"], "sec": time.time() - t0}
            print(json.dumps(rec)); log.write(json.dumps(rec) + "\n"); log.flush()
            if val["cer"] < self.best_cer:           # validation-based selection
                self.best_cer = val["cer"]; self.save("best.pt")
            self.save("last.pt")
