import argparse
import json
import math
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import yaml
from torch.utils.data import DataLoader

from detection.dataset import DetDataset, read_annotations
from detection.detector import DBDetector
from detection.loss import DBLoss
from detection.metrics import evaluate_detector
from detection.model import build_detector
from training.trainer import get_device, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    set_seed(cfg["seed"])
    t, d = cfg["train"], cfg["data"]
    out = os.path.join(cfg["out_dir"], cfg["name"])
    os.makedirs(out, exist_ok=True)
    shutil.copy(args.config, os.path.join(out, "config.yaml"))

    device = get_device()
    model = build_detector(cfg["model"]).to(device)
    print("params (M):", sum(p.numel() for p in model.parameters()) / 1e6)
    crit = DBLoss(cfg["loss"]["alpha"], cfg["loss"]["beta"], cfg["loss"]["ohem"])
    ds = DetDataset(d["train_ann"], d["root"], d["size"], train=True, aug=d.get("aug", True))
    loader = DataLoader(ds, t["batch_size"], shuffle=True, num_workers=t["num_workers"],
                        pin_memory=device.type == "cuda", drop_last=True)
    val_recs = read_annotations(d["val_ann"], d["root"])

    opt = torch.optim.Adam(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    total, warm = t["epochs"] * len(loader), t["warmup_epochs"] * len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / max(1, warm) if s < warm else
                                              0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    use_amp = bool(t["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    epoch, best_f1 = 0, -1.0
    if args.resume:
        ck = torch.load(args.resume, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        epoch, best_f1 = ck["epoch"], ck["best_f1"]

    def save(name):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch, "best_f1": best_f1, "cfg": cfg}, os.path.join(out, name))

    log = open(os.path.join(out, "log.jsonl"), "a", encoding="utf-8")
    while epoch < t["epochs"]:
        model.train()
        t0 = time.time()
        tot, n = 0.0, 0
        for b in loader:
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            with torch.autocast(device.type, enabled=use_amp):
                o = model(b["img"])
            loss, parts = crit(o, b)                       # loss computed outside autocast (fp32)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
            n += 1
        epoch += 1
        rec = {"epoch": epoch, "train_loss": tot / max(1, n), "lr": opt.param_groups[0]["lr"],
               "sec": time.time() - t0}
        if epoch % t["eval_every"] == 0 or epoch == t["epochs"]:
            m = evaluate_detector(DBDetector(model, cfg, device), val_recs)
            model.train()
            rec.update({f"val_{k}": v for k, v in m.items() if k in ("precision", "recall", "f1")})
            if m["f1"] > best_f1:
                best_f1 = m["f1"]
                save("best.pt")
        print(json.dumps(rec))
        log.write(json.dumps(rec) + "\n")
        log.flush()
        save("last.pt")


if __name__ == "__main__":
    main()
