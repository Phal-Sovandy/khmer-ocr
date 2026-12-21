"""Detection evaluated on its own. Also writes a detection cache for the fixed-detector protocol."""
import argparse
import json
import time

import torch

import os
import sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
sys.path.insert(0, ROOT)

from detection.dataset import read_annotations
from detection.detector import DBDetector
from detection.metrics import evaluate_detector


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ann", default=None, help="defaults to data.test_ann from the checkpoint config")
    ap.add_argument("--root", default=None)
    ap.add_argument("--iou", type=float, nargs="+", default=[0.5, 0.7])
    ap.add_argument("--save-det-cache", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    det = DBDetector.from_checkpoint(a.ckpt)
    cfg = torch.load(a.ckpt, map_location="cpu")["cfg"]
    recs = read_annotations(a.ann or cfg["data"]["test_ann"], a.root or cfg["data"]["root"])

    cache = {}
    t0 = time.time()
    res = {f"iou_{a.iou[0]}": evaluate_detector(det, recs, a.iou[0], cache)}   # runs detector, fills cache
    res["sec_per_image_incl_io"] = (time.time() - t0) / max(1, len(recs))
    for t in a.iou[1:]:
        res[f"iou_{t}"] = evaluate_detector(det, recs, t, cache)               # reuses cached detections
    res["params"] = sum(p.numel() for p in det.model.parameters())
    print(json.dumps(res, indent=1))
    if a.save_det_cache:
        json.dump(cache, open(a.save_det_cache, "w"))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
