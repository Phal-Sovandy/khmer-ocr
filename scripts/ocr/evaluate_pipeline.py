"""End-to-end OCR evaluation (detection + reading order + recognition).
Reports: end-to-end P/R/F1 (IoU>=thr AND exact text), CER/WER on GT-matched detections,
and page-level CER/WER in reading order. Use --det-cache so all recognizers see identical boxes."""
import argparse
import json
import os

import sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
sys.path.insert(0, ROOT)

from khmer_data.preprocessing import normalize
from detection.dataset import load_rgb, read_annotations
from detection.detector import DBDetector
from detection.metrics import match, prf
from evaluation.metrics import compute_metrics
from pipeline.ocr_pipeline import OCRPipeline
from pipeline.reading_order import join_text, reading_order
from pipeline.recognizer import Recognizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--rec-exp", required=True)
    ap.add_argument("--rec-ckpt", default="best.pt")
    ap.add_argument("--det-ckpt", default=None)
    ap.add_argument("--det-cache", default=None, help="load detections from this json (fixed detector)")
    ap.add_argument("--save-det-cache", default=None)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    assert a.det_ckpt or a.det_cache, "need --det-ckpt or --det-cache"

    cache = json.load(open(a.det_cache)) if a.det_cache else {}
    det = DBDetector.from_checkpoint(a.det_ckpt) if a.det_ckpt else None
    rec = Recognizer(a.rec_exp, a.rec_ckpt)
    pipe = OCRPipeline(det, rec)
    unit = rec.vocab.unit

    tp = n_pred = n_gt = 0
    pair_p, pair_r, page_p, page_r = [], [], [], []
    for r in read_annotations(a.ann, a.root):
        img = load_rgb(r["path"])
        dets = cache.get(r["rel"])
        if dets is None:
            dets = det.detect(img)
            cache[r["rel"]] = dets
        res = pipe.run(img, detections=dets)
        items = res["items"]
        m = match([i["box"] for i in items], [i["det_score"] for i in items],
                  r["polygons"], r["ignore"], a.iou)
        for gi, pi in m["matches"].items():
            pair_p.append(items[pi]["text"])
            pair_r.append(r["texts"][gi])
            tp += normalize(items[pi]["text"]) == normalize(r["texts"][gi])
        n_pred += len(items) - len(m["ignored"])
        n_gt += m["n_gt"]
        keep = [i for i, ig in enumerate(r["ignore"]) if not ig]
        order, ids = reading_order([r["polygons"][i] for i in keep])
        page_r.append(join_text([r["texts"][keep[k]] for k in order], ids))
        page_p.append(res["text"])

    e2e = prf(tp, n_pred - tp, n_gt - tp)
    out = {"end_to_end": e2e,
           "matched_line_recognition": compute_metrics(pair_p, pair_r, unit) if pair_p else None,
           "page_level": compute_metrics(page_p, page_r, unit),
           "n_pages": len(page_r), "iou_thr": a.iou}
    print(json.dumps(out, indent=1))
    if a.save_det_cache:
        json.dump(cache, open(a.save_det_cache, "w"))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
