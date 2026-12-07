import numpy as np
from shapely.geometry import Polygon

from detection.dataset import load_rgb


def _poly(p):
    g = Polygon(np.asarray(p, float))
    return g if g.is_valid else g.buffer(0)


def _iou(a, b):
    try:
        inter = a.intersection(b).area
        union = a.area + b.area - inter
        return inter / union if union > 0 else 0.0
    except Exception:
        return 0.0


def match(pred_boxes, pred_scores, gt_polys, gt_ignore, iou_thr=0.5, ignore_overlap=0.5):
    """Greedy matching by descending score. Predictions matched to / covered by ignore regions
    are neither TP nor FP. Returns {'matches': {gt_idx: pred_idx}, 'fp': [...], 'ignored': [...], 'n_gt': int}."""
    P, G = [_poly(p) for p in pred_boxes], [_poly(g) for g in gt_polys]
    order = np.argsort(-np.asarray(pred_scores, float)) if len(P) else []
    used, matches, fp, ign = set(), {}, [], []
    for pi in order:
        best, best_iou = -1, 0.0
        for gi, g in enumerate(G):
            if gi in used:
                continue
            v = _iou(P[pi], g)
            if v > best_iou:
                best, best_iou = gi, v
        if best >= 0 and best_iou >= iou_thr:
            used.add(best)
            if gt_ignore[best]:
                ign.append(int(pi))
            else:
                matches[best] = int(pi)
            continue
        covered = any(gt_ignore[gi] and P[pi].area > 0 and
                      P[pi].intersection(g).area / P[pi].area > ignore_overlap
                      for gi, g in enumerate(G))
        (ign if covered else fp).append(int(pi))
    return {"matches": matches, "fp": fp, "ignored": ign, "n_gt": int(sum(not x for x in gt_ignore))}


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def evaluate_detector(detector, recs, iou_thr=0.5, cache=None):
    """recs from read_annotations. If `cache` (dict rel_path -> detections) is given it is used
    instead of running the detector, and is filled otherwise."""
    tp = fp = fn = 0
    for r in recs:
        if cache is not None and r["rel"] in cache:
            dets = cache[r["rel"]]
        else:
            dets = detector.detect(load_rgb(r["path"]))
            if cache is not None:
                cache[r["rel"]] = dets
        m = match([d["box"] for d in dets], [d["score"] for d in dets], r["polygons"], r["ignore"], iou_thr)
        tp += len(m["matches"])
        fp += len(m["fp"])
        fn += m["n_gt"] - len(m["matches"])
    return {**prf(tp, fp, fn), "tp": tp, "fp": fp, "fn": fn, "iou_thr": iou_thr}
