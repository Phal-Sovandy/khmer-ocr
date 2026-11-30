"""Annotation format (JSON Lines, one document image per line):
{"image": "imgs/a.jpg", "polygons": [[[x,y],...], ...], "texts": ["...", ...], "ignore": [false, ...]}
`texts` and `ignore` are optional; a text equal to "###" is treated as an ignore region."""
import json
import os
import random

import cv2
import numpy as np
import pyclipper
import torch
from shapely.geometry import Polygon
from torch.utils.data import Dataset

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def read_annotations(path, root):
    recs = []
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        polys = [np.array(p, np.float32) for p in r["polygons"]]
        texts = r.get("texts", [""] * len(polys))
        ign = r.get("ignore") or [t == "###" for t in texts]
        recs.append({"rel": r["image"], "path": os.path.join(root, r["image"]),
                     "polygons": polys, "texts": texts, "ignore": [bool(x) for x in ign]})
    return recs


def load_rgb(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def resize_pad(img, size):
    """Long side -> size, pad bottom/right with white. Returns (img, scale)."""
    h, w = img.shape[:2]
    s = size / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    out = np.full((size, size, 3), 255, np.uint8)
    out[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, s


def to_tensor(img):
    return ((img.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)


def _ipath(poly):
    return [(int(round(x)), int(round(y))) for x, y in poly]


def shrink_poly(poly, ratio):
    pg = Polygon(poly)
    d = pg.area * (1 - ratio ** 2) / max(pg.length, 1e-6)
    pco = pyclipper.PyclipperOffset()
    pco.AddPath(_ipath(poly), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    res = pco.Execute(-d)
    return np.array(res[0], np.int32) if res else None


def _point_seg_dist(xs, ys, p1, p2):
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    t = np.clip(((xs - p1[0]) * dx + (ys - p1[1]) * dy) / (dx * dx + dy * dy + 1e-9), 0, 1)
    return np.sqrt((xs - (p1[0] + t * dx)) ** 2 + (ys - (p1[1] + t * dy)) ** 2)


def draw_border(poly, canvas, mask, ratio):
    h, w = canvas.shape
    pg = Polygon(poly)
    d = pg.area * (1 - ratio ** 2) / max(pg.length, 1e-6)
    pco = pyclipper.PyclipperOffset()
    pco.AddPath(_ipath(poly), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    res = pco.Execute(d)
    if not res or d <= 0:
        return
    padded = np.array(res[0], np.int32)
    cv2.fillPoly(mask, [padded], 1.0)
    x0, x1 = max(0, padded[:, 0].min()), min(w - 1, padded[:, 0].max())
    y0, y1 = max(0, padded[:, 1].min()), min(h - 1, padded[:, 1].max())
    if x1 < x0 or y1 < y0:
        return
    xs = np.arange(x0, x1 + 1, dtype=np.float32)[None, :]
    ys = np.arange(y0, y1 + 1, dtype=np.float32)[:, None]
    n = len(poly)
    dist = np.min([_point_seg_dist(xs, ys, poly[i], poly[(i + 1) % n]) for i in range(n)], 0)
    dist = np.clip(dist / d, 0, 1)
    canvas[y0:y1 + 1, x0:x1 + 1] = np.maximum(1 - dist, canvas[y0:y1 + 1, x0:x1 + 1])


def make_labels(h, w, polys, ignores, shrink_ratio=0.4, tmin=0.3, tmax=0.7, min_side=3):
    gt = np.zeros((h, w), np.float32)
    mask = np.ones((h, w), np.float32)
    thr = np.zeros((h, w), np.float32)
    thr_mask = np.zeros((h, w), np.float32)
    for poly, ign in zip(polys, ignores):
        poly = np.asarray(poly, np.float32).copy()
        if len(poly) < 3:
            continue
        poly[:, 0] = np.clip(poly[:, 0], 0, w - 1)
        poly[:, 1] = np.clip(poly[:, 1], 0, h - 1)
        pg = Polygon(poly)
        if not pg.is_valid or pg.area < 1:
            continue
        bw, bh = poly[:, 0].max() - poly[:, 0].min(), poly[:, 1].max() - poly[:, 1].min()
        if ign or min(bw, bh) < min_side:
            cv2.fillPoly(mask, [poly.astype(np.int32)], 0)
            continue
        shr = shrink_poly(poly, shrink_ratio)
        if shr is None:
            cv2.fillPoly(mask, [poly.astype(np.int32)], 0)
            continue
        cv2.fillPoly(gt, [shr], 1.0)
        draw_border(poly, thr, thr_mask, shrink_ratio)
    thr = thr * (tmax - tmin) + tmin
    return {"shrink_map": gt, "shrink_mask": mask, "thresh_map": thr, "thresh_mask": thr_mask}


def augment(img, polys):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), random.uniform(-10, 10), random.uniform(0.7, 1.3))
    img = cv2.warpAffine(img, M, (w, h), borderValue=(255, 255, 255))
    polys = [(M[:, :2] @ p.T).T + M[:, 2] for p in polys]
    a, b = random.uniform(0.7, 1.3), random.uniform(-30, 30)
    img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
    return img, polys


class DetDataset(Dataset):
    def __init__(self, ann_path, root, size=960, train=True, aug=True, shrink_ratio=0.4,
                 tmin=0.3, tmax=0.7):
        assert size % 32 == 0
        self.recs = read_annotations(ann_path, root)
        self.size, self.train, self.aug = size, train, aug
        self.sr, self.tmin, self.tmax = shrink_ratio, tmin, tmax

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        r = self.recs[i]
        img, polys = load_rgb(r["path"]), [p.copy() for p in r["polygons"]]
        if self.train and self.aug:
            img, polys = augment(img, polys)
        img, s = resize_pad(img, self.size)
        polys = [p * s for p in polys]
        lab = make_labels(self.size, self.size, polys, r["ignore"], self.sr, self.tmin, self.tmax)
        out = {"img": torch.from_numpy(to_tensor(img))}
        out.update({k: torch.from_numpy(v) for k, v in lab.items()})
        return out
