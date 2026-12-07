import cv2
import numpy as np
import pyclipper
from shapely.geometry import Polygon


def order_points(pts):
    pts = np.asarray(pts, np.float32)
    s, d = pts.sum(1), pts[:, 1] - pts[:, 0]
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
                    np.float32)                                    # TL, TR, BR, BL


def mini_box(contour):
    rect = cv2.minAreaRect(np.asarray(contour, np.float32).reshape(-1, 1, 2))
    return order_points(cv2.boxPoints(rect)), min(rect[1])


def box_score(prob, pts):
    h, w = prob.shape
    x0, x1 = int(np.clip(np.floor(pts[:, 0].min()), 0, w - 1)), int(np.clip(np.ceil(pts[:, 0].max()), 0, w - 1))
    y0, y1 = int(np.clip(np.floor(pts[:, 1].min()), 0, h - 1)), int(np.clip(np.ceil(pts[:, 1].max()), 0, h - 1))
    mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
    cv2.fillPoly(mask, [(pts - [x0, y0]).astype(np.int32)], 1)
    return float(cv2.mean(np.ascontiguousarray(prob[y0:y1 + 1, x0:x1 + 1]), mask)[0])


def unclip(pts, ratio):
    pg = Polygon(pts)
    if pg.length <= 0 or pg.area <= 0:
        return None
    d = pg.area * ratio / pg.length
    pco = pyclipper.PyclipperOffset()
    pco.AddPath([(int(round(x)), int(round(y))) for x, y in pts], pyclipper.JT_ROUND,
                pyclipper.ET_CLOSEDPOLYGON)
    res = pco.Execute(d)
    return np.array(res[0], np.float32) if res else None


class DBPostProcess:
    """Probability map (network-input resolution) -> quads in ORIGINAL image coordinates."""
    def __init__(self, thresh=0.3, box_thresh=0.6, unclip_ratio=1.5, min_size=3, max_candidates=1000):
        self.thresh, self.box_thresh, self.ratio = thresh, box_thresh, unclip_ratio
        self.min_size, self.max_c = min_size, max_candidates

    def __call__(self, prob, scale, orig_hw):
        H, W = orig_hw
        bitmap = (prob > self.thresh).astype(np.uint8) * 255
        contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in contours[:self.max_c]:
            if len(c) < 3:
                continue
            pts, side = mini_box(c)
            if side < self.min_size:
                continue
            score = box_score(prob, pts)
            if score < self.box_thresh:
                continue
            big = unclip(pts, self.ratio)
            if big is None:
                continue
            pts, side = mini_box(big)
            if side < self.min_size + 2:
                continue
            pts = pts / scale
            pts[:, 0], pts[:, 1] = np.clip(pts[:, 0], 0, W - 1), np.clip(pts[:, 1], 0, H - 1)
            out.append({"box": pts.round(2).tolist(), "score": score})
        return out
