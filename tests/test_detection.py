import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from detection.dataset import make_labels, shrink_poly
from detection.loss import DBLoss
from detection.metrics import match, prf
from detection.model import DBNetPP
from detection.postprocess import DBPostProcess
from pipeline.reading_order import reading_order
from pipeline.roi import crop_rectified
import cv2


def test_model_shapes_and_loss():
    m = DBNetPP("resnet18", pretrained=False)
    x = torch.randn(2, 3, 256, 256)
    m.train()
    o = m(x)
    assert o["prob"].shape == (2, 1, 256, 256) and o["binary"].shape == (2, 1, 256, 256)
    polys = [np.array([[40, 60], [200, 60], [200, 100], [40, 100]], np.float32)]
    lab = make_labels(256, 256, polys, [False])
    batch = {k: torch.from_numpy(v)[None].repeat(2, 1, 1) for k, v in lab.items()}
    loss, parts = DBLoss()(o, batch)
    loss.backward()
    assert torch.isfinite(loss)
    m.eval()
    assert list(m(x).keys()) == ["prob"]


def test_labels():
    poly = np.array([[40, 60], [200, 60], [200, 100], [40, 100]], np.float32)
    lab = make_labels(256, 256, [poly], [False])
    assert 0 < lab["shrink_map"].sum() < 160 * 40
    assert lab["thresh_mask"].sum() > 160 * 40 * 0.9
    assert lab["thresh_map"].min() >= 0.3 - 1e-6 and lab["thresh_map"].max() <= 0.7 + 1e-6
    ig = make_labels(256, 256, [poly], [True])
    assert ig["shrink_map"].sum() == 0 and ig["shrink_mask"][80, 100] == 0


def test_postprocess_recovers_box():
    poly = np.array([[40, 60], [160, 60], [160, 90], [40, 90]], np.float32)
    shr = shrink_poly(poly, 0.4)
    prob = np.zeros((256, 256), np.float32)
    cv2.fillPoly(prob, [shr], 0.95)
    res = DBPostProcess()(prob, 1.0, (256, 256))
    assert len(res) == 1
    from detection.metrics import _poly, _iou
    assert _iou(_poly(res[0]["box"]), _poly(poly)) > 0.6


def test_metrics_and_ignore():
    gt = [[[0, 0], [10, 0], [10, 10], [0, 10]], [[20, 0], [30, 0], [30, 10], [20, 10]]]
    pr = [[[0, 0], [10, 0], [10, 10], [0, 10]], [[21, 1], [29, 1], [29, 9], [21, 9]],
          [[50, 50], [60, 50], [60, 60], [50, 60]]]
    r = match(pr, [0.9, 0.8, 0.7], gt, [False, True])
    assert len(r["matches"]) == 1 and r["fp"] == [2] and r["ignored"] == [1]
    assert prf(1, 1, 0)["recall"] == 1.0


def test_reading_order():
    box = lambda x, y: np.array([[x, y], [x + 40, y], [x + 40, y + 10], [x, y + 10]])
    boxes = [box(100, 52), box(0, 0), box(0, 50), box(100, 2)]
    order, ids = reading_order(boxes)
    assert order == [1, 3, 2, 0] and ids == [0, 0, 1, 1]


def test_roi():
    img = np.random.randint(0, 255, (100, 200, 3), np.uint8)
    quad = [[10, 10], [110, 10], [110, 40], [10, 40]]
    assert crop_rectified(img, quad).shape == (30, 100, 3)


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
