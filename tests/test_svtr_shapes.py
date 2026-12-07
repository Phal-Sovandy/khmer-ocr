import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from models.svtr import SVTRRecognizer, svtr_tiny


def test_original_shapes():
    cfg = svtr_tiny()                          # 32x100
    m = SVTRRecognizer(cfg, num_classes=100).eval()
    assert m.encoder.stage_hw == [(8, 25), (4, 25), (2, 25)]
    out = m(torch.randn(2, 3, 32, 100))
    assert out.shape == (2, 25, 100)
    print("params (M):", sum(p.numel() for p in m.parameters()) / 1e6)  # paper: ~4.1M w/ 37-class head


def test_khmer_width():
    cfg = svtr_tiny(img_size=(32, 400))
    m = SVTRRecognizer(cfg, num_classes=120).eval()
    assert m(torch.randn(1, 3, 32, 400)).shape == (1, 100, 120)


if __name__ == "__main__":
    test_original_shapes()
    test_khmer_width()
    print("ok")
