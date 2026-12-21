import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from models.crnn import CRNNRecognizer


def test_crnn_output_shape():
    model = CRNNRecognizer(num_classes=120).eval()
    with torch.no_grad():
        logits = model(torch.randn(2, 3, 32, 512))
    assert logits.shape == (2, 128, 120)


if __name__ == "__main__":
    test_crnn_output_shape()
    print("ok")
