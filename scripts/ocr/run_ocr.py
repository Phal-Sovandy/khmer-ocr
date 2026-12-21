import argparse
import json
import os

import cv2
import numpy as np

import sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
sys.path.insert(0, ROOT)

from detection.dataset import load_rgb
from detection.detector import DBDetector
from pipeline.ocr_pipeline import OCRPipeline
from pipeline.recognizer import Recognizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--det-ckpt", required=True)
    ap.add_argument("--rec-exp", required=True, help="recognition experiment dir")
    ap.add_argument("--rec-ckpt", default="best.pt")
    ap.add_argument("--out", default=None, help="output prefix; writes .txt .json _vis.jpg")
    a = ap.parse_args()
    img = load_rgb(a.image)
    res = OCRPipeline(DBDetector.from_checkpoint(a.det_ckpt), Recognizer(a.rec_exp, a.rec_ckpt)).run(img)
    print(res["text"])
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        open(a.out + ".txt", "w", encoding="utf-8").write(res["text"])
        json.dump(res, open(a.out + ".json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        vis = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        for k, it in enumerate(res["items"]):
            p = np.array(it["box"], np.int32)
            cv2.polylines(vis, [p], True, (0, 200, 0), 2)
            cv2.putText(vis, str(k), tuple(p[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.imwrite(a.out + "_vis.jpg", vis)

if __name__ == "__main__":
    main()
