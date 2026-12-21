"""
Predict Khmer handwriting text for line images using a trained run.

    python predict.py --run runs\\mild60_h64 image1.png image2.jpg
    python predict.py --run runs\\mild60_h64 some_folder
Results are printed and saved to <run>\\predictions.txt (UTF-8).

Input must be ONE TEXT LINE per image, cropped tightly (like the dataset's
line images), not a whole page.
"""
import argparse, glob, json, os, sys

import numpy as np
import torch
from PIL import Image

import khmer_crnn as k

sys.stdout.reconfigure(encoding="utf-8")

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("paths", nargs="+")
a = ap.parse_args()

cfg = json.load(open(os.path.join(a.run, "config.json")))
k.H = cfg["height"]
vocab = k.Vocab(json.load(open(os.path.join(a.run, "vocab.json"), encoding="utf-8"))[1:])
model = k.build_model(cfg.get("arch", "base"), len(vocab.itos), pretrained=False)
model.load_state_dict(torch.load(os.path.join(a.run, "best.pt"), map_location="cpu"))
model.eval()

files = []
for p in a.paths:
    if os.path.isdir(p):
        for ext in ("png", "jpg", "jpeg", "bmp", "webp"):
            files += glob.glob(os.path.join(p, f"*.{ext}"))
    else:
        files.append(p)

lines = []
with torch.no_grad():
    for f in sorted(files):
        img = Image.open(f).convert("L")
        w, h = img.size
        nw = min(max(int(round(w * k.H / h / 4)) * 4, 16), k.MAX_W)
        img = img.resize((nw, k.H), Image.BILINEAR)
        x = (torch.from_numpy(np.asarray(img, dtype=np.float32)) / 255.0 - 0.5) / 0.5
        ids = model(x[None, None]).argmax(-1)[:, 0].numpy()
        text = vocab.decode_greedy(ids)
        lines.append(f"{os.path.basename(f)}\t{text}")
        print(lines[-1])

out = os.path.join(a.run, "predictions.txt")
open(out, "w", encoding="utf-8").write("\n".join(lines))
print("saved", out)
