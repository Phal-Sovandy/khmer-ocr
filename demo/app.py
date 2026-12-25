"""Local test page: upload a text-line image, pick a trained model, see the predicted text.

    python demo/app.py                       # then open http://127.0.0.1:8000  (API docs: /docs)
    python demo/app.py --port 8080 --device cpu

Lists every run under experiments/ that has config.yaml + best.pt (or last.pt). Models are loaded on
first use and kept in memory. Other model sources (folders with config.yaml + model.safetensors, as
scripts/hf/export_models.py writes them):
    OCR_MODELS_DIR=hf_export/models python demo/app.py           # a local folder
    OCR_HF_REPO=<user>/khmer-ocr-models python demo/app.py       # a Hub repo (HF_TOKEN if private) Preprocessing is image_to_tensor(), the same function training and
evaluation use, so what you see here is what the model sees at test time.
Needs: pip install fastapi "uvicorn[standard]" python-multipart
"""
import argparse
import base64
import glob
import io
import json
import os
import sys
import time
from threading import Lock

import numpy as np
import torch
import uvicorn
import yaml
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageOps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from khmer_data.preprocessing import Vocab, normalize
from khmer_data.recognition_dataset import image_to_tensor
from models.factory import build_model
from scripts.evaluate import pick_device, torch_load

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.environ.get("OCR_MODELS_DIR") or os.path.join(ROOT, "experiments")
if os.environ.get("OCR_HF_REPO"):                                    # e.g. on a Hugging Face Space
    from huggingface_hub import snapshot_download
    EXP = snapshot_download(os.environ["OCR_HF_REPO"], token=os.environ.get("HF_TOKEN") or None)
CKPTS = ("model.safetensors", "best.pt", "last.pt")
MAX_BYTES = 20 * 1024 * 1024
DEVICE = pick_device(os.environ.get("OCR_DEMO_DEVICE", "auto"))
CACHE, LOCK = {}, Lock()
# Runs left out of the model list and "all" (ids as /models gives them). --show-all lists them again.
HIDDEN = {
    "A1_svtr_tiny_aug-hf-trained",      # old 200-epoch SVTR-T run on the HF data only, not comparable
}

app = FastAPI(title="Khmer OCR model test",
              description="Upload one text-line image and run it through a trained recognizer.")


# ---------------------------------------------------------------- models

def discover():
    """Run dirs with a config and a checkpoint -> list of dicts for the model picker."""
    runs = []
    for cfg_path in sorted(glob.glob(os.path.join(EXP, "**", "config.yaml"), recursive=True)):
        d = os.path.dirname(cfg_path)
        if os.path.relpath(d, EXP).replace("\\", "/") in HIDDEN:
            continue
        ckpt = next((c for c in CKPTS if os.path.isfile(os.path.join(d, c))), None)
        if not ckpt:
            continue
        try:
            cfg = yaml.safe_load(open(cfg_path, encoding="utf-8"))
        except Exception:
            continue
        m = cfg.get("model", {})
        arch = m.get("arch", "svtr")
        variant = m.get("variant") if arch in ("svtr", "wavenet_svtr") else None
        runs.append({"id": os.path.relpath(d, EXP).replace("\\", "/"), "name": read_meta(d).get("name"),
                     "arch": arch, "variant": variant,
                     "ckpt": ckpt, "img": [cfg["data"]["img_h"], cfg["data"]["img_w"]],
                     "best_cer": best_cer(d)})
    return runs


def read_meta(run_dir):
    """meta.json of an exported model (name, epoch, best_val_cer, ...), {} for a training run dir."""
    p = os.path.join(run_dir, "meta.json")
    return json.load(open(p, encoding="utf-8")) if os.path.isfile(p) else {}


def best_cer(run_dir):
    """Best val CER from log.jsonl (or meta.json) without loading the checkpoint (None if unknown)."""
    p = os.path.join(run_dir, "log.jsonl")
    best = read_meta(run_dir).get("best_val_cer")
    if os.path.isfile(p):
        for line in open(p, encoding="utf-8"):
            try:
                c = json.loads(line).get("val_cer")
            except ValueError:
                continue
            if isinstance(c, (int, float)) and (best is None or c < best):
                best = c
    return best


def load(run_id):
    """Model, vocab, cfg and checkpoint info for one run, cached after the first call."""
    with LOCK:
        if run_id in CACHE:
            return CACHE[run_id]
        d = os.path.normpath(os.path.join(EXP, run_id))
        if not d.startswith(os.path.normpath(EXP) + os.sep) or not os.path.isfile(os.path.join(d, "config.yaml")):
            raise ValueError(f"unknown model {run_id!r}")
        cfg = yaml.safe_load(open(os.path.join(d, "config.yaml"), encoding="utf-8"))
        vp = os.path.join(d, "vocab.json")
        vocab = Vocab.load(vp) if os.path.isfile(vp) else None      # TrOCR has its own tokenizer
        ckpt = next(c for c in CKPTS if os.path.isfile(os.path.join(d, c)))
        if ckpt.endswith(".safetensors"):
            from safetensors.torch import load_file
            meta = read_meta(d)
            ck = {"model": load_file(os.path.join(d, ckpt)), "epoch": meta.get("epoch"),
                  "best_cer": meta.get("best_val_cer")}
        else:
            ck = torch_load(os.path.join(d, ckpt))
        model = build_model(cfg, vocab if vocab is not None else 2, load_pretrained=False)
        model.load_state_dict(ck["model"] if "model" in ck else ck)
        model.to(DEVICE).eval()
        info = {"ckpt": ckpt, "epoch": ck.get("epoch"), "val_cer": ck.get("best_cer")}
        CACHE[run_id] = (model, vocab, cfg, info)
        return CACHE[run_id]


@torch.no_grad()
def recognise(run_id, img):
    model, vocab, cfg, info = load(run_id)
    h, w = cfg["data"]["img_h"], cfg["data"]["img_w"]
    x = image_to_tensor(img, h, w).unsqueeze(0).to(DEVICE)
    t0 = time.time()
    if getattr(model, "seq2seq", False):
        text, conf = model.decode(x)[0], None
    else:
        probs = model(x).float().softmax(-1)[0]                     # (T, C)
        p, ids = probs.max(-1)
        text = vocab.decode_greedy(ids.cpu().tolist())
        keep = ids != 0                                              # confidence over non-blank steps
        conf = float(p[keep].mean()) if keep.any() else None
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    iw, ih = img.size
    return {"model": run_id, "text": normalize(text), "confidence": conf,
            "ms": round((time.time() - t0) * 1000, 1), "squashed": iw * h / ih > w,
            "input": tensor_png(x[0]), **info}


def tensor_png(x):
    """The (3,h,w) model input back to a PNG data URL, to show exactly what the model saw."""
    arr = ((x.cpu().permute(1, 2, 0).numpy() * 0.5 + 0.5) * 255).clip(0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------- routes
# Plain `def` routes: FastAPI runs them in a thread pool, so model inference does not block the server.

@app.get("/", include_in_schema=False)
def index():
    return FileResponse(os.path.join(HERE, "index.html"))


@app.get("/logo.png", include_in_schema=False)
def logo():
    return FileResponse(os.path.join(ROOT, "docs", "logo.png"), media_type="image/png")


@app.get("/models", summary="Trained models found under experiments/ (or OCR_MODELS_DIR / OCR_HF_REPO)")
def models():
    return {"device": str(DEVICE), "models": discover()}


@app.post("/predict", summary="Recognise one text-line image")
def predict(image: UploadFile = File(..., description="one cropped text line"),
            model: str = Form(..., description='a run id from /models, or "all"')):
    data = image.file.read(MAX_BYTES + 1)
    if not data or len(data) > MAX_BYTES:
        raise HTTPException(400, "send one image, at most 20 MB")
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except Exception:
        raise HTTPException(400, "could not read that file as an image")
    ids = [r["id"] for r in discover()] if model == "all" else [model]
    results = []
    for run_id in ids:
        try:
            results.append(recognise(run_id, img))
        except Exception as e:                                       # one broken run must not hide the rest
            results.append({"model": run_id, "error": f"{type(e).__name__}: {e}"})
    return {"results": results}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1", help="127.0.0.1 = this computer only")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    ap.add_argument("--show-all", action="store_true", help="also list the runs in HIDDEN")
    a = ap.parse_args()
    global DEVICE
    DEVICE = pick_device(a.device)
    if a.show_all:
        HIDDEN.clear()
    runs = discover()
    print(f"{len(runs)} model(s) on {DEVICE}: " + ", ".join(r["id"] for r in runs))
    print(f"open http://{a.host}:{a.port}   (API docs: http://{a.host}:{a.port}/docs)")
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
