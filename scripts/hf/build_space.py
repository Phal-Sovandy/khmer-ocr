"""Assemble a Hugging Face Space (Docker SDK) that runs demo/app.py with the models from the Hub.

    python scripts/hf/build_space.py --repo <user>/khmer-ocr-models      # -> hf_export/space/
    hf upload <user>/khmer-ocr-demo hf_export/space . --repo-type space --private

The Space downloads the weights at startup (OCR_HF_REPO). If the model repo is private, add a read token
as the Space secret HF_TOKEN (Space settings -> Variables and secrets).
Test it locally first:
    docker build -t khmer-ocr-demo hf_export/space
    docker run -p 7860:7860 -e HF_TOKEN=$(cat ~/.cache/huggingface/token) khmer-ocr-demo
"""
import argparse
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CODE = ["demo/app.py", "demo/index.html", "docs/logo.png", "scripts/evaluate.py",
        "models", "khmer_data", "evaluation"]

REQUIREMENTS = """\
torch==2.15.0          # 2.16 breaks the CNN-BiLSTM LSTM on CPU (oneDNN "could not create a primitive")
torchvision==0.29.2
transformers==5.27.1
safetensors
huggingface_hub
pyyaml
pillow
numpy
fastapi
uvicorn[standard]
python-multipart
"""

DOCKERFILE = """\
FROM python:3.11-slim
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH HF_HOME=/home/user/.cache/huggingface \\
    OCR_HF_REPO={repo} OCR_DEMO_DEVICE=cpu
WORKDIR /home/user/app
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
COPY --chown=user . .
EXPOSE 7860
CMD ["python", "demo/app.py", "--host", "0.0.0.0", "--port", "7860", "--device", "cpu"]
"""

README = """\
---
title: Khmer Handwritten OCR
emoji: ✍️
colorFrom: indigo
colorTo: red
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Read a handwritten Khmer text line with six models
---

# Khmer Handwritten OCR demo

Upload a photo of one handwritten Khmer text line, pick a model (or all six) and see what each one reads,
the image the model actually sees after preprocessing, its confidence and the time it takes.
Runs on CPU: the CTC models answer in well under a second; TrOCR takes a few seconds per line.

Models: [{repo}](https://huggingface.co/{repo}) · Code and report:
[github.com/Phal-Sovandy/khmer-ocr](https://github.com/Phal-Sovandy/khmer-ocr)
"""


def build(out, repo):
    if os.path.isdir(out):
        shutil.rmtree(out)
    for rel in CODE:
        src, dst = os.path.join(ROOT, rel), os.path.join(out, rel)
        if os.path.isdir(src):
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        else:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
    for name, text in (("requirements.txt", REQUIREMENTS), ("Dockerfile", DOCKERFILE.format(repo=repo)),
                       ("README.md", README.format(repo=repo)), (".dockerignore", "__pycache__\n*.pyc\n")):
        with open(os.path.join(out, name), "w", encoding="utf-8") as f:
            f.write(text)
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, help="model repo on the Hub, <user>/khmer-ocr-models")
    ap.add_argument("--out", default=os.path.join(ROOT, "hf_export", "space"))
    a = ap.parse_args()
    build(a.out, a.repo)
