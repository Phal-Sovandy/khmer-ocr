# Run the demo with the models from Hugging Face

The trained models are on Hugging Face:
[huggingface.co/kall-me-dy/khmer-ocr-models](https://huggingface.co/kall-me-dy/khmer-ocr-models).
The repo is private for now: ask the repo owner for access, and log in (step 2).

## 1. Get the code and install

```bash
git clone https://github.com/Phal-Sovandy/khmer-ocr
cd khmer-ocr
pip install -r requirements.txt safetensors huggingface_hub
```

## 2. Log in to Hugging Face (needed while the repo is private)

Create a **read** token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens), then:

```bash
hf auth login        # paste the token
```

## 3. Download the models into `experiments/hf/`

```bash
hf download kall-me-dy/khmer-ocr-models --local-dir experiments/hf                          # all 6 (1.5 GB)
hf download kall-me-dy/khmer-ocr-models --local-dir experiments/hf --include "cnn_bilstm/*"  # or one model
```

The folders must end up like this (one folder per model, all four files inside):

```
khmer-ocr/
  experiments/
    hf/
      cnn_bilstm/      config.yaml  vocab.json  meta.json  model.safetensors   (27 MB)
      resnet18_crnn/   ...                                                     (16 MB)
      wavenet_svtr/    ...                                                     (18 MB)
      svtr_t/          ...                                                     (18 MB)
      crnn/            ...                                                     (35 MB)
      trocr/           ...                                                     (1.5 GB)
```

Downloading by hand from the website works too (**Files and versions** tab): keep the same folder names.
`experiments/` is in `.gitignore`, so the weights never end up in Git.

## 4. Run the demo

Run it from the `khmer-ocr` folder (not from inside `demo/`):

```bash
python demo/app.py           # then open http://127.0.0.1:8000
```

The model list shows every folder from step 3. Upload one cropped handwritten text line, pick a model or
**all models**, and read the predictions. Options: `--device cpu`, `--port 8080`.

No download step: the demo can also fetch the models itself on start-up (after step 2):

```bash
OCR_HF_REPO=kall-me-dy/khmer-ocr-models python demo/app.py              # macOS / Linux
$env:OCR_HF_REPO="kall-me-dy/khmer-ocr-models"; python demo/app.py      # Windows PowerShell
```

## Problems

- **401 / Repository not found**: no access yet, or not logged in (step 2).
- **"No trained runs found"**: the folders are not where step 3 shows, or you started the demo from another folder.
- **TrOCR is slow** (about 1 s per line on a laptop): it writes the text token by token; the other models take milliseconds.
- **Only one line per image**: a whole page or a very wide image gets squeezed to the model's input width.
