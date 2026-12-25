---
language:
- km
license: mit
library_name: pytorch
pipeline_tag: image-to-text
tags:
- ocr
- handwriting-recognition
- khmer
- ctc
- trocr
---

# Khmer Handwritten OCR: six text-line recognizers

Six models for reading one line of handwritten Khmer, trained and tested in one shared pipeline (same data,
splits, preprocessing, trainer and metric). Code, training configs and the report:
[github.com/Phal-Sovandy/khmer-ocr](https://github.com/Phal-Sovandy/khmer-ocr).

| Folder | Model | Member | Params | Input (H × W) | Test CER | Exact match | CADT gold CER |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `cnn_bilstm` | CNN-BiLSTM | Chim Panhaprasith | 7.2M | 64 × 1464 | **13.53%** | 43.91% | **11.43%** |
| `resnet18_crnn` | ResNet-18 CRNN | Chhi Hangcheav | 4.0M | 64 × 1464 | 15.91% | 41.98% | 15.61% |
| `wavenet_svtr` | WaveNet-SVTR | Phal Sovandy | 4.6M | 48 × 1100 | 16.60% | 38.79% | 16.60% |
| `svtr_t` | SVTR-T | Phal Sovandy | 4.7M | 48 × 1100 | 17.47% | 35.95% | 17.62% |
| `trocr` | TrOCR (fine-tuned) | Vann Vat | 334M | 384 × 384 | 18.40% | **45.05%** | 18.17% |
| `crnn` | CRNN | Mony Meakputsoktheara | 9.1M | 32 × 1100 | 19.52% | 34.47% | 22.23% |

CER is counted over graphemes (Khmer character clusters) on 879 test lines from four sources; the CADT gold
subset (217 lines) is split by writer, so it measures unseen handwriting. The five CTC models decode greedily;
TrOCR generates subword tokens one at a time. Three CTC runs (SVTR-T, WaveNet-SVTR, CNN-BiLSTM) were scored
before the end of their 500-epoch budgets, at their best checkpoint so far.

## Files

Each folder holds `model.safetensors` (fp32 weights only), `config.yaml` (the training config),
`vocab.json` (the 1,871-class grapheme vocabulary; TrOCR keeps its own tokenizer) and `meta.json`.

## Use

```bash
git clone https://github.com/Phal-Sovandy/khmer-ocr && cd khmer-ocr
pip install -r requirements.txt safetensors huggingface_hub
```

```python
import yaml, torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from PIL import Image
from khmer_data.preprocessing import Vocab
from khmer_data.recognition_dataset import image_to_tensor
from models.factory import build_model

d = snapshot_download("{repo}", allow_patterns="cnn_bilstm/*") + "/cnn_bilstm"
cfg = yaml.safe_load(open(f"{d}/config.yaml"))
vocab = Vocab.load(f"{d}/vocab.json")
model = build_model(cfg, vocab, load_pretrained=False)
model.load_state_dict(load_file(f"{d}/model.safetensors"))
model.eval()

x = image_to_tensor(Image.open("line.jpg").convert("RGB"), cfg["data"]["img_h"], cfg["data"]["img_w"])
with torch.no_grad():
    ids = model(x.unsqueeze(0)).argmax(-1)[0].tolist()
print(vocab.decode_greedy(ids))
```

Or run the demo page with every model: `OCR_HF_REPO={repo} python demo/app.py`.

## Training data

SoyVitou/khmer-handwritten-dataset-4.2k (MIT), Thareah/khmer-handwriting (MIT),
LaySopanha/Khmer-Handwritten-Dataset (CC BY 4.0) and the CADT computer-vision course gold set (course use
only; not redistributed here). Input is one cropped text line; whole pages need a text detector first.

## Limitations

Each model keeps its author's input size and hyperparameters, and every model was trained once (seed 42),
so small gaps between models are not reliable. Long essay lines (the Thareah set) are the hardest case for
every model (23–31% CER). Graphemes never seen in training cannot be produced by the CTC models.
