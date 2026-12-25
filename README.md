<div align="center">

<img src="docs/logo.png" alt="ខ្មែរ (Khmer) in handwritten ASCII art with a text selection" width="400">

<h1>Khmer Handwritten OCR</h1>

<p><em>Handwritten Khmer text-line recognition: six models, one shared pipeline</em></p>

<p><a href="docs/paper/khmer_ocr_paper.pdf"><b>Read the report (PDF)</b></a> · <a href="docs/paper/Team%2004%20-%20Khmer%20Handwritten%20OCR%20%E2%80%94%20Final%20Project.pdf"><b>Slides (PDF)</b></a> · <a href="https://huggingface.co/kall-me-dy/khmer-ocr-models"><b>Models on Hugging Face</b></a></p>

<p>
  <img src="https://img.shields.io/badge/models-6-ff4a1c" alt="Models: 6">
  <img src="https://img.shields.io/badge/license-MIT-141414" alt="License: MIT">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python 3.11">
  <img src="https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.1+">
  <img src="https://img.shields.io/badge/torchvision-0.16%2B-EE4C2C?logo=pytorch&logoColor=white" alt="torchvision 0.16+">
  <img src="https://img.shields.io/badge/Transformers-4.46%2B-FFD21E?logo=huggingface&logoColor=black" alt="Transformers 4.46+">
  <img src="https://img.shields.io/badge/Datasets-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black" alt="Hugging Face Datasets">
  <img src="https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white" alt="OpenCV 4.x">
  <img src="https://img.shields.io/badge/loss-CTC%20%7C%20seq2seq-141414" alt="Loss: CTC and seq2seq">
</p>

</div>

Khmer handwritten text-line recognition. Each team member builds a recognition model (one member builds two); all models share one data
pipeline, trainer and evaluation, so their results are directly comparable. An optional DBNet++ detector for
full-page OCR is parked (`detection/`, `pipeline/`).

## Team and models

| Member | GitHub | Model | Type | Code | Config | Status (25 December 2026) |
| --- | --- | --- | --- | --- | --- | --- |
| Phal Sovandy | Phal-Sovandy | **SVTR-T** (+ WaveNet-SVTR, see [SVTR](#svtr-phal-sovandy)) | vision transformer, CTC | `models/svtr.py` | `configs/A1/train.yaml` | SVTR-T and WaveNet-SVTR training to 500 epochs: test CER 17.5% and 16.6% so far (checkpoints at epochs 206 and 189) |
| Vann Vat | monotai | **TrOCR** (pretrained `microsoft/trocr-base-handwritten`, fine-tuned) | ViT encoder + Transformer decoder | `models/trocr.py` | `configs/trocr/train.yaml` | Finished, 20 epochs (20 min per epoch, 7 h): best val CER 16.4% (epoch 18), test CER 18.4% |
| Mony Meakputsoktheara | araeht | **CRNN** | VGG-style CNN + BiLSTM, CTC | `models/crnn.py` | `configs/crnn/train.yaml` | Finished, 120 epochs at batch 32: best val CER 17.4%, test CER 19.5% |
| Chim Panhaprasith | CPS168 | **CNN-BiLSTM** | CNN + projection + BiLSTM, CTC | `models/cnn_bilstm.py` | `configs/cnn_bilstm/train.yaml` | Training to 500 epochs (epoch 267 now): best val CER 12.3%, test CER 13.5% |
| Chhi Hangcheav | Hangcheavchhi | **ResNet-18 CRNN** | ImageNet ResNet-18 + BiLSTM, CTC | `models/resnet_crnn.py` | `configs/resnet_crnn/train.yaml` | Stopped at epoch 100 on a 500-epoch schedule (learning rate never decayed; to re-run): best val CER 14.0%, test CER 15.9%. Rebuilt from the member's README (see [notes](#resnet-18-crnn-chhi-hangcheav)) |

### Results (test set, same protocol for every model)

Test set: 879 lines from all four sources; the CADT gold part (217 lines) has only writers not seen in training.
Lower CER is better. **Provisional:** runs marked *in training* were tested at their best checkpoint so far and will
be re-tested once at epoch 500. ResNet-18 CRNN kept the cosine schedule of a 500-epoch run and was stopped at epoch
100 with its learning rate still at 91% of its peak, so it is unfinished too and should be re-run with a 100-epoch
schedule. Full write-up: [docs/paper/khmer_ocr_paper.pdf](docs/paper/khmer_ocr_paper.pdf); slides: [final presentation (PDF)](docs/paper/Team%2004%20-%20Khmer%20Handwritten%20OCR%20%E2%80%94%20Final%20Project.pdf).

| Model | Params | Input | Checkpoint | Test CER | Exact match | Gold CER | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CNN-BiLSTM | 7.2M | 64x1464 | epoch 261 of 500, *in training* | **13.5%** | 43.9% | **11.4%** | `experiments/cnn_bilstm/cnn_bilstm` |
| ResNet-18 CRNN | 4.0M | 64x1464 | epoch 99 of 100, *stopped early* | 15.9% | 42.0% | 15.6% | `experiments/resnet_crnn/resnet_crnn_s42` |
| WaveNet-SVTR (tiny) | 4.6M | 48x1100 | epoch 189 of 500, *in training* | 16.6% | 38.8% | 16.6% | `experiments/A2/wavenet_svtr_s42` |
| SVTR-T | 4.7M | 48x1100 | epoch 206 of 500, *in training* | 17.5% | 36.0% | 17.6% | `experiments/A1/svtr_tiny_aug_s42` |
| TrOCR | 334M | 384x384 | epoch 18 of 20, final | 18.4% | **45.1%** | 18.2% | `experiments/trocr/trocr_base_ft` |
| CRNN | 9.1M | 32x1100 | epoch 115 of 120, final | 19.5% | 34.5% | 22.2% | `experiments/crnn` |

Test results per source, as **CER / exact match** (lower CER and higher exact match are better):

| Model | SoyVitou (225) | Thareah (133) | CADT gold (217) | LaySopanha (304) |
| --- | --- | --- | --- | --- |
| CNN-BiLSTM | 9.0% / 65.8% | 23.4% / 7.5% | 11.4% / 25.8% | 6.8% / 56.6% |
| ResNet-18 CRNN | 10.3% / 64.9% | 25.2% / 6.0% | 15.6% / 21.2% | 7.9% / 55.6% |
| WaveNet-SVTR (tiny) | 9.4% / 62.7% | 25.9% / 3.8% | 16.6% / 19.4% | 8.8% / 50.3% |
| SVTR-T | 10.7% / 57.8% | 27.1% / 3.0% | 17.6% / 13.8% | 9.0% / 50.0% |
| TrOCR | 12.9% / 65.8% | 30.9% / 6.8% | 18.2% / 20.7% | 6.6% / 63.8% |
| CRNN | 12.1% / 56.9% | 27.3% / 5.3% | 22.2% / 10.6% | 10.0% / 47.7% |

- Thareah is the hardest source for every model: its lines are the longest (median 25 graphemes), so almost every
  line has at least one error (exact match 3–8%).
- 49 of the 11,646 test graphemes never occur in training, so no model can reach a CER below 0.42%.

CTC model params are counted with the `lines_v2` grapheme vocabulary (1,871 classes incl. blank); TrOCR keeps its own
50,265-token vocabulary. Numbers come from `<run>/test_results.json` (`scripts/evaluate.py --split test`). The CRNN run was trained as
`experiments/crnn_fast/crnn` (120 epochs, batch 32, `train.restart_epochs: 118`) and its files were moved to `experiments/crnn`. CER is over graphemes; checkpoints are selected on val, and test is used only for reporting.

Speed and size (`python -m evaluation.benchmark`, forward pass only, median, at each model's own input size;
RTX 5060 Ti, and Ryzen 7 9800X3D with 8 threads; 50 timed runs on GPU, 30 on CPU; batch 32 is time per line):

| Model | Params | GFLOPs | GPU, 1 line | GPU, batch 32 | CPU, 1 line | GPU memory, 1 line |
| --- | --- | --- | --- | --- | --- | --- |
| ResNet-18 CRNN | 4.0M | 11.4 | **4.3 ms** | **1.2 ms** | **17.5 ms** | 91 MB |
| WaveNet-SVTR (tiny) | 4.6M | **9.2** | 6.0 ms | 3.6 ms | 34.9 ms | **59 MB** |
| SVTR-T | 4.7M | 28.7 | 8.9 ms | 6.2 ms | 77.2 ms | 254 MB |
| CRNN | 9.1M | 13.9 | 15.0 ms | 1.7 ms | 21.8 ms | 118 MB |
| CNN-BiLSTM | 7.2M | 27.9 | 20.7 ms | 3.1 ms | 40.4 ms | 114 MB |
| TrOCR&nbsp;† | 334M | – | 593 ms | 149 ms | 1,326 ms | – |

† TrOCR decodes autoregressively (one decoder pass per token), so a single forward pass does not measure its speed.
Its row is full greedy decoding of real test lines from the public sets (median over 30 single lines and 3 batches of
32 on the GPU, 15 lines on the CPU), timed on a different machine, an Apple M3 Max laptop (GPU through PyTorch MPS).
It is only a rough comparison, but TrOCR is 17 to 140 times slower per line than the CTC models. Greedy CTC decoding
is not included in the other rows.
Results: `<run>/benchmark_cuda.json` and `benchmark_cpu.json` (the ResNet-18 CRNN row comes from a separate benchmark
run). GFLOPs are from the CUDA run:
the FLOP counter counts attention only on CUDA (the CPU file gives 9.9 for SVTR-T), and SVTR-T's local attention is
computed as masked full attention, so its count includes the masked part.

## Shared pipeline

Every model uses the same:

- **data:** `configs/data/lines_v2.yaml` (all sources combined at load time, same splits, same drops);
- **labels and metric:** NFC-normalized text, CER over Khmer graphemes (`evaluation/metrics.py`);
- **preprocessing and augmentation:** `khmer_data/recognition_dataset.py`, `khmer_data/augmentation.py`;
- **training:** `scripts/train.py` + `training/trainer.py` (AdamW, warmup + one cosine cycle, mixed precision on CUDA, best checkpoint by val CER);
- **evaluation:** `scripts/evaluate.py` (overall and per data source).

Models only differ in `models/<model>.py` and in their config (`model:` and `train:` settings, input size).
Every run uses the same lines: the length cap is min(`max_graphemes` = 200, `data.max_label_len`); models whose
`img_w // 4` differs from 275 (TrOCR, CNN-BiLSTM, ResNet-18 CRNN) set `data.max_label_len: 275`.

![Shared pipeline: data, preprocessing, one model per member, decoding, scoring](docs/architectures/pipeline.png)

### Setup

    git clone https://github.com/Phal-Sovandy/khmer-ocr.git && cd khmer-ocr && git checkout dev
    conda create -n khmer-ocr python=3.11 && conda activate khmer-ocr
    pip install -r requirements.txt

Device is picked automatically: CUDA, then Apple GPU (MPS), then CPU. Mixed precision (`train.amp`, CTC loss in
float32) is only used on CUDA: bf16 on GPUs that compute it in hardware (RTX 30xx and newer, A100, L4), fp16 with loss
scaling otherwise (e.g. Kaggle's T4); force one with `train.amp_dtype: bf16 | fp16`. TrOCR downloads ~1.3 GB on its first run and ResNet-18 CRNN the ImageNet weights
(~45 MB); both are cached (Hugging Face cache: `HF_HOME`).

### Data

Four handwritten Khmer datasets (text lines; LaySopanha is mostly word and short-phrase crops):

| Dataset | Source | License | Train | Val | Test |
| --- | --- | --- | ---: | ---: | ---: |
| SoyVitou Khmer handwritten 4.2k | Hugging Face: [SoyVitou/khmer-handwritten-dataset-4.2k](https://huggingface.co/datasets/SoyVitou/khmer-handwritten-dataset-4.2k) | MIT | 3,710 | 232 | 225 |
| Thareah Khmer handwriting | Hugging Face: [Thareah/khmer-handwriting](https://huggingface.co/datasets/Thareah/khmer-handwriting) | MIT | 2,598 | 132 | 133 |
| CADT course gold set (`khmer_hw_ocr_v1.0_gold`) | CADT Computer Vision course release (both annotators agreed on every label) | course-only: **never commit or upload** | 1,574 | 193 | 217 |
| LaySopanha Khmer handwritten dataset | GitHub: [LaySopanha/Khmer-Handwritten-Dataset](https://github.com/LaySopanha/Khmer-Handwritten-Dataset) | CC BY 4.0 | 2,939 | 378 | 304 |
| **Total** | | | **10,821** | **935** | **879** |

Counts are the lines each model trains and is tested on (after the cleaning below).

**Step 1, the two Hugging Face datasets.** Listed in `configs/data/data_v1.yaml`:

    python scripts/data/build_dataset.py

This downloads both, keeps `image` + `text`, normalizes labels (NFC, zero-width characters removed, whitespace
collapsed), drops empty labels and labels longer than `max_graphemes` (100 in `data_v1.yaml`), removes duplicate images, and splits **by a hash
of the text**, so the same sentence never appears in two splits. Both datasets go into one build (not in Git):

    data/built/khmer_lines_v1/
    ├── all/          # every cleaned row
    ├── splits/       # DatasetDict: train / val / test
    └── report.json   # row counts, drops, per-dataset counts, split hashes

Build v1: 7,093 rows (SoyVitou 4,202 + Thareah 2,891) → train 6,371 / val 364 / test 358. Pin `revision:` to a commit
hash once the data is final.

**Step 2, the other two datasets.** Put them under `data/raw/`:

| Dataset | Where | How | Split |
| --- | --- | --- | --- |
| CADT gold set | `data/raw/khmer_hw_ocr_v1.0_gold/` | copy the course release (`train/ val/ test/` + `metadata.csv`) | kept (writer-disjoint) |
| LaySopanha | `data/raw/Khmer-Handwritten-Dataset/` | `git clone https://github.com/LaySopanha/Khmer-Handwritten-Dataset data/raw/Khmer-Handwritten-Dataset` + `git -C data/raw/Khmer-Handwritten-Dataset lfs pull` | by page, 80/10/10 |

**How they are combined.** Experiment configs point at a recipe, `data.lines: configs/data/lines_v2.yaml`, and
`khmer_data/line_sources.py` combines the datasets every time data is loaded (nothing merged on disk). Each dataset
keeps its own split. Lines longer than `max_graphemes` (200 in `lines_v2.yaml`) or `data.max_label_len` (default
`img_w // 4` = CTC steps) graphemes are dropped, and any val/test text found in train (from any dataset) is removed from
train (372 lines), and any test text found in val is removed from val (18 lines); test is never changed. `scripts/evaluate.py` reports CER for every dataset separately (e.g. the gold test set alone). Each run saves
`data_report.json` (counts, drops, split fingerprints), so you can check two runs saw the same data. Add a dataset to
the recipe before the comparative runs, never between them.

    python tests/test_line_sources.py
    python scripts/data/eda.py --config configs/A1/train.yaml     # stats of the combined data

### Train and evaluate any model

    python scripts/train.py --config configs/<model>/train.yaml [--seed 42]
    python scripts/train.py --config configs/<model>/train.yaml --resume experiments/<model>/<name>/last.pt
    python scripts/evaluate.py --exp experiments/<model>/<name> --split val      # test: once, at the end

`<model>` is `A1` (SVTR-T), `A2` (WaveNet-SVTR), `trocr`, `crnn`, `cnn_bilstm` or `resnet_crnn`. Each run writes to
`experiments/<model>/<name>[_s<seed>]/`: `config.yaml`, `vocab.json`, `data_report.json`, `best.pt` (lowest val CER),
`last.pt`, `log.jsonl` and `metrics.csv` (the same per-epoch numbers, for Excel or pandas). `scripts/evaluate.py` writes `<split>_results.json` and `<split>_predictions.tsv`.

- **Smoke test:** set `data.limit: 200` to train on the first 200 rows of each split, then delete the run folder
  (its `vocab.json` would otherwise be reused by the real run).
- The vocab is built from **train labels only**; unknown graphemes in val/test count as errors.
- CER sits at 1.0 for the first epochs of a CTC model while it predicts only blanks. That is normal.
- Speed and size: `python -m evaluation.benchmark --config configs/<model>/train.yaml --device cpu --vocab-size 1871`
  (with a trained run, `--exp <run>` uses its own vocabulary).
- Error report: `python -m evaluation.visualization errors --exp <run> --n 30 --out reports/errors_<model>.html`.
- Quick look at predictions: `notebooks/test_samples.ipynb`.
- **Training on Kaggle:** `notebooks/kaggle_train.ipynb` (set `RUN`, then Save & Run All; it stops before Kaggle's 12 h
  limit and continues in the next version). Step-by-step guide: `notebooks/kaggle_training_instructions.pdf`.

### Try a model in the browser (demo)

A local test page: upload one text-line image, pick a trained model, read the predicted text.

<p align="center">
  <img src="docs/demo_screenshot.png" alt="The demo page: one handwritten Khmer line uploaded and read by all six models, each with its prediction, checkpoint, validation CER, confidence and time" width="620">
</p>

![Demo flow: the browser uploads an image; the server reads it, resizes it to the model's height, pads it to the model's width, runs the model, decodes the text and sends it back](docs/architectures/demo.png)

    pip install fastapi "uvicorn[standard]" python-multipart     # only if you skipped requirements.txt
    python demo/app.py                                           # open http://127.0.0.1:8000

No trained runs of your own? Download the models from
[Hugging Face](https://huggingface.co/kall-me-dy/khmer-ocr-models) into `experiments/hf/`; step by step in
[demo/instruction.md](demo/instruction.md).

- The model list is every run under `experiments/` that has a `config.yaml` and a checkpoint (`best.pt`, else
  `last.pt`), with its best val CER (runs in `HIDDEN` in `demo/app.py` are left out; `--show-all` lists them). Pick one model, or **all models** to compare them side by side.
- It shows the text, the confidence (CTC models), the time and the checkpoint epoch, plus **what the model saw**: the
  image after `image_to_tensor`, the same preprocessing as training and evaluation.
- Upload, drag and drop, or paste (Ctrl+V). Use **one cropped line**: a whole page or a very wide image is squeezed to
  the model's input width (the page warns you).
- Options: `--port 8080`, `--device cpu`, `--show-all`, `--host`. API docs at `/docs`. It runs on this computer only (`127.0.0.1`).
- Trying it while a model is training works: a run's `best.pt` is read the first time you pick it; restart the demo
  to load a newer checkpoint.

### Hugging Face (models and demo Space)

The six trained models: [huggingface.co/kall-me-dy/khmer-ocr-models](https://huggingface.co/kall-me-dy/khmer-ocr-models)
(private for now). To run the demo with them, see [demo/instruction.md](demo/instruction.md). A Docker Space for
the demo needs a Hugging Face PRO subscription, so the demo runs locally for now.

`scripts/hf/` packages the six trained models for the Hub (weights only, as `model.safetensors`, with
`config.yaml`, `vocab.json` and `meta.json`; no per-line predictions) and builds a Docker Space that runs the demo
with them. Output goes to `hf_export/`, which is not in Git.

    python scripts/hf/export_models.py --repo <user>/khmer-ocr-models    # hf_export/models/ (+ model card)
    python scripts/hf/build_space.py --repo <user>/khmer-ocr-models      # hf_export/space/
    hf auth login                                                        # write token
    hf repos create <user>/khmer-ocr-models --private
    hf upload <user>/khmer-ocr-models hf_export/models . --repo-type model
    hf repos create <user>/khmer-ocr-demo --type space --space-sdk docker --private
    hf upload <user>/khmer-ocr-demo hf_export/space . --repo-type space

With a private model repo, add a read token as the Space secret `HF_TOKEN`. The demo also loads exported models
locally: `OCR_MODELS_DIR=hf_export/models python demo/app.py`, or `OCR_HF_REPO=<user>/khmer-ocr-models`.

### Adding or changing your model

1. Put the network in `models/<model>.py`. A CTC model maps `(B, 3, img_h, img_w)` images in [-1, 1] to logits
   `(B, T, num_classes)` with class 0 = blank (see `models/crnn.py`). A model with its own tokenizer and decoding sets
   `seq2seq = True` and provides `loss(imgs, texts)` and `decode(imgs)` (see `models/trocr.py`).
2. Register it in `models/factory.py` under a new `model.arch`.
3. Copy `configs/A1/train.yaml` to `configs/<model>/train.yaml`, change `model:`, `train:`, `img_h`/`img_w` and
   `out_dir`; keep `data.lines` and `data.unit`, and set `data.max_label_len: 275` if your `img_w // 4` differs.
4. Add a test in `tests/` (see `tests/test_member_models.py`) and run a smoke test with `data.limit: 200`.

### Team rules

- Same data recipe (`configs/data/lines_v2.yaml`) and label unit (`grapheme`) for every model.
- Select checkpoints on val only; use test only for reporting, never for selection or tuning.
- CER is over graphemes. WER splits on spaces, which Khmer mostly doesn't use, so treat it as indicative only.

### Tests

`python tests/<file>.py`: `test_svtr_shapes.py`, `test_wavenet_shapes.py`, `test_contrastive.py`,
`test_contrastive_data.py`, `test_evaluation.py`, `test_line_sources.py`, `test_detection.py`, `test_trocr.py`,
`test_member_models.py`. All pass.

## Models

Diagrams: block height shows the feature-map height, the label under each block is its output shape (C × H × W, or
steps × features once the line is a sequence), and vermilion marks the part that reads the whole line in context.
Regenerate them with `python docs/architectures/draw_architectures.py` (the demo diagram with `draw_demo.py`, the
logo with `draw_logo.py`).

### SVTR (Phal Sovandy)

![SVTR-T architecture](docs/architectures/svtr.png)

SVTR-T trained from scratch (A1) and a WaveNet-style variant of it (A2). Input 48x1100 (T = 275 CTC steps): about
99% of lines fit without squashing.

| Item | Files | Status |
| --- | --- | --- |
| Preprocessing, vocab, SVTR-T, CTC trainer, metrics, HF data build | `khmer_data/`, `models/svtr.py`, `training/trainer.py` | Done |
| **A1** SVTR-T from scratch on all four sources, 500 epochs (test CER 17.5% at epoch 206); an earlier 200-epoch run on the two HF sets reached 29.5% val CER | `configs/A1/train.yaml` | Training |
| **A2** WaveNet-SVTR: gated local conv, non-causal dilated global conv | `models/convolution_blocks.py`, `models/wavenet_svtr.py`, `configs/A2/train.yaml` | Training (test CER 16.6% at epoch 189) |
| Test-set evaluation | `scripts/evaluate.py` | Done |
| Efficiency benchmark (params, FLOPs, latency, memory, size) | `evaluation/benchmark.py` | Done (all CTC models; TrOCR decoding timed separately) |

Status key: **Done** = verified by running it. **Training** = run in progress. Further SVTR experiments (contrastive
pretraining, ablations) are listed under [Implementation: next steps](#implementation-next-steps).

**SVTR-T deviations from the paper**

- D1: input 48x1100 (T = 275) instead of 32x100; height and width configurable.
- D2: Khmer vocabulary; blank = index 0.
- D3: pure linear CTC head, no auxiliary heads.
- D4: final 1x1 conv implemented as an equivalent `nn.Linear`.
- D5: learned positional embedding tied to `img_size` (fixed width per run).

Still to verify against PaddleOCR `ppocr/modeling/backbones/rec_svtr.py`: post-norm block order, LayerNorm eps,
final LayerNorm after stage 3, drop-path 0.1, last_drop 0.1, local window [7, 11], merging conv,
param count (~4.1M in paper at 32x100; ours 4.72M at 48x1100 with the 1,871-class Khmer vocab, 4.36M without the CTC head), `svtr_small` values (placeholders).

**Known limitations and open decisions**

- Schedule: every model trains with one cosine cycle after warmup (no restarts). Budgets: 500 epochs for SVTR-T,
  WaveNet-SVTR and CNN-BiLSTM, 120 for CRNN, 100 for ResNet-18 CRNN (schedule still sized for 500) and 20 for TrOCR. The A1 run
  reported above (200 epochs, val CER 29.5%) used the earlier cosine-restart schedule and earlier data, so it is not
  comparable to the 500-epoch runs.

### TrOCR (Vann Vat)

![TrOCR architecture](docs/architectures/trocr.png)

Pretrained `microsoft/trocr-base-handwritten` (ViT encoder + Transformer decoder) fine-tuned on our data, wrapped
in `models/trocr.py`. It is not a CTC model: it uses its own BPE tokenizer (~5.2–5.4 tokens per Khmer grapheme, longest
line ~490 tokens) and autoregressive decoding, so it provides `loss()` and `decode()` that the trainer and
evaluation call instead of CTC. Lines are resized into 384x384. Fine-tuning: lr 5e-5, batch 8, 20 epochs.

### CRNN (Mony Meakputsoktheara)

![CRNN architecture](docs/architectures/crnn.png)

VGG-style CNN (height 32 → 1) + 2-layer BiLSTM (256) + CTC, from branch `crnn`; the layers are unchanged.
Input 32x1100 (T = 275). The member's settings: lr 5e-4, batch 16, 120 epochs. `configs/crnn/train.yaml` now uses the shared 500-epoch
schedule; the reported run used 120 epochs at batch 32 (`train.restart_epochs: 118`).

### CNN-BiLSTM (Chim Panhaprasith)

![CNN-BiLSTM architecture](docs/architectures/cnn_bilstm.png)

CNN (conv-BN-ReLU) → flatten height → linear projection → 2-layer BiLSTM (256) → CTC, ported unchanged from the
member's notebook (branch `feature/cnn-bilstm-ctc`); the model converts our RGB input to grayscale as the original did.
Input 64x1464 (T = 366). Training settings from the notebook: lr 1e-3, weight decay 0.01, batch 16; 500 epochs.

### ResNet-18 CRNN (Chhi Hangcheav)

![ResNet-18 CRNN architecture](docs/architectures/resnet_crnn.png)

ImageNet ResNet-18 (stem + layer1-3, grayscale first layer, stride (2,1) in layer2/3) → 2-layer BiLSTM (128) → CTC,
3.6M parameters with the member's 168-class vocabulary (4.0M with ours). **Reconstructed from the method section of the member's README**: the branch
`feature/khmer-ocr-resnet18-ctc` contains only an older script without the ResNet code, so check `models/resnet_crnn.py`
against the member's real code. Input 64x1464 (T = 366). Training settings from the README: head lr 2e-3, backbone
lr 5e-4 (`model.backbone_lr`), batch 16. Our run was stopped at epoch 100 on a schedule sized for 500, so it should be
re-run with `train.epochs: 100` and `train.restart_epochs: 97`. On the 217 gold test lines it scores 15.64% CER (graphemes);
the member's own model reports 15.68% (code points, 60 epochs), consistent with a faithful rebuild.

**Note for all ported models:** the architectures are the members' own; data, label unit (graphemes instead of code
points), preprocessing, augmentation and the learning-rate schedule now come from the shared pipeline, so numbers
differ from the members' original runs.

## Full OCR pipeline (detection + recognition): parked, not in the current scope

Detection (DBNet++) is a separate module (`detection/`); recognition experiments never touch it.
Pipeline glue lives in `pipeline/`.

Detection data: `data_det/*.jsonl`, one document per line:
`{"image": "imgs/a.jpg", "polygons": [[[x,y],...], ...], "texts": ["...", ...], "ignore": [false, ...]}`
(text `"###"` = ignore region).

    python tests/test_detection.py
    python detection/train_det.py --config configs/detection/dbnetpp.yaml
    python scripts/ocr/evaluate_detection.py --ckpt experiments/DBNetPP_r18/best.pt --save-det-cache det_cache.json
    # end-to-end, fixed detector: every recognizer reads identical boxes from the cache
    python scripts/ocr/evaluate_pipeline.py --ann data_det/test.jsonl --root data_det/ \
        --det-cache det_cache.json --rec-exp experiments/A1/svtr_tiny_aug_s42 --out e2e_A1.json
    python scripts/ocr/run_ocr.py --image page.jpg --det-ckpt experiments/DBNetPP_r18/best.pt \
        --rec-exp experiments/A1/svtr_tiny_aug_s42 --out out/page

Limitations: no deformable conv in the backbone (the paper uses DCN in ResNet-50); quad output only;
reading order is single-column (lines grouped by vertical overlap); text lines longer than T characters are squeezed
to the recognizer width (split long lines if needed); cv2 can't draw Khmer text, so visualized boxes are numbered.

### Legacy: TSV + image files

`scripts/legacy/train_tsv.py` / `evaluate_tsv.py` with `configs/legacy/baseline_svtr.yaml` read `data/{train,val,test}.tsv`
(one line per sample: `relative_image_path<TAB>text`, paths relative to `data.root`).

    python scripts/legacy/train_tsv.py --config configs/legacy/baseline_svtr.yaml
    python scripts/legacy/evaluate_tsv.py --config configs/legacy/baseline_svtr.yaml

## Project layout

Run every command from the repo root.

    models/               one file per model + factory.py (builds a model from config: model.arch)
                          svtr.py (SVTR-T) · wavenet_svtr.py + convolution_blocks.py (WaveNet-SVTR) ·
                          contrastive_encoder.py (pretraining) · trocr.py (TrOCR) · crnn.py (CRNN) ·
                          cnn_bilstm.py (CNN-BiLSTM) · resnet_crnn.py (ResNet-18 CRNN)
    configs/              one folder per model / experiment + shared configs
      A1/ A2/             SVTR-T, WaveNet-SVTR from scratch (train.yaml)
      B1/ B2/ C1/ C2/     next steps: contrastive pretraining (pretrain.yaml) + CTC fine-tuning (finetune.yaml)
      ablations/          next steps: SVTR ablations (run by run_experiments.py); optional/ = the rest
      trocr/ crnn/ cnn_bilstm/ resnet_crnn/   the other members' models (train.yaml each)
      data/               data recipes: lines_v2.yaml (recognition data), data_v1.yaml (HF build), synth_v1.yaml
      detection/ legacy/  parked DBNet++ config, old TSV config
    scripts/              entry points
      train.py            train / fine-tune any recognizer
      evaluate.py         evaluation (overall + per source)
      run_experiments.py  SVTR matrix: pretrain -> fine-tune -> evaluate -> benchmark -> results table
      data/               build_dataset.py · generate_synthetic.py · eda.py
      ocr/  legacy/       parked full-page OCR tools, old TSV scripts
    khmer_data/           preprocessing, datasets, augmentation, line_sources (combines data sources at load time)
    losses/               contrastive_loss.py (NT-Xent, same-id masking, SupCon)
    training/             trainer.py (CTC; seq2seq models such as TrOCR use their own loss) · pretrain.py ·
                          pretrain_character.py · pretrain_textline.py (python -m training.…)
    evaluation/           metrics · benchmark · aggregate_results · visualization (python -m evaluation.…)
    detection/ pipeline/  parked (full-page OCR)
    demo/                 local test page: app.py (FastAPI server) · index.html · instruction.md (run with the HF models)
    notebooks/            test_samples.ipynb (predictions on dataset images) · eda.ipynb · test_data.ipynb ·
                          kaggle_train.ipynb + kaggle_training_instructions.pdf (training on Kaggle)
    tests/                python tests/<file>.py
    docs/                 project proposal · paper/ (khmer_ocr_paper.pdf, slides PDF) ·
                          architectures/ (diagrams + draw_architectures.py, draw_demo.py, draw_logo.py, draw_social.py) ·
                          logo.png/.txt · social_preview.png
    data/                 raw/ (downloaded datasets) · built/ (generated)      — not in Git
    experiments/          experiments/<model>/<run>[_s<seed>]/                — not in Git
    reports/              results tables, plots, error reports                — not in Git

## Implementation: next steps

Code for the following SVTR experiments is written (unit tests pass) but not yet trained. They build on A1 and A2
above and are not part of the current results.

| Item | Files | Status |
| --- | --- | --- |
| Architecture ablations: 4 shortlisted (which mixer matters, dilation, gating) + 6 optional | `configs/ablations/arch_*.yaml`, `configs/ablations/optional/` | Written |
| Synthetic grapheme crops + synthetic lines (font rendering, completeness check) | `scripts/data/generate_synthetic.py`, `configs/data/synth_v1.yaml` | Written |
| Contrastive datasets + view augmentation | `khmer_data/character_dataset.py`, `khmer_data/textline_contrastive_dataset.py`, `ContrastiveAugment` | Written |
| NT-Xent (same-id masking / SupCon), projection head, pretraining loop | `losses/`, `models/contrastive_encoder.py`, `training/pretrain*.py` | Written |
| **B1/B2** (character-level), **C1/C2** (line-level) pretraining + CTC fine-tuning | `configs/{B,C}{1,2}/` | Written |
| Pretraining ablations: 1 shortlisted (SupCon) + 12 optional | `configs/ablations/pretrain_*.yaml`, `configs/ablations/optional/` | Written |
| Results table (2x3 grid, RQ1-RQ4, ablations), plots, HTML error report | `evaluation/aggregate_results.py`, `evaluation/visualization.py` | Written |
| Multi-seed orchestrator | `scripts/run_experiments.py` | Written (dry run checked) |

**Planned experiments**

| ID | Architecture | Strategy | Configs |
| --- | --- | --- | --- |
| B1 / B2 | SVTR-T / WaveNet-SVTR | character-level contrastive pretraining, then CTC fine-tune | `configs/B*/pretrain.yaml`, `finetune.yaml` |
| C1 / C2 | SVTR-T / WaveNet-SVTR | line-level contrastive pretraining, then CTC fine-tune | `configs/C*/pretrain.yaml`, `finetune.yaml` |

Fine-tune configs are exact copies of the from-scratch counterpart (A1 / A2) plus `model.init_from`, so only the
initialisation differs. Line pretraining (C) uses the TRAIN split (+ synthetic lines) only; the textline CLI refuses
val/test splits. Synthetic data for B and C needs Pillow with raqm for correct Khmer shaping (check
`python -c "from PIL import features; print(features.check('raqm'))"`):

    python scripts/data/generate_synthetic.py --mode graphemes   # -> data/built/synth_graphemes_v1 (B pretraining)
    python scripts/data/generate_synthetic.py --mode lines       # -> data/built/synth_lines_v1 (optional, C pretraining)

Fonts come from `configs/data/synth_v1.yaml` (Windows Khmer fonts + an optional `fonts/` folder). Expect ~150-250 MB
for graphemes. Everything (pretrain, fine-tune with the same seed's encoder, test eval, benchmark, results table):

    python scripts/run_experiments.py --exp A1 A2 B1 B2 C1 C2 --seeds 42 43 44 --skip-done --dry-run   # print the plan
    python scripts/run_experiments.py --exp A1 A2 B1 B2 C1 C2 --seeds 42 43 44 --skip-done
    python scripts/run_experiments.py --ablations arch pretrain --skip-done   # shortlist only; optional/ is skipped

Single steps:

    python -m training.pretrain_character --config configs/B1/pretrain.yaml --seed 42
    python scripts/train.py --config configs/B1/finetune.yaml --seed 42 --init-from experiments/B1/pretrain_char_s42/encoder.pt
    python scripts/evaluate.py --exp experiments/B1/finetune_s42
    python -m evaluation.aggregate_results            # -> reports/results.md, reports/results.json

**Order**

1. Freeze A1 and A2 (`configs/A1/train.yaml`, `configs/A2/train.yaml`, `models/svtr.py`, `models/wavenet_svtr.py`;
   commit + tag) before any comparative experiment; re-run their test evaluation once at epoch 500.
2. Generate synthetic data, then look at `data/built/synth_graphemes_v1/samples/*.png`.
3. Smoke-test each new pipeline with `data.limit: 200`, then run the matrix with `scripts/run_experiments.py`.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, the data and experiment rules, and the pull-request workflow.
Everyone taking part follows the [Code of Conduct](CODE_OF_CONDUCT.md).

## License

The code is released under the [MIT License](LICENSE). The license covers the code only, not the data:

- the public datasets keep their own licenses: SoyVitou and Thareah MIT, LaySopanha CC BY 4.0 (attribution required, see [26]);
- the **CADT gold set is course-only**: it is not included in this repository and must not be redistributed;
- the pretrained TrOCR checkpoint [16] and ImageNet weights [8] are under their own terms.

## References

Numbering runs across the three lists. Paper entries use the same wording as the paper
(`docs/paper/khmer_ocr_paper.pdf`).

### Methods

1. A. Graves, S. Fernández, F. Gomez, and J. Schmidhuber, "Connectionist temporal classification: Labelling unsegmented sequence data with recurrent neural networks," in *Proc. Int. Conf. Mach. Learn. (ICML)*, 2006, pp. 369–376. doi: [10.1145/1143844.1143891](https://doi.org/10.1145/1143844.1143891)
2. B. Shi, X. Bai, and C. Yao, "An end-to-end trainable neural network for image-based sequence recognition and its application to scene text recognition," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 39, no. 11, pp. 2298–2304, 2017. doi: [10.1109/TPAMI.2016.2646371](https://doi.org/10.1109/TPAMI.2016.2646371)
3. S. Hochreiter and J. Schmidhuber, "Long short-term memory," *Neural Computation*, vol. 9, no. 8, pp. 1735–1780, 1997. doi: [10.1162/neco.1997.9.8.1735](https://doi.org/10.1162/neco.1997.9.8.1735)
4. M. Schuster and K. K. Paliwal, "Bidirectional recurrent neural networks," *IEEE Trans. Signal Process.*, vol. 45, no. 11, pp. 2673–2681, 1997. doi: [10.1109/78.650093](https://doi.org/10.1109/78.650093)
5. J. Puigcerver, "Are multidimensional recurrent layers really necessary for handwritten text recognition?" in *Proc. IAPR Int. Conf. Document Anal. Recognit. (ICDAR)*, 2017, pp. 67–72. doi: [10.1109/ICDAR.2017.20](https://doi.org/10.1109/ICDAR.2017.20)
6. K. Simonyan and A. Zisserman, "Very deep convolutional networks for large-scale image recognition," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2015. [arXiv:1409.1556](https://arxiv.org/abs/1409.1556)
7. K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016, pp. 770–778. doi: [10.1109/CVPR.2016.90](https://doi.org/10.1109/CVPR.2016.90)
8. J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, and L. Fei-Fei, "ImageNet: A large-scale hierarchical image database," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2009, pp. 248–255. doi: [10.1109/CVPR.2009.5206848](https://doi.org/10.1109/CVPR.2009.5206848)
9. Y. Du et al., "SVTR: Scene text recognition with a single visual model," in *Proc. Int. Joint Conf. Artif. Intell. (IJCAI)*, 2022, pp. 884–890. doi: [10.24963/ijcai.2022/124](https://doi.org/10.24963/ijcai.2022/124), [arXiv:2205.00159](https://arxiv.org/abs/2205.00159)
10. A. van den Oord et al., "WaveNet: A generative model for raw audio," arXiv:1609.03499, 2016. [arXiv:1609.03499](https://arxiv.org/abs/1609.03499)
11. A. Vaswani et al., "Attention is all you need," in *Proc. Adv. Neural Inf. Process. Syst. (NIPS)*, 2017, pp. 5998–6008. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
12. A. Dosovitskiy et al., "An image is worth 16x16 words: Transformers for image recognition at scale," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2021. [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)
13. H. Bao, L. Dong, S. Piao, and F. Wei, "BEiT: BERT pre-training of image transformers," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2022. [arXiv:2106.08254](https://arxiv.org/abs/2106.08254)
14. R. Sennrich, B. Haddow, and A. Birch, "Neural machine translation of rare words with subword units," in *Proc. Annu. Meeting Assoc. Comput. Linguistics (ACL)*, 2016, pp. 1715–1725. doi: [10.18653/v1/P16-1162](https://doi.org/10.18653/v1/P16-1162)
15. M. Li et al., "TrOCR: Transformer-based optical character recognition with pre-trained models," in *Proc. AAAI Conf. Artif. Intell.*, vol. 37, no. 11, 2023, pp. 13094–13102. doi: [10.1609/aaai.v37i11.26538](https://doi.org/10.1609/aaai.v37i11.26538), [arXiv:2109.10282](https://arxiv.org/abs/2109.10282)
16. Microsoft, "microsoft/trocr-base-handwritten" (pretrained TrOCR checkpoint, fine-tuned on IAM [23]), Hugging Face, MIT license. [Online]. Available: https://huggingface.co/microsoft/trocr-base-handwritten
17. T. Chen, S. Kornblith, M. Norouzi, and G. Hinton, "A simple framework for contrastive learning of visual representations," in *Proc. Int. Conf. Mach. Learn. (ICML)*, 2020, pp. 1597–1607. [arXiv:2002.05709](https://arxiv.org/abs/2002.05709)
18. P. Khosla et al., "Supervised contrastive learning," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2020, pp. 18661–18673. [arXiv:2004.11362](https://arxiv.org/abs/2004.11362)
19. I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2019. [arXiv:1711.05101](https://arxiv.org/abs/1711.05101)
20. I. Loshchilov and F. Hutter, "SGDR: Stochastic gradient descent with warm restarts," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2017. [arXiv:1608.03983](https://arxiv.org/abs/1608.03983)
21. M. Liao, Z. Wan, C. Yao, K. Chen, and X. Bai, "Real-time scene text detection with differentiable binarization," in *Proc. AAAI Conf. Artif. Intell.*, vol. 34, no. 07, 2020, pp. 11474–11481. doi: [10.1609/aaai.v34i07.6812](https://doi.org/10.1609/aaai.v34i07.6812), [arXiv:1911.08947](https://arxiv.org/abs/1911.08947)
22. M. Liao, Z. Zou, Z. Wan, C. Yao, and X. Bai, "Real-time scene text detection with differentiable binarization and adaptive scale fusion," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 45, no. 1, pp. 919–931, 2023. doi: [10.1109/TPAMI.2022.3155612](https://doi.org/10.1109/TPAMI.2022.3155612), [arXiv:2202.10304](https://arxiv.org/abs/2202.10304)

### Datasets and script background

23. U.-V. Marti and H. Bunke, "The IAM-database: An English sentence database for offline handwriting recognition," *Int. J. Document Anal. Recognit.*, vol. 5, no. 1, pp. 39–46, 2002. doi: [10.1007/s100320200071](https://doi.org/10.1007/s100320200071)
24. SoyVitou, "khmer handwritten dataset 4.2k images," Hugging Face, 2025. MIT license (Hugging Face tag). [Online]. Available: https://huggingface.co/datasets/SoyVitou/khmer-handwritten-dataset-4.2k (accessed Dec. 23, 2026).
25. Thareah, "Khmer Handwriting Lines," Hugging Face, 2026. MIT license. [Online]. Available: https://huggingface.co/datasets/Thareah/khmer-handwriting (accessed Dec. 23, 2026).
26. L. Ly, S. Lay, S. Narith, S. Hinge, and S. Sok, "Khmer Handwritten OCR Dataset (CADT Capstone)," GitHub, 2025. CC BY 4.0. [Online]. Available: https://github.com/LaySopanha/Khmer-Handwritten-Dataset (accessed Dec. 23, 2026).
27. Cambodia Academy of Digital Technology (CADT), Computer Vision course, "khmer_hw_ocr_v1.0_gold" (double-annotated handwritten Khmer text lines), course release. Not public: course use only, never redistributed.
28. D. Valy, M. Verleysen, S. Chhun, and J.-C. Burie, "A new Khmer palm leaf manuscript dataset for document analysis and recognition: SleukRith set," in *Proc. Int. Workshop Historical Document Imaging and Processing (HIP)*, 2017, pp. 1–6. doi: [10.1145/3151509.3151510](https://doi.org/10.1145/3151509.3151510)
29. R. Buoy, M. Iwamura, S. Srun, and K. Kise, "Toward a low-resource non-Latin-complete baseline: An exploration of Khmer optical character recognition," *IEEE Access*, vol. 11, pp. 128044–128060, 2023. doi: [10.1109/ACCESS.2023.3332361](https://doi.org/10.1109/ACCESS.2023.3332361)
30. The Unicode Consortium, *The Unicode Standard, Version 16.0.0*. South San Francisco, CA, USA: The Unicode Consortium, 2024, ch. 16, "Southeast Asia-I." ISBN 978-1-936213-34-4. [Online]. Available: https://www.unicode.org/versions/Unicode16.0.0/
31. The Unicode Consortium, "Unicode Standard Annex #29: Unicode text segmentation," Revision 45 (Unicode 16.0.0), 2024. [Online]. Available: https://www.unicode.org/reports/tr29/tr29-45.html (accessed Dec. 23, 2026).

### Software

32. A. Paszke et al., "PyTorch: An imperative style, high-performance deep learning library," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2019, pp. 8024–8035. [arXiv:1912.01703](https://arxiv.org/abs/1912.01703) (with torchvision, https://github.com/pytorch/vision)
33. T. Wolf et al., "Transformers: State-of-the-art natural language processing," in *Proc. Conf. Empirical Methods Natural Lang. Process.: System Demonstrations (EMNLP)*, 2020, pp. 38–45. doi: [10.18653/v1/2020.emnlp-demos.6](https://doi.org/10.18653/v1/2020.emnlp-demos.6)
34. Q. Lhoest et al., "Datasets: A community library for natural language processing," in *Proc. Conf. Empirical Methods Natural Lang. Process.: System Demonstrations (EMNLP)*, 2021, pp. 175–184. doi: [10.18653/v1/2021.emnlp-demo.21](https://doi.org/10.18653/v1/2021.emnlp-demo.21)
35. PaddlePaddle Authors, "PaddleOCR," GitHub. SVTR reference implementation: `ppocr/modeling/backbones/rec_svtr.py`. [Online]. Available: https://github.com/PaddlePaddle/PaddleOCR
36. G. Bradski, "The OpenCV library," *Dr. Dobb's Journal of Software Tools*, 2000. [Online]. Available: https://opencv.org
