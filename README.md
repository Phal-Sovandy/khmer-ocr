# Khmer OCR

Khmer handwritten text-line recognition (SVTR-T + CTC), plus an optional DBNet++ detector for full-page OCR.

## Project status (as of 3 December 2026)

Status key: **Done** = verified by running it. **Written** = code exists, not yet run end to end. **Planned** = not written.

### Phase 1: recognition foundation

| Item | Files | Status |
| --- | --- | --- |
| Khmer preprocessing: NFC normalization, zero-width removal, grapheme segmentation, vocab with CTC blank, encode/decode | `khmer_data/preprocessing.py` | Done |
| SVTR-T baseline, kept separate from the proposed model | `models/svtr.py`, `models/factory.py` | Done (shape test passes, 4.18M params) |
| CTC trainer: checkpointing, resume, cosine LR, val-based checkpoint selection, mixed precision (CUDA only) | `training/trainer.py` | Done |
| Device selection: CUDA, then Apple GPU (MPS), then CPU | `training/trainer.py` | Done |
| Metrics: CER, WER, exact accuracy | `evaluation/metrics.py` | Done |
| Training on Hugging Face data | `train_hf.py`, `configs/baseline_svtr_hf.yaml` | Done |
| Training / evaluation on TSV data | `train.py`, `evaluate.py` | Written |
| Test-set evaluation on Hugging Face data | `evaluate_hf.py` | **Planned** (needed for A1 test results) |

### Data pipeline

| Item | Files | Status |
| --- | --- | --- |
| Combine Hugging Face datasets, clean, deduplicate, split by text hash (no leakage), write a report | `data_prep/build_dataset.py`, `data_prep/data_v1.yaml` | Done |
| Dataset class for the saved splits | `HFRecognitionDataset` | Done |
| Build v1 | `data_built/khmer_lines_v1/` | Done: 7,093 rows → 6,371 train / 364 val / 358 test; 1,430 graphemes in train; 0 lines dropped for length |

### Full-document OCR (written ahead of schedule)

| Item | Files | Status |
| --- | --- | --- |
| DBNet++ detector: model, loss, label generation, training, post-processing, metrics | `detection/` | Written (unit tests pass) |
| Pipeline: ROI rectification, reading order, recognizer loader, end-to-end wiring | `pipeline/` | Written (unit tests pass) |
| Detection and full-pipeline evaluation, fixed-detector protocol via a detection cache | `evaluate_detection.py`, `evaluate_pipeline.py`, `run_ocr.py` | Written |

### Next steps (to get the A1 baseline)

- [x] Fill in `data_prep/data_v1.yaml` and build the combined dataset
- [x] Run the shape tests (`python tests/test_svtr_shapes.py`, `python tests/test_detection.py`)
- [x] Smoke test with `limit: 200`. This checks that the code runs end to end; it is too few steps for CER to fall below 1.0
- [ ] Verify the baseline against the PaddleOCR reference (block order, LayerNorm, local window, parameter count)
- [ ] Full A1 training (started; CER leaves 1.0 after the blank-only phase)
- [ ] Write `evaluate_hf.py`, then evaluate A1 on the test split
- [ ] Freeze `baseline_svtr_hf.yaml` (commit and tag) and fix the label unit for all experiments

### Later phases (planned)

**Phase 2: proposed architecture (A2)**
- `models/convolution_blocks.py`: gated depthwise local convolution and dilated global convolution (dilations [1,2,4,8], [1,2,3,5], [1,2,1,2])
- `models/wavenet_svtr.py` and `configs/wavenet_svtr.yaml`
- Validate tensor shapes and receptive fields, then train A2

**Phase 3: contrastive pretraining (B, C)**
- `khmer_data/augmentation.py`, `khmer_data/character_dataset.py`, `khmer_data/textline_contrastive_dataset.py`
- `losses/contrastive_loss.py` (InfoNCE / NT-Xent)
- `models/contrastive_encoder.py` (shared encoder plus projection head)
- `training/pretrain_character.py`, `training/pretrain_textline.py`
- Encoder weight transfer, then CTC fine-tuning
- `data_prep/generate_synthetic.py` (synthetic lines and grapheme crops)

**Phase 4: experiments**
- Six primary experiments: A1, A2, B1, B2, C1, C2, with several seeds each
- Architecture and pretraining ablations; optional sequential B → C pretraining
- `evaluation/benchmark.py` (parameters, FLOPs, latency, peak memory, checkpoint size) and `evaluation/visualization.py`
- Results table answering RQ1 to RQ4

**Phase 5: full OCR evaluation**
- Prepare detection annotations (`data_det/*.jsonl`)
- Train and evaluate DBNet++, then run end-to-end evaluation with the fixed detector

### Known limitations and open decisions

- WER is not meaningful for Khmer until a word-segmentation convention is chosen
- Label unit (grapheme vs code point) must be chosen once and kept for every experiment (currently grapheme)
- Reading order handles single-column layouts only
- DBNet++ has no deformable convolutions (ResNet-18 backbone by default)
- Lines longer than 100 graphemes (at width 400) are dropped; none were in v1, raise the width if that changes

## Setup

    conda create -n khmer-ocr python=3.11 && conda activate khmer-ocr
    pip install -r requirements.txt

Device is picked automatically: CUDA, then Apple GPU (MPS), then CPU. Mixed precision (`amp`) is only used on CUDA.

## 1. Build the dataset

Sources are listed in `data_prep/data_v1.yaml` (currently `SoyVitou/khmer-handwritten-dataset-4.2k` and `Thareah/khmer-handwriting`).

    python data_prep/build_dataset.py

This downloads every source, keeps `image` + `text`, normalizes labels (NFC, zero-width characters removed, whitespace collapsed),
drops empty labels and labels longer than `max_graphemes` (100 = CTC time steps), removes duplicate images,
and splits **by a hash of the text**, so the same sentence never appears in two splits.

Output (not in Git):

    data_built/khmer_lines_v1/
    ├── all/          # every cleaned row
    ├── splits/       # DatasetDict: train / val / test  ← used for training
    └── report.json   # row counts, drops, per-source counts, split hashes

Current build (v1): 7,093 rows → train 6,371 / val 364 / test 358; 1,430 distinct graphemes in train.

To add a dataset, add an entry under `sources:` and rebuild. Pin `revision:` to a commit hash once the data is final.

## 2. Train the recognizer (A1)

    python train_hf.py --config configs/baseline_svtr_hf.yaml
    python train_hf.py --config configs/baseline_svtr_hf.yaml --resume experiments/A1_svtr_tiny_scratch/last.pt

Each run writes to `experiments/<name>/`: `config.yaml`, `vocab.json`, `best.pt` (lowest val CER), `last.pt`, `log.jsonl`.

Notes:

- **Smoke test:** set `data.limit: 200` to train on the first 200 rows of each split. Delete the experiment folder
  afterwards. `vocab.json` is reused if it exists, so a vocab built from 200 rows would be carried into the real run.
- The vocab is built from **train labels only**. Unknown graphemes in val/test count as errors.
- CER sits at 1.0 for the first epochs while the model predicts only blanks. That is normal for CTC.

### Legacy: TSV + image files

`train.py` / `evaluate.py` with `configs/baseline_svtr.yaml` read `data/{train,val,test}.tsv`
(one line per sample: `relative_image_path<TAB>text`, paths relative to `data.root`).

    python train.py --config configs/baseline_svtr.yaml
    python evaluate.py --config configs/baseline_svtr.yaml

### Course gold dataset

The class dataset can be trained directly from its `metadata.csv` files; the images and labels stay in the local dataset folder and are not copied into this repository. From the repository root, run:

    python train.py --config configs/course_gold_crnn.yaml --data-root "C:\path\to\khmer_hw_ocr_v1.0_gold"

This starter uses a CNN + bidirectional LSTM with CTC, separate from the repository's SVTR experiments. The configured train and validation splits are used during training, and the checkpoint with the lowest validation CER is saved as `best.pt`. After choosing the model, evaluate the test split once:

    python evaluate.py --config configs/course_gold_crnn.yaml --data-root "C:\path\to\khmer_hw_ocr_v1.0_gold"

See [CURRENT_MODEL.md](CURRENT_MODEL.md) for the architecture, training settings, outputs, and commands for this model.

The class split is by writer, so repeated text labels across splits are allowed; image paths are still checked between train and validation. Training does not read the test manifest. Keep the provided test split out of training and model selection.

Final evaluation writes `test_results.json` (overall and per-script CER/WER) and `test_predictions.csv` (`line_id`, `predicted_text`) into the experiment folder.

## Model: SVTR-T deviations from the paper

- D1: input width configurable (default 400 → T = 100) instead of 100.
- D2: Khmer vocabulary; blank = index 0.
- D3: pure linear CTC head, no auxiliary heads.
- D4: final 1x1 conv implemented as an equivalent `nn.Linear`.
- D5: learned positional embedding tied to `img_size` (fixed width per run).

Still to verify against PaddleOCR `ppocr/modeling/backbones/rec_svtr.py`: post-norm block order, LayerNorm eps,
final LayerNorm after stage 3, drop-path 0.1, last_drop 0.1, local window [7, 11], merging conv,
param count (~4.1M in paper; ours 4.26M with the Khmer vocab), `svtr_small` values (placeholders).

## Experiment rules

- Freeze `configs/baseline_svtr_hf.yaml` and `models/svtr.py` (commit + tag) before any comparative experiment.
- Label unit (`grapheme` vs `codepoint`) and the data build (`khmer_lines_v1`) must stay identical across all experiments.
- Select checkpoints on val only; report test once per experiment.
- CER is over graphemes. WER splits on spaces, which Khmer mostly doesn't use, so treat it as indicative only.

## Full OCR pipeline (detection + recognition)

Detection (DBNet++) is a separate module (`detection/`); recognition experiments never touch it.
Pipeline glue lives in `pipeline/`.

Detection data: `data_det/*.jsonl`, one document per line:
`{"image": "imgs/a.jpg", "polygons": [[[x,y],...], ...], "texts": ["...", ...], "ignore": [false, ...]}`
(text `"###"` = ignore region).

    python tests/test_detection.py
    python detection/train_det.py --config configs/dbnetpp.yaml
    python evaluate_detection.py --ckpt experiments/DBNetPP_r18/best.pt --save-det-cache det_cache.json
    # end-to-end, fixed detector: every recognizer reads identical boxes from the cache
    python evaluate_pipeline.py --ann data_det/test.jsonl --root data_det/ \
        --det-cache det_cache.json --rec-exp experiments/A1_svtr_tiny_scratch --out e2e_A1.json
    python run_ocr.py --image page.jpg --det-ckpt experiments/DBNetPP_r18/best.pt \
        --rec-exp experiments/A1_svtr_tiny_scratch --out out/page

Limitations: no deformable conv in the backbone (the paper uses DCN in ResNet-50); quad output only;
reading order is single-column (lines grouped by vertical overlap); text lines longer than T characters are squeezed
to the recognizer width (split long lines if needed); cv2 can't draw Khmer text, so visualized boxes are numbered.

## Project layout

    configs/          baseline_svtr_hf.yaml (A1, HF data) · baseline_svtr.yaml (A1, TSV) · dbnetpp.yaml
    data_prep/        data_v1.yaml · build_dataset.py
    khmer_data/       preprocessing.py · recognition_dataset.py   (renamed from datasets/ to avoid shadowing HF `datasets`)
    models/           svtr.py (frozen baseline) · factory.py
    training/         trainer.py (CTC trainer, get_device, set_seed)
    evaluation/       metrics.py (CER, WER, exact accuracy)
    detection/        DBNet++: model, loss, dataset, postprocess, detector, metrics, train_det
    pipeline/         roi, reading_order, recognizer, ocr_pipeline
    tests/            test_svtr_shapes.py · test_detection.py
    train_hf.py       recognition training on the HF dataset
    train.py  evaluate.py  evaluate_detection.py  evaluate_pipeline.py  run_ocr.py

Generated, not in Git: `data_built/`, `experiments/`, `checkpoints/`, `logs/`.
