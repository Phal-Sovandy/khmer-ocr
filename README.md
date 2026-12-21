# Khmer OCR

Khmer handwritten text-line recognition (SVTR-T + CTC), plus an optional DBNet++ detector for full-page OCR.

## Project status (as of 21 December 2026)

Status key: **Done** = verified by running it. **Written** = code exists, not yet run. Detection / full-page OCR
(`detection/`, `pipeline/`) is parked: the current goal is the recognizer only.

| Phase | Item | Files | Status |
| --- | --- | --- | --- |
| 1 | Preprocessing, vocab, SVTR-T, CTC trainer, metrics, HF data build | `khmer_data/`, `models/svtr.py`, `training/trainer.py` | Done |
| 1 | **A1** SVTR-T from scratch, 200 epochs (best val CER 29.5%) | `configs/A1/train.yaml` | Done (test eval pending) |
| 1 | Test-set evaluation | `scripts/evaluate.py` | Written |
| 2 | **A2** WaveNet-SVTR: gated local conv, non-causal dilated global conv | `models/convolution_blocks.py`, `models/wavenet_svtr.py`, `configs/A2/` | Written |
| 2 | Architecture ablations: 4 shortlisted (which mixer matters, dilation, gating) + 6 optional | `configs/ablations/arch_*.yaml`, `configs/ablations/optional/` | Written |
| 3 | Synthetic grapheme crops + synthetic lines (font rendering, completeness check) | `scripts/data/generate_synthetic.py`, `configs/data/synth_v1.yaml` | Written |
| 3 | Contrastive datasets + view augmentation | `khmer_data/character_dataset.py`, `khmer_data/textline_contrastive_dataset.py`, `ContrastiveAugment` | Written |
| 3 | NT-Xent (same-id masking / SupCon), projection head, pretraining loop | `losses/`, `models/contrastive_encoder.py`, `training/pretrain*.py` | Written |
| 3 | **B1/B2** (char), **C1/C2** (line) | `configs/{B,C}{1,2}/` | Written |
| 3 | Pretraining ablations: 1 shortlisted (SupCon) + 12 optional | `configs/ablations/pretrain_*.yaml`, `configs/ablations/optional/` | Written |
| 4 | Efficiency benchmark (params, FLOPs, latency, memory, size) | `evaluation/benchmark.py` | Written |
| 4 | Results table (2x3 grid, RQ1-RQ4, ablations), plots, HTML error report | `evaluation/aggregate_results.py`, `evaluation/visualization.py` | Written |
| 4 | Multi-seed orchestrator | `scripts/run_experiments.py` | Written (dry run checked) |
| ref | **TrOCR** reference: pretrained `microsoft/trocr-base-handwritten` fine-tuned on the same data, same trainer/evaluation | `models/trocr.py`, `configs/trocr/train.yaml` | Written |

Tests for everything written: `tests/test_wavenet_shapes.py`, `tests/test_contrastive.py`,
`tests/test_contrastive_data.py`, `tests/test_evaluation.py` (none run yet with torch).

### Next steps

1. Run all tests on the training machine (`python tests/<file>.py` for each).
2. Evaluate A1 on test: `python scripts/evaluate.py --exp experiments/A1/svtr_tiny_aug_s42`, then freeze A1 (commit + tag).
3. Generate synthetic data (needs Pillow with raqm for correct Khmer shaping; check
   `python -c "from PIL import features; print(features.check('raqm'))"`), then look at `samples/*.png`.
4. Smoke-test each new pipeline with `data.limit: 200`, then run the matrix with `scripts/run_experiments.py`.

### Known limitations and open decisions

- WER is not meaningful for Khmer until a word-segmentation convention is chosen
- Label unit is grapheme for every experiment
- Line pretraining (C) uses the TRAIN split (+ synthetic lines) only; the textline CLI refuses val/test splits
- The cosine-restart schedule (14, 28, 56, 112) is cut at epoch 200, inside the 4th cycle; kept as is for every
  experiment, since A1 is frozen with it

## Setup

    conda create -n khmer-ocr python=3.11 && conda activate khmer-ocr
    pip install -r requirements.txt

Device is picked automatically: CUDA, then Apple GPU (MPS), then CPU. Mixed precision (`train.amp`, bf16, CTC loss in float32) is only used on CUDA.
Input is 48x1100 for every line experiment (T = 275 CTC steps): about 99% of lines fit without squashing.

## 1. Build the dataset

Sources are listed in `configs/data/data_v1.yaml` (currently `SoyVitou/khmer-handwritten-dataset-4.2k` and `Thareah/khmer-handwriting`).

    python scripts/data/build_dataset.py

This downloads every source, keeps `image` + `text`, normalizes labels (NFC, zero-width characters removed, whitespace collapsed),
drops empty labels and labels longer than `max_graphemes` (100 = CTC time steps), removes duplicate images,
and splits **by a hash of the text**, so the same sentence never appears in two splits.

Output (not in Git):

    data/built/khmer_lines_v1/
    ├── all/          # every cleaned row
    ├── splits/       # DatasetDict: train / val / test  ← used for training
    └── report.json   # row counts, drops, per-source counts, split hashes

Current build (v1): 7,093 rows → train 6,371 / val 364 / test 358; 1,430 distinct graphemes in train.

To add a dataset, add an entry under `sources:` and rebuild. Pin `revision:` to a commit hash once the data is final.

### Data v2: several sources combined at load time

Experiment configs don't point at one folder; they point at a recipe, `data.lines: configs/data/lines_v2.yaml`,
and `khmer_data/line_sources.py` combines the sources every time data is loaded (nothing merged on disk):

| Source | Where | Split |
| --- | --- | --- |
| `hf_v1` (SoyVitou 4.2k + Thareah) | `data/built/khmer_lines_v1/splits` (step above) | kept (text-hash split) |
| `cadt_gold` (CADT course gold set) | `data/raw/khmer_hw_ocr_v1.0_gold/` | kept (writer-disjoint); **course-only, never commit/upload** |
| `laysopanha` (CC BY 4.0) | `git clone https://github.com/LaySopanha/Khmer-Handwritten-Dataset data/raw/Khmer-Handwritten-Dataset` + `git lfs pull` | by page, 80/10/10 |

Labels are normalized, lines longer than `img_w // 4` graphemes are dropped, and any val/test text found in
train (from any source) is removed from train. `scripts/evaluate.py` reports CER for every source separately
(e.g. the gold test set alone). Each run saves `data_report.json` (counts, drops, split fingerprints), so you
can check two runs saw the same data. To add a dataset, add an entry to the recipe; do that before the
comparative experiments, never between them.

    python tests/test_line_sources.py
    python scripts/data/eda.py --config configs/A1/train.yaml     # stats of the combined data

## 2. Train the recognizer (A1)

    python scripts/train.py --config configs/A1/train.yaml [--seed 42]
    python scripts/train.py --config configs/A1/train.yaml --seed 42 --resume experiments/A1/svtr_tiny_aug_s42/last.pt

Each run writes to `experiments/<ID>/<name>[_s<seed>]/`: `config.yaml`, `vocab.json`, `best.pt` (lowest val CER), `last.pt`, `log.jsonl`.

Notes:

- **Smoke test:** set `data.limit: 200` to train on the first 200 rows of each split. Delete the experiment folder
  afterwards. `vocab.json` is reused if it exists, so a vocab built from 200 rows would be carried into the real run.
- The vocab is built from **train labels only**. Unknown graphemes in val/test count as errors.
- CER sits at 1.0 for the first epochs while the model predicts only blanks. That is normal for CTC.

## 3. Synthetic data (needed for B and C)

    python scripts/data/generate_synthetic.py --mode graphemes   # -> data/built/synth_graphemes_v1 (B pretraining)
    python scripts/data/generate_synthetic.py --mode lines       # -> data/built/synth_lines_v1 (optional, C pretraining)

Fonts come from `configs/data/synth_v1.yaml` (Windows Khmer fonts + an optional `fonts/` folder). Expect ~150-250 MB for graphemes.

## 4. All experiments

| ID | Architecture | Strategy | Configs |
| --- | --- | --- | --- |
| A1 | SVTR-T | from scratch | `configs/A1/train.yaml` |
| A2 | WaveNet-SVTR | from scratch | `configs/A2/train.yaml` |
| B1 / B2 | SVTR-T / WaveNet-SVTR | char-level contrastive, then CTC fine-tune | `configs/B*/pretrain.yaml`, `finetune.yaml` |
| C1 / C2 | SVTR-T / WaveNet-SVTR | line-level contrastive, then CTC fine-tune | `configs/C*/pretrain.yaml`, `finetune.yaml` |

Fine-tune configs are exact copies of the from-scratch counterpart plus `model.init_from`, so only the
initialisation differs. Everything (pretrain, fine-tune with the same seed's encoder, test eval, benchmark, results table):

    python scripts/run_experiments.py --exp A1 A2 B1 B2 C1 C2 --seeds 42 43 44 --dry-run   # print the plan
    python scripts/run_experiments.py --exp A1 A2 B1 B2 C1 C2 --seeds 42 43 44 --skip-done
    python scripts/run_experiments.py --ablations arch pretrain --skip-done   # shortlist only; optional/ is skipped

Single steps:

    python -m training.pretrain_character --config configs/B1/pretrain.yaml --seed 42
    python scripts/train.py --config configs/B1/finetune.yaml --seed 42 --init-from experiments/B1/pretrain_char_s42/encoder.pt
    python scripts/evaluate.py --exp experiments/B1/finetune_s42
    python -m evaluation.benchmark --config configs/A1/train.yaml configs/A2/train.yaml --device cpu
    python -m evaluation.aggregate_results            # -> reports/results.md, reports/results.json
    python -m evaluation.visualization errors --exp experiments/A1/svtr_tiny_aug_s42 --n 30 --out reports/errors_A1.html

Quick look at predictions: `notebooks/test_samples.ipynb`.

### Legacy: TSV + image files

`scripts/legacy/train_tsv.py` / `evaluate_tsv.py` with `configs/legacy/baseline_svtr.yaml` read `data/{train,val,test}.tsv`
(one line per sample: `relative_image_path<TAB>text`, paths relative to `data.root`).

    python scripts/legacy/train_tsv.py --config configs/legacy/baseline_svtr.yaml
    python scripts/legacy/evaluate_tsv.py --config configs/legacy/baseline_svtr.yaml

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

- Freeze `configs/A1/train.yaml` and `models/svtr.py` (commit + tag) before any comparative experiment.
- Label unit (`grapheme` vs `codepoint`) and the data build (`khmer_lines_v1`) must stay identical across all experiments.
- Select checkpoints on val only; report test once per experiment.
- CER is over graphemes. WER splits on spaces, which Khmer mostly doesn't use, so treat it as indicative only.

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

## Project layout

Run every command from the repo root.

    configs/              one folder per experiment + shared configs
      A1/ A2/             from scratch (train.yaml)
      B1/ B2/ C1/ C2/     contrastive pretraining (pretrain.yaml) + CTC fine-tuning (finetune.yaml)
      ablations/          shortlisted ablations (run by run_experiments.py); optional/ = the rest
      trocr/              TrOCR reference model (train.yaml): python scripts/train.py --config configs/trocr/train.yaml
      data/               data recipes: lines_v2.yaml (recognition data), data_v1.yaml (HF build), synth_v1.yaml
      detection/ legacy/  parked DBNet++ config, old TSV config
    scripts/              entry points
      train.py            train / fine-tune a recognizer
      evaluate.py         test-set evaluation (overall + per source)
      run_experiments.py  whole matrix: pretrain -> fine-tune -> evaluate -> benchmark -> results table
      data/               build_dataset.py · generate_synthetic.py · eda.py
      ocr/  legacy/       parked full-page OCR tools, old TSV scripts
    khmer_data/           preprocessing, datasets, augmentation, line_sources (combines data sources at load time)
    models/               svtr.py (frozen A1) · wavenet_svtr.py · convolution_blocks.py · contrastive_encoder.py · factory.py
                          trocr.py (TrOCR reference: own tokenizer, loss and decoding instead of CTC; needs transformers)
    losses/               contrastive_loss.py (NT-Xent, same-id masking, SupCon)
    training/             trainer.py (CTC; seq2seq models such as TrOCR use their own loss) · pretrain.py · pretrain_character.py · pretrain_textline.py (python -m training.…)
    evaluation/           metrics · benchmark · aggregate_results · visualization (python -m evaluation.…)
    detection/ pipeline/  parked (full-page OCR)
    notebooks/            test_samples.ipynb (predictions on dataset images) · eda.ipynb
    tests/                python tests/<file>.py
    docs/                 project proposal
    data/                 raw/ (downloaded datasets) · built/ (generated)      — not in Git
    experiments/          experiments/<ID>/<run>_s<seed>/                    — not in Git
    reports/              results tables, plots, error reports                — not in Git


