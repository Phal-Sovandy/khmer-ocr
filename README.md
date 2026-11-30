# Khmer OCR: SVTR-T baseline (Phase 1)

Implemented: dataset/preprocessing, Khmer vocab + CTC, SVTR-T baseline, CTC training/eval (experiment A1).
Not yet: WaveNet-SVTR (A2), contrastive pretraining (B/C), benchmark.py, synthetic data generator.

## Data format
`data/train.tsv`, `data/val.tsv`, `data/test.tsv`: one line per sample, `relative_image_path<TAB>text`.
Images live under `data/` (paths are relative to `data.root`).

## Run
    pip install -r requirements.txt
    python tests/test_svtr_shapes.py
    python train.py --config configs/baseline_svtr.yaml
    python train.py --config configs/baseline_svtr.yaml --resume experiments/A1_svtr_tiny_scratch/last.pt
    python evaluate.py --config configs/baseline_svtr.yaml

## Deviations from original SVTR-T
- D1: input width configurable (default 400 -> T=100) instead of 100.
- D2: Khmer vocabulary; blank = index 0.
- D3: pure linear CTC head, no auxiliary heads.
- D4: final 1x1 conv implemented as equivalent nn.Linear.
- D5: learned positional embedding tied to img_size (fixed width per run).

## Verify against PaddleOCR `ppocr/modeling/backbones/rec_svtr.py`
Post-norm block order, LayerNorm eps, final LayerNorm after stage 3, drop-path 0.1, last_drop 0.1,
local window [7,11], merging conv, param count (~4.1M in paper), svtr_small values (placeholders).

## Freeze rule
Freeze configs/baseline_svtr.yaml (commit + tag) before any comparative experiment.
Label unit (`grapheme` vs `codepoint`) must stay identical across ALL experiments.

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

Deviations/limitations: no deformable conv in the backbone (paper uses DCN in ResNet-50);
quad output only; reading order is single-column (line grouping by vertical overlap);
text lines longer than T characters are squeezed to the recognizer width (split long lines if needed);
non-ASCII text cannot be drawn by cv2 in the visualization, so boxes are numbered.
