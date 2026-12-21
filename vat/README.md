# vat: TrOCR fine-tuning (sub-project R1)

Fine-tunes `microsoft/trocr-base-handwritten` on the project's `khmer_lines_v1` splits.
It is a reference model, separate from experiments A/B/C.

**Rule:** don't change existing files outside `vat/`. Import from them. New code goes in `vat/` where possible.

## Run (from the project root)

    # setup, once
    conda create -n khmer-ocr python=3.11 && conda activate khmer-ocr
    pip install -r requirements.txt
    pip install transformers datasets accelerate regex

    # build the dataset (skip if already built)
    python data_prep/build_dataset.py

    # smoke test: 200 lines, 1 epoch, separate output folder
    sed -e 's/^experiment: .*/experiment: R1_smoke/' -e 's/limit: null/limit: 200/' \
        -e 's/epochs: 20/epochs: 1/' configs/trocr_hf.yaml > vat/trocr_smoke.yaml
    python -m vat.train_trocr --config vat/trocr_smoke.yaml
    python -m vat.evaluate_trocr --config vat/trocr_smoke.yaml --split val

    # full training
    python -m vat.train_trocr --config configs/trocr_hf.yaml
    python -m vat.train_trocr --config configs/trocr_hf.yaml --resume   # only if it stopped partway

    # evaluate
    python -m vat.evaluate_trocr --config configs/trocr_hf.yaml --split val
    python -m vat.evaluate_trocr --config configs/trocr_hf.yaml --split test   # once, at the end

Outputs are in `experiments/R1_trocr_base_ft/`: `best/` (model), `eval_val.json`, `eval_test.json`.
Use a GPU for full training. If it runs out of memory, set `gradient_checkpointing: true` or lower `batch_size`.

## Fix before full training

In `vat/trocr_common.py`, replace everything from the `# --- metrics` line to the end with:

    # --- metrics ---
    from evaluation.metrics import compute_metrics

    def score(preds, refs):
        return compute_metrics(preds, refs, "grapheme")

This measures CER the same way as A1.

## Compared with the whole project (reviewed 21 December 2026, by reading the code)

| Part | Main project | vat |
| --- | --- | --- |
| Dataset | built by `data_prep/` | reuses it |
| Config | `configs/` | `configs/trocr_hf.yaml` exists |
| Training | A1 trainer | written |
| Val / test evaluation | A1 test script still planned | written |
| Metrics | `evaluation/metrics.py` | own copy, groups characters differently |
| Read one image | `pipeline/recognizer.py` (SVTR only) | missing |
| Full-page OCR | `run_ocr.py`, `evaluate_pipeline.py` | missing |
| Tests | `tests/` | missing |

## To do, in order

- [ ] Metrics: apply the fix above (the exact-match score is then named `exact_acc`).
- [ ] Smoke test: run the commands above. Delete `experiments/R1_smoke` afterwards.
- [ ] Full training. Record best val CER below.
- [ ] Test-split evaluation, once. Record CER and exact accuracy below.
- [ ] `vat/recognizer.py`: class `TrOCRRecognizer` with `recognize(crops)` returning `[(text, confidence)]`, and `vocab.unit = "grapheme"`. Same white-background handling as training.
- [ ] `vat/run_ocr_trocr.py`: pass `TrOCRRecognizer` to `OCRPipeline` for full pages.
- [ ] `vat/evaluate_pipeline_trocr.py`: reuse `evaluate_pipeline.py`, swapping in `TrOCRRecognizer`, with the same detection cache as the other models.
- [ ] `vat/test_trocr.py`: check the metrics, the collate padding and the recognizer output shape.

The last full-page steps need a trained DBNet++ detector and `data_det/` annotations (project Phase 5).
Recognition on line images can be finished without them.

## Results

| Split | CER | Exact accuracy | Date |
| --- | --- | --- | --- |
| val | | | |
| test | | | |