# Current model: Course Gold CRNN

This is the model configured for the course gold dataset. It is separate from the
SVTR experiments.

## Architecture

- **Recognizer:** CNN + two-layer bidirectional LSTM + linear CTC classifier
- **Input:** RGB line images resized to 32 × 512
- **Sequence:** 128 time steps (input width divided by 4)
- **LSTM hidden size:** 256 per direction, with 0.1 dropout
- **Labels:** Khmer grapheme units; CTC blank is vocabulary index 0

The vocabulary is built from the training labels and saved with the experiment.

## Training configuration

Source of truth: [`configs/course_gold_crnn.yaml`](./configs/course_gold_crnn.yaml)

- 100 epochs, batch size 16
- AdamW, learning rate 0.0005, weight decay 0.0001
- 2 warmup epochs, then cosine annealing with warm restarts
- Gradient clipping at 5.0; seed 42
- Training uses the train split and selects the checkpoint using validation CER.
  The test split is reserved for final evaluation.

## Run

From the repository root, set `DATA_ROOT` to the course dataset folder containing
`train/metadata.csv`, `val/metadata.csv`, and `test/metadata.csv`:

```powershell
python train.py --config configs/course_gold_crnn.yaml --data-root "$DATA_ROOT"
python evaluate.py --config configs/course_gold_crnn.yaml --data-root "$DATA_ROOT"
```

Run only one training process at a time: runs using this configuration share the
same output directory.

## Outputs

The experiment directory is `experiments/course_gold_crnn/`. Training writes
`best.pt` (lowest validation CER), `last.pt`, `vocab.json`, `config.yaml`, and
`log.jsonl`. Evaluation writes `test_results.json` and `test_predictions.csv`.

The model definition is in [`models/crnn.py`](./models/crnn.py), and the
configuration is selected by [`models/factory.py`](./models/factory.py).
