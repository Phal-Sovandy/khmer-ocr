# Khmer Handwritten Line OCR — CRNN + CTC with a pretrained ResNet-18

Line-level handwritten Khmer text recognition for the CADT Computer Vision course project.
A pretrained ResNet-18 encodes the line image, a BiLSTM models the sequence, and a
per-time-step classifier predicts one Unicode code point (or the CTC blank). CTC aligns the
predictions with the label, so no character boxes are needed.

> **Scope:** this repository contains one team member's model (CRNN-CTC). Comparison with the
> zero-shot baseline and with the other members' models is in the team report.

## Results

Character Error Rate (CER, lower is better) on the **validation** split, used to choose the model.
All runs: one seed, greedy CTC decoding, labels NFC-normalized.

| # | Model | Height | Augmentation | Extra data | Best val CER |
|---|---|---|---|---|---|
| 1 | Small CNN + BiLSTM, from scratch | 48 | strong | – | 0.3116 |
| 2 | Small CNN + BiLSTM, from scratch | 48 | none | – | 0.2911 |
| 3 | Small CNN + BiLSTM, from scratch | 48 | mild | – | 0.2064 |
| 4 | Small CNN + BiLSTM, from scratch | 64 | mild | – | 0.1701 |
| 5 | ResNet-18 (ImageNet) + BiLSTM | 64 | mild | – | 0.1530 |
| 6 | **ResNet-18 (ImageNet) + BiLSTM (final)** | 64 | mild | public train+val | **0.1374** |

Runs 1–2 trained for 40 epochs, the others for up to 60. The final model was selected at epoch 57
and training was stopped manually at epoch 58 of 60 (the learning rate had almost decayed to zero).
Differences smaller than about 0.01 should be treated as noise (single seed, 194 validation lines).

### Test set (reported once, final model only)

| Metric | Value |
|---|---|
| CER | TODO |
| WER (whitespace) | TODO |
| WER (khmernltk segmentation) | TODO |
| CER – khmer lines | TODO |
| CER – mixed lines (2 lines only) | TODO |
| CER – latin lines | n/a (0 test lines) |

### What helped and what did not
- **Augmentation strength matters.** No augmentation overfits (train loss 0.20, val stuck at 0.29);
  strong augmentation under-fits within the training budget; mild augmentation was best.
- **Resolution:** height 64 beat height 48 (0.1701 vs 0.2064), consistent with Khmer's small subscripts and vowel signs.
- **Pretrained backbone:** ImageNet ResNet-18 beat the small CNN (0.1530 vs 0.1701).
- **More writers:** adding the public Hugging Face dataset gave the largest remaining gain (0.1530 → 0.1374).
- **Per-character analysis** (`analyze.py`, validation, model 5): about 85% of consonants, 89% of dependent
  vowels, 93% of coeng and 87% of signs were recognized correctly, so marks were not worse than consonants.
  About half of all errors are consonant substitutions among *frequent* characters, which points to
  limited writer variety rather than rare characters. Spaces (10% deleted) and digits/punctuation (70% correct) were weakest.
- **Did not help:** adding further public handwriting datasets did not beat the final model on validation
  (TODO: name the datasets and give the numbers).

## Method

- **Input:** grayscale, resized to height 64 keeping the aspect ratio, width rounded to a multiple of 4
  (lines wider than 1200 px after resizing are dropped from training), padded per batch.
- **Labels:** Unicode NFC; one class per code point (168 classes including the CTC blank for the final model),
  so coeng and vowel signs are separate predictions.
- **Network:** ResNet-18 stem + layer1–3 (ImageNet weights, grayscale first layer, stride (2,1) in layer2/3 so the
  number of time steps is width/4) → 2-layer BiLSTM (128 hidden) → Linear → CTC. 3.6M parameters.
- **Training:** AdamW (weight decay 1e-2), OneCycle schedule, learning rate 2e-3 for the head and 5e-4 for the
  backbone, batch size 16, dropout 0.25, gradient clipping 5, CTC loss with `zero_infinity`. CPU only.
- **Mild augmentation:** width stretch 0.9–1.1, brightness/contrast jitter 0.3, rotation ±1°, small translation,
  scale 0.95–1.05, shear ±4°, Gaussian blur with probability 0.15. No flips.
- **Decoding:** greedy CTC. **Metrics:** CER (main) and WER with NFC normalization on both sides.
  Khmer has no spaces between most words, so WER is also computed after `khmernltk` word segmentation.
- **Data used for the final model:** course training split + the train and validation splits of the public dataset
  [Thareah/khmer-handwriting](https://huggingface.co/datasets/Thareah/khmer-handwriting) (MIT license).
  The course validation split was used only for model selection; the course test split only once for the final score.
  About 15% of the training lines were dropped automatically (too wide, or too long for the CTC time steps).

## Repository contents

| File | Purpose |
|---|---|
| `khmer_crnn.py` | Training (`train`), data statistics (`explore`) and test evaluation (`test`) |
| `predict.py` | Transcribe one or more line images with a trained run |
| `analyze.py` | Per-character error analysis on a split (default: validation) |
| `prepare_hf.py` | Download the public Hugging Face dataset into the course folder layout |
| `res18_h64_hf/` | Final model: `best.pt` (weights), `vocab.json`, `config.json` |

## Setup

```bash
pip install -r requirements.txt
```

The course dataset (`khmer_hw_ocr_v1.0_gold`) is **not** included: it is for course use only and must not be
redistributed. Put it anywhere and pass its path with `--data`. The first run with `--arch resnet` downloads the
ImageNet ResNet-18 weights.

## Usage

```bash
# 1. Look at the data (sizes, scripts, vocabulary, out-of-vocabulary characters)
python khmer_crnn.py explore --data path/to/khmer_hw_ocr_v1.0_gold

# 2. Download the public dataset used as extra training data
python prepare_hf.py --out hf_khmer

# 3. Train the final model (about 5.5 min/epoch on a laptop CPU)
python khmer_crnn.py train --data path/to/khmer_hw_ocr_v1.0_gold --extra hf_khmer \
    --out res18_h64_hf --arch resnet --aug_level mild --epochs 60 --height 64

# 4. Evaluate on the course test split (run once, after choosing the model on validation)
python khmer_crnn.py test --data path/to/khmer_hw_ocr_v1.0_gold --out res18_h64_hf --segment

# 5. Transcribe your own line image(s) (one tightly cropped text line per image)
python predict.py --run res18_h64_hf path/to/line.png

# 6. Per-character analysis on the validation split
python analyze.py --run res18_h64_hf --data path/to/khmer_hw_ocr_v1.0_gold
```

Other options of `train`: `--no_aug` / `--aug_level none|mild|strong`, `--height`, `--arch base|resnet`,
`--scratch` (ResNet without ImageNet weights), `--init RUN` (continue from another run's `best.pt`),
`--extra DIR [DIR ...]`. The height and architecture are saved in each run's `config.json`, so `test` and
`predict.py` always use the right settings.

## Limitations

- Single seed and small validation/test sets (194 and 217 lines): small differences are not reliable.
- The test split has no Latin lines and only 2 mixed lines, so per-script CER for those is not meaningful.
- Public-dataset labels follow the handwriting as written (including non-standard spellings), and spacing
  conventions differ from the course data.
- Input must be a single cropped text line; full pages need a text-line detector first.
- The writer overlap of the public dataset with the course validation/test writers is unknown.

## Credits

Course dataset: CADT Computer Vision students' notebooks (course use only).
Extra data: Thareah/khmer-handwriting on Hugging Face (MIT license).
Backbone initialization: torchvision ResNet-18 (ImageNet).
