# Contributing

Thanks for helping with Khmer OCR. This is a group research project: every model shares one data pipeline,
trainer and evaluation, so results are only comparable if everyone follows the same rules. Please read this
page before opening a pull request.

By taking part you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Setup

    git clone https://github.com/Phal-Sovandy/khmer-ocr.git
    cd khmer-ocr
    git checkout dev
    conda create -n khmer-ocr python=3.11 && conda activate khmer-ocr
    pip install -r requirements.txt

Get the data as described in [README: Data](README.md#data). Training on Kaggle instead? Use
[`notebooks/kaggle_train.ipynb`](notebooks/kaggle_train.ipynb) and
[`notebooks/kaggle_training_instructions.pdf`](notebooks/kaggle_training_instructions.pdf).

## Data rules (important)

- **Never commit data or trained runs.** `data/` and `experiments/` are git-ignored; keep it that way.
- The **CADT gold set is course-only**: never commit it, upload it to a public place, or put its images in
  notebooks, docs or issues. On Kaggle keep it in a **private** dataset.
- Public datasets keep their own licenses (see [README: Data](README.md#data)); credit them when you use them.

## Experiment rules

These keep the comparison between models fair:

- Every model uses the same data recipe (`configs/data/lines_v2.yaml`) and label unit (`grapheme`).
  Change the recipe only **before** the comparative runs, never between them.
- Select checkpoints on **val** only. Use **test** only for reporting, once per run; never tune on it.
- One change at a time: an ablation config is a copy of its base config with exactly one setting changed.
- Use seed 42 unless the experiment plan says otherwise.
- Don't change a model or config after its reported run; add a new config instead.

## Workflow

1. Branch off `dev`: `git checkout dev && git pull && git checkout -b <type>/<short-name>`
   (for example `models/my-model`, `fix/eval-path`, `docs/readme`).
2. Make the change, with a test where it makes sense (see below).
3. Run the tests you touched plus a smoke test (below).
4. Open a pull request **into `dev`**. `main` is updated from `dev`.

Commit messages: a short summary line in the imperative ("Add CRNN config", "Fix gold path"), then a blank line
and, if needed, what changed and why.

## Tests and smoke test

Tests are plain scripts:

    python tests/test_svtr_shapes.py
    python tests/test_teammate_models.py
    # ... see README: Tests for the full list

Smoke test any training change on 200 rows per split, then delete the run folder:

    python scripts/train.py --config configs/<model>/train.yaml --name smoke
    # with data.limit: 200 set in a copy of the config

## Adding a model

Follow [README: Adding or changing your model](README.md#adding-or-changing-your-model). In short: put the
network in `models/<model>.py`, register it in `models/factory.py`, copy `configs/A1/train.yaml` to
`configs/<model>/train.yaml`, and add a test in `tests/`.

## Pull request checklist

- [ ] Branch is based on the latest `dev`, and the PR targets `dev`
- [ ] No files from `data/`, `experiments/`, checkpoints (`*.pt`) or course data
- [ ] Tests for the changed parts pass, and a smoke test ran if training code changed
- [ ] Configs of already-reported runs are unchanged
- [ ] README updated if commands, paths or results changed

## Questions

Open an issue, or ask in the team chat.
