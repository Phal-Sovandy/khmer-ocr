"""Tests for scripts/evaluate.py, evaluation/{benchmark,aggregate_results,visualization}.py, scripts/run_experiments.py.

    python tests/test_evaluation.py

Builds everything in a temp dir: a random-weight SVTR run (config.yaml, vocab.json, best.pt, log.jsonl)
and a tiny HF DatasetDict with PIL images. Tests that need torch / datasets / matplotlib are skipped
(and reported) when those packages are missing; the aggregation and dry-run tests need only the
standard library.
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

HAS = {m: importlib.util.find_spec(m) is not None for m in ("torch", "datasets", "yaml", "matplotlib", "PIL")}
TEXTS = ["សួស្តី", "កម្ពុជា", "ភាសាខ្មែរ", "សាលារៀន", "ទឹក", "ផ្ទះ"]
TEST_TEXTS = ["សួស្តី", "កម្ពុជា ឃ្លាំ", "ទឹកផ្ទះ"]          # ឃ្លាំ: graphemes not in the train vocab
SMALL_CFG = {"name": "tiny", "seed": 42,
             "data": {"hf_path": None, "unit": "grapheme", "img_h": 32, "img_w": 128, "augment": False},
             "model": {"arch": "svtr", "variant": "tiny", "drop_path_rate": 0.0},
             "train": {"epochs": 2, "batch_size": 4}, "out_dir": None}


def _requires(*mods):
    missing = [m for m in mods if not HAS[m]]
    if missing:
        print(f"  SKIPPED (missing {', '.join(missing)})")
        return False
    return True


def make_dataset(tmp):
    from datasets import Dataset, DatasetDict, Features, Image, Value
    from PIL import Image as PILImage, ImageDraw
    feats = Features({"image": Image(), "text": Value("string")})

    def ds(texts):
        imgs = []
        for i, _ in enumerate(texts):
            im = PILImage.new("RGB", (160 + 20 * i, 40), "white")
            ImageDraw.Draw(im).rectangle([10, 10, 60 + 10 * i, 30], fill="black")
            imgs.append(im)
        return Dataset.from_dict({"image": imgs, "text": texts}, features=feats)
    path = os.path.join(tmp, "splits")
    DatasetDict(train=ds(TEXTS), val=ds(TEXTS[:2]), test=ds(TEST_TEXTS)).save_to_disk(path)
    return path


def make_run(tmp, hf_path):
    import torch
    import yaml
    from khmer_data.preprocessing import Vocab
    from models.factory import build_model
    cfg = json.loads(json.dumps(SMALL_CFG))
    cfg["data"]["hf_path"] = hf_path
    cfg["out_dir"] = os.path.join(tmp, "experiments", "A1")
    run = os.path.join(cfg["out_dir"], "tiny_s42")
    os.makedirs(run)
    vocab = Vocab.build(TEXTS, "grapheme")
    vocab.save(os.path.join(run, "vocab.json"))
    with open(os.path.join(run, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True)
    torch.manual_seed(0)
    model = build_model(cfg, vocab, load_pretrained=False)
    torch.save({"model": model.state_dict(), "epoch": 2, "best_cer": 0.9, "cfg": cfg}, os.path.join(run, "best.pt"))
    with open(os.path.join(run, "log.jsonl"), "w") as f:
        for e in (1, 2):
            f.write(json.dumps({"epoch": e, "train_loss": 5.0 / e, "val_cer": 1.0 / e, "val_loss": 4.0 / e,
                                "lr": 1e-3 / e}) + "\n")
    return run, vocab


def test_evaluate_hf(tmp):
    print("test_evaluate_hf")
    if not _requires("torch", "datasets", "yaml", "PIL"):
        return None
    spec = importlib.util.spec_from_file_location("evaluate_script", os.path.join(ROOT, "scripts", "evaluate.py"))
    evaluate_hf = importlib.util.module_from_spec(spec)      # loaded by path: `evaluate` is also a pip package
    spec.loader.exec_module(evaluate_hf)
    run, vocab = make_run(tmp, make_dataset(tmp))
    res = evaluate_hf.main(["--exp", run, "--device", "cpu", "--batch-size", "2"])[0]
    for k in ("cer", "wer", "exact_acc", "loss", "n", "oov_units", "oov_cer_lower_bound"):
        assert k in res, k
    assert res["n"] == len(TEST_TEXTS)
    assert res["oov_units"] > 0 and 0 < res["oov_cer_lower_bound"] < 1
    assert res["ckpt_epoch"] == 2
    saved = json.load(open(os.path.join(run, "test_results.json"), encoding="utf-8"))
    assert saved["cer"] == res["cer"]
    lines = open(os.path.join(run, "test_predictions.tsv"), encoding="utf-8").read().splitlines()
    assert lines[0] == "idx\tgt\tpred\tcer\tsource" and len(lines) == 1 + len(TEST_TEXTS)
    # metrics must match the trainer's evaluate() on the same loader
    from torch.utils.data import DataLoader
    from datasets import load_from_disk
    from khmer_data.recognition_dataset import HFRecognitionDataset, collate
    from training.trainer import Trainer
    model, vocab, cfg, _ = evaluate_hf.load_run(run)
    ds = HFRecognitionDataset(load_from_disk(cfg["data"]["hf_path"])["test"], vocab, 32, 128)
    m = Trainer(model, vocab, {"train": {"lr": 1e-3, "weight_decay": 0.0}}, run, evaluate_hf.torch.device("cpu")) \
        .evaluate(DataLoader(ds, 2, collate_fn=collate))
    assert abs(m["cer"] - res["cer"]) < 1e-9 and abs(m["loss"] - res["loss"]) < 1e-5, (m, res)
    print(f"  ok: CER {res['cer']:.3f}, OOV floor {res['oov_cer_lower_bound']:.3f}")
    return run


def test_benchmark(tmp, run):
    print("test_benchmark")
    if run is None or not _requires("torch", "yaml"):
        return
    from evaluation import benchmark
    res = benchmark.main(["--exp", run, "--device", "cpu", "--batch-size", "1", "2", "--warmup", "1", "--runs", "3"])[0]
    assert res["params"] > res["encoder_params"] > 0
    assert res["flops"] and res["flops"] > 0, res.get("flops_error")
    assert res["latency"]["b2"]["median_ms"] > 0 and res["memory"]["b1"]["peak_mb"] is None
    assert os.path.isfile(os.path.join(run, "benchmark_cpu.json")) and res["ckpt_mb"] > 0
    cfg_path = os.path.join(run, "config.yaml")
    res2 = benchmark.main(["--config", cfg_path, "--device", "cpu", "--batch-size", "1", "--warmup", "1",
                           "--runs", "2", "--out-dir", os.path.join(tmp, "bench"), "--vocab-size", "50"])[0]
    assert res2["ckpt_mb"] is None and res2["vocab_size"] == 50
    print(f"  ok: {benchmark.summary(res)}")


def fake_results(root):
    """A1/A2/B1 with 2 seeds, plus an old-style single run, a pretrain dir and an ablation."""
    cers = {"A1": (0.30, 0.32), "A2": (0.27, 0.28), "B1": (0.25, 0.31)}
    arch = {"A1": "svtr", "A2": "wavenet_svtr", "B1": "svtr"}
    for eid, vals in cers.items():
        for seed, c in zip((42, 43), vals):
            d = os.path.join(root, eid, f"run_s{seed}")
            os.makedirs(d)
            open(os.path.join(d, "config.yaml"), "w").write(
                f"name: run\nseed: {seed}\nmodel:\n  arch: {arch[eid]}   # comment\ntrain:\n  epochs: 3\n")
            open(os.path.join(d, "best.pt"), "w").write("x")
            open(os.path.join(d, "log.jsonl"), "w").write(
                "\n".join(json.dumps({"epoch": e, "val_cer": c + 0.1 / e}) for e in (1, 2, 3)))
            json.dump({"cer": c, "wer": 0.7, "exact_acc": 1 - c, "loss": 1.0, "n": 358, "oov_cer_lower_bound": 0.01},
                      open(os.path.join(d, "test_results.json"), "w"))
            if seed == 42:
                json.dump({"params": 4.2e6 if eid != "A2" else 3.1e6, "encoder_params": 3.9e6, "gflops": 1.5,
                           "latency": {"b1": {"median_ms": 10.0, "p90_ms": 12.0},
                                       "b32": {"median_ms_per_image": 1.0}},
                           "memory": {"b1": {"peak_mb": None}}, "ckpt_mb": 48.0, "weights_mb_fp32": 16.0,
                           "hardware": {"cpu": "fake", "threads": 4}},
                          open(os.path.join(d, "benchmark_cpu.json"), "w"))
    p = os.path.join(root, "B1", "pretrain_char_s42")         # pretraining dir: must be skipped
    os.makedirs(p)
    open(os.path.join(p, "config.yaml"), "w").write("name: pretrain_char\n")
    open(os.path.join(p, "encoder.pt"), "w").write("x")
    o = os.path.join(root, "A1_old_style")                    # old layout, no seed suffix, not evaluated
    os.makedirs(o)
    open(os.path.join(o, "config.yaml"), "w").write("name: A1_old_style\nseed: 7\ntrain:\n  epochs: 5\n")
    open(os.path.join(o, "log.jsonl"), "w").write(json.dumps({"epoch": 2, "val_cer": 0.5}))
    a = os.path.join(root, "ablations", "arch_no_dilation_s42")
    os.makedirs(a)
    open(os.path.join(a, "config.yaml"), "w").write("name: arch_no_dilation\nmodel:\n  arch: wavenet_svtr\n")
    json.dump({"cer": 0.29, "exact_acc": 0.5}, open(os.path.join(a, "test_results.json"), "w"))


def test_aggregate(tmp):
    print("test_aggregate")
    from evaluation.aggregate_results import aggregate
    root, out = os.path.join(tmp, "agg_exp"), os.path.join(tmp, "reports")
    fake_results(root)
    R = aggregate(root, out, quiet=True)
    g = R["groups"]
    assert set(g) == {"A1/run", "A2/run", "B1/run", "A1/old_style", "ablations/arch_no_dilation"}, set(g)
    assert R["main"]["A1"] == "A1/run"
    a1 = g["A1/run"]["test"]["cer"]
    assert a1["n"] == 2 and abs(a1["mean"] - 0.31) < 1e-12 and abs(a1["std"] - 0.0141421356) < 1e-6
    rq1 = R["rq"]["RQ1"][0]
    assert rq1["available"] and abs(rq1["delta"] - (0.275 - 0.31)) < 1e-12 and rq1["flag"] == ""
    rq2 = [c for c in R["rq"]["RQ2"] if c["available"]][0]
    assert rq2["b"] == "B1/run" and rq2["flag"] == "~ noise"   # B1 std 0.042 > |delta| 0.03
    assert not R["rq"]["RQ4"][0]["available"]                  # needs B2
    assert R["grid"]["svtr"]["scratch"]["efficiency"]["params"] == 4.2e6
    md = open(os.path.join(out, "results.md"), encoding="utf-8").read()
    for s in ("Main grid", "RQ1", "RQ2", "RQ3", "RQ4", "Ablations: arch", "training incomplete"):
        assert s in md, s
    print("  ok")
    return os.path.join(out, "results.json"), root


def test_visualization(tmp, results_json, agg_root, run):
    print("test_visualization")
    from evaluation import visualization as V
    g, p = V.diff_html("កម្ពុជា", "កម្ពជា")
    assert "del" in g and "ins" not in g, (g, p)
    if run is not None:
        V.main(["errors", "--exp", run, "--n", "2", "--out", os.path.join(tmp, "errors.html")])
        page = open(os.path.join(tmp, "errors.html"), encoding="utf-8").read()
        assert page.count("data:image/png;base64,") == 2
    if not _requires("matplotlib"):
        return
    V.main(["curves", "--runs", os.path.join(agg_root, "A1", "run_s42"), os.path.join(agg_root, "A2", "run_s42"),
            "--out", os.path.join(tmp, "curves.png")])
    V.main(["grid", "--results", results_json, "--out", os.path.join(tmp, "grid.png")])
    V.main(["scatter", "--results", results_json, "--x", "params", "--out", os.path.join(tmp, "scatter.png")])
    for f in ("curves.png", "grid.png", "scatter.png"):
        assert os.path.getsize(os.path.join(tmp, f)) > 1000
    print("  ok")


def test_dry_run():
    print("test_run_experiments_dry_run")
    cmd = [sys.executable, os.path.join(ROOT, "scripts/run_experiments.py"), "--exp", "A1", "A2", "B1", "C2",
           "--seeds", "1", "2", "--dry-run", "--ablations", "arch", "pretrain", "--bench-device", "cpu"]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    out = r.stdout
    assert "scripts/train.py --config configs/A1/train.yaml --seed 1" in out
    assert "--init-from experiments/B1/" in out and "_s2/encoder.pt" in out
    assert out.count("training.pretrain_character --config configs/B1/pretrain.yaml --seed 1") == 1
    assert "training.pretrain_textline --config configs/C2/pretrain.yaml --seed 1" in out
    assert "evaluation.aggregate_results" in out
    print("  ok")


def main():
    print("packages:", {k: v for k, v in HAS.items()})
    tmp = tempfile.mkdtemp(prefix="khmer_eval_test_")
    try:
        run = test_evaluate_hf(tmp)
        test_benchmark(tmp, run)
        results_json, agg_root = test_aggregate(tmp)
        test_visualization(tmp, results_json, agg_root, run)
        test_dry_run()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("all tests passed" if all(HAS.values()) else "passed (some tests skipped, see above)")


if __name__ == "__main__":
    main()
