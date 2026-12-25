"""Experiment orchestrator for the recognition study.

    python scripts/run_experiments.py --exp A1 A2 B1 B2 C1 C2 [--seeds 42 43 44]
                              [--stage all|pretrain|finetune|eval|bench ...] [--dry-run] [--skip-done]
    python scripts/run_experiments.py --ablations arch pretrain --seeds 42 --skip-done
    python scripts/run_experiments.py --exp A1 A2 --dry-run          # prints the commands, needs no data/GPU/torch

Per experiment and seed N (pretrained encoders are always the SAME seed's):
    A*   scripts/train.py --config configs/A*/train.yaml --seed N
    B*   training.pretrain_character (configs/B*/pretrain.yaml)  -> experiments/B*/<name>_sN/encoder.pt
         scripts/train.py --config configs/B*/finetune.yaml --seed N --init-from <that encoder.pt>
    C*   training.pretrain_textline  (configs/C*/pretrain.yaml), then fine-tune as above
    then scripts/evaluate.py on test (val-selected best.pt), evaluation.benchmark (first seed only unless
    --bench-all-seeds; inference cost does not depend on the seed), and finally
    evaluation.aggregate_results -> reports/results.{json,md}.

Existing outputs: with --skip-done, finished steps are skipped (pretrain: encoder.pt; training: best.pt
and log.jsonl reached train.epochs; eval: test_results.json, unless the run was trained or resumed in the same
plan; bench: benchmark_<device>.json) and
unfinished training / pretraining is resumed from last.pt. Without --skip-done a step whose run dir
already has a log.jsonl is refused (use --skip-done to resume, or --force to run again into it).
Every command is printed before it runs; the first failure stops everything.

Ablations: configs/ablations/arch_*.yaml are training configs (scripts/train.py). configs/ablations/
pretrain_*.yaml are pretraining configs (they have a `pretrain:` section; level from pretrain.level
or the file name: *char* -> character, else text line), each fine-tuned with `finetune_config:` from
the file if given, else <stem>_finetune.yaml next to it, else the shared configs/ablations/finetune.yaml
with --name ft_<name> (-> experiments/ablations/finetune/ft_<name>_s<seed>).
A pretrain_* config without a `pretrain:` section is treated as a training config.
"""
import argparse
import glob
import json
import os
import shlex
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root
sys.path.insert(0, ROOT)

from evaluation.aggregate_results import load_yaml, read_log

PY = sys.executable
SEEDS = [42, 43, 44]


def plan_for(eid):
    """Experiment ID -> list of steps (kind, config, takes the previous step's encoder)."""
    if eid in ("A1", "A2"):
        return [("train", f"configs/{eid}/train.yaml", False)]
    k = eid[-1]
    if eid in ("B1", "B2"):
        return [("pretrain_char", f"configs/{eid}/pretrain.yaml", False),
                ("train", f"configs/{eid}/finetune.yaml", True)]
    if eid in ("C1", "C2"):
        return [("pretrain_line", f"configs/{eid}/pretrain.yaml", False),
                ("train", f"configs/{eid}/finetune.yaml", True)]
    raise SystemExit(f"unknown experiment ID {eid!r} (A1 A2 B1 B2 C1 C2)")


def fmt(cmd):
    return " ".join(shlex.quote(str(c).replace("\\", "/")) for c in cmd)


class Runner:
    def __init__(self, a):
        self.a = a
        self.done_cmds = set()
        self.trained = set()          # run dirs trained or resumed in this plan: their old test result is stale
        self.ran = []
        self.bench_device = a.bench_device
        if self.bench_device == "auto":
            try:
                import torch
                self.bench_device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                self.bench_device = "cpu"

    # ------------------------------------------------------------------ helpers
    def cfg(self, path):
        if os.path.isfile(path):
            return load_yaml(path)
        if not self.a.dry_run:
            raise SystemExit(f"missing config {path}")
        print(f"  ! {path} does not exist (dry run: guessing its run dir)")
        parts = path.replace("\\", "/").split("/")
        return {"out_dir": f"experiments/{parts[1] if len(parts) > 2 else 'misc'}",
                "name": os.path.splitext(parts[-1])[0], "train": {}}

    @staticmethod
    def run_dir(cfg, seed, name=None):
        n = name or cfg.get("name", "run")
        if seed is not None:
            n = f"{n}_s{seed}"
        return os.path.join(cfg.get("out_dir", "experiments"), n).replace("\\", "/")

    def stage_on(self, stage):
        s = self.a.stage
        return "all" in s or stage in s

    def exec(self, cmd, why=""):
        key = fmt(cmd)
        if key in self.done_cmds:
            return
        self.done_cmds.add(key)
        print(f"$ {key}" + (f"    # {why}" if why else ""), flush=True)
        if self.a.dry_run:
            return
        r = subprocess.run(cmd)
        self.ran.append(key)
        if r.returncode != 0:
            raise SystemExit(f"FAILED (exit {r.returncode}): {key}")

    def skip(self, what, rd):
        print(f"  = skip {what}: {rd} done")

    def existing_guard(self, rd):
        """Refuse to run into a dir that already has a training log, unless --force."""
        if os.path.isfile(os.path.join(rd, "log.jsonl")) and not self.a.force:
            raise SystemExit(f"{rd} already has a log.jsonl; use --skip-done to resume/skip or --force to rerun")

    # ------------------------------------------------------------------ steps
    def pretrain(self, kind, config, seed, init_from=None, name=None):
        cfg = self.cfg(config)
        rd = self.run_dir(cfg, seed, name)
        enc = f"{rd}/encoder.pt"
        if not self.stage_on("pretrain"):
            return enc
        module = "training.pretrain_character" if kind == "pretrain_char" else "training.pretrain_textline"
        cmd = [PY, "-m", module, "--config", config]
        if seed is not None:
            cmd += ["--seed", str(seed)]
        if name:
            cmd += ["--name", name]
        if init_from:
            cmd += ["--init-from", init_from]
        if os.path.isfile(enc) and self.a.skip_done:
            self.skip(kind, rd)
            return enc
        if self.a.skip_done:
            cmd += ["--resume", "auto"]               # last.pt if present, else fresh
        else:
            self.existing_guard(rd)
        self.exec(cmd, kind)
        return enc

    def train_done(self, rd, cfg):
        if not os.path.isfile(f"{rd}/best.pt"):
            return False
        log = read_log(f"{rd}/log.jsonl")
        want = (cfg.get("train") or {}).get("epochs")
        return bool(log) and (want is None or log[-1].get("epoch", 0) >= want)

    def train(self, config, seed, init_from=None, name=None):
        cfg = self.cfg(config)
        rd = self.run_dir(cfg, seed, name)
        if not self.stage_on("finetune"):
            return rd
        cmd = [PY, "scripts/train.py", "--config", config]
        if seed is not None:
            cmd += ["--seed", str(seed)]
        if name:
            cmd += ["--name", name]
        if init_from:
            cmd += ["--init-from", init_from]
            if not self.a.dry_run and not os.path.isfile(init_from):
                raise SystemExit(f"pretrained encoder not found: {init_from}")
        if self.a.skip_done and self.train_done(rd, cfg):
            self.skip("train", rd)
            return rd
        if self.a.skip_done and os.path.isfile(f"{rd}/last.pt"):
            cmd += ["--resume", f"{rd}/last.pt"]
            why = "resume"
        else:
            self.existing_guard(rd)
            why = "fine-tune" if init_from else "train"
        self.trained.add(rd)
        self.exec(cmd, why)
        return rd

    def evaluate(self, rd):
        if not self.stage_on("eval"):
            return
        if self.a.skip_done and os.path.isfile(f"{rd}/test_results.json") and rd not in self.trained:
            return self.skip("eval", rd)
        self.exec([PY, "scripts/evaluate.py", "--exp", rd, "--split", "test",
                   "--batch-size", str(self.a.eval_batch_size)], "test, val-selected best.pt")

    def bench(self, rd, first_seed):
        if not self.stage_on("bench") or not (first_seed or self.a.bench_all_seeds):
            return
        if self.a.skip_done and os.path.isfile(f"{rd}/benchmark_{self.bench_device}.json"):
            return self.skip("bench", rd)
        self.exec([PY, "-m", "evaluation.benchmark", "--exp", rd, "--device", self.bench_device], "efficiency")

    def finish_run(self, rd, first_seed):
        self.evaluate(rd)
        self.bench(rd, first_seed)

    # ------------------------------------------------------------------ experiments
    def experiment(self, eid, seeds):
        for i, seed in enumerate(seeds):
            print(f"\n=== {eid} seed {seed} ===")
            enc = None
            for kind, config, chain in plan_for(eid):
                init = enc if chain else None
                if kind.startswith("pretrain"):
                    enc = self.pretrain(kind, config, seed, init)
                else:
                    self.finish_run(self.train(config, seed, init), i == 0)

    def ablations(self, kind, seeds):
        files = sorted(glob.glob(f"configs/ablations/{kind}_*.yaml"))
        files = [f for f in files if not f.endswith("_finetune.yaml")]
        if not files:
            print(f"\n(no configs/ablations/{kind}_*.yaml found)")
        for f in files:
            f = f.replace("\\", "/")
            cfg = self.cfg(f)
            for i, seed in enumerate(seeds):
                print(f"\n=== ablation {f} seed {seed} ===")
                if "pretrain" not in cfg:
                    self.finish_run(self.train(f, seed), i == 0)
                    continue
                stem = os.path.splitext(os.path.basename(f))[0]
                pcfg = cfg["pretrain"] or {}
                level = pcfg.get("level") or ("char" if "char" in stem else "line")
                pkind = "pretrain_char" if str(level).startswith("char") else "pretrain_line"
                enc = self.pretrain(pkind, f, seed, init_from=None)
                ft, ft_name = self.ablation_finetune_config(f, cfg, stem)
                self.finish_run(self.train(ft, seed, enc, name=ft_name), i == 0)

    def ablation_finetune_config(self, f, cfg, stem):
        """(config, --name) used to fine-tune a pretraining ablation."""
        if cfg.get("finetune_config"):
            return cfg["finetune_config"], None
        sib = f"{os.path.dirname(f)}/{stem}_finetune.yaml"
        if os.path.isfile(sib):
            return sib, None
        # shared ablation fine-tune config (out_dir experiments/ablations/finetune), run name ft_<name>
        return f"{os.path.dirname(f)}/finetune.yaml", f"ft_{cfg.get('name', stem)}"

    def aggregate(self):
        if self.a.no_aggregate:
            return
        print()
        self.exec([PY, "-m", "evaluation.aggregate_results", "--root", "experiments", "--out", self.a.reports],
                  "results tables")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", nargs="*", default=[], help="A1 A2 B1 B2 C1 C2")
    ap.add_argument("--ablations", nargs="*", default=[], choices=["arch", "pretrain"])
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--stage", nargs="+", default=["all"],
                    choices=["all", "pretrain", "finetune", "eval", "bench"])
    ap.add_argument("--dry-run", action="store_true", help="print commands only")
    ap.add_argument("--skip-done", action="store_true", help="skip finished steps, resume unfinished ones")
    ap.add_argument("--force", action="store_true", help="run even if the run dir already has a log")
    ap.add_argument("--bench-device", default="auto", help="auto | cpu | cuda")
    ap.add_argument("--bench-all-seeds", action="store_true")
    ap.add_argument("--eval-batch-size", type=int, default=64)
    ap.add_argument("--reports", default="reports")
    ap.add_argument("--no-aggregate", action="store_true")
    a = ap.parse_args(argv)
    if not a.exp and not a.ablations:
        ap.error("give --exp and/or --ablations")
    os.chdir(ROOT)                                            # all paths are relative to the repo root
    r = Runner(a)
    print(f"python: {PY}\nseeds: {a.seeds}  stages: {a.stage}  bench device: {r.bench_device}"
          + ("  [DRY RUN]" if a.dry_run else ""))
    for eid in a.exp:
        r.experiment(eid, a.seeds)
    for kind in a.ablations:
        r.ablations(kind, a.seeds)
    r.aggregate()
    print(f"\n{'planned' if a.dry_run else 'ran'} {len(r.done_cmds) if a.dry_run else len(r.ran)} command(s)")
    return r


if __name__ == "__main__":
    main()
