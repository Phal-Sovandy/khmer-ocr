"""Collect test results and benchmarks of all recognition runs into reports/results.{json,md}.

    python -m evaluation.aggregate_results [--root experiments] [--out reports]

Layout: experiments/<ID>/<name>[_s<seed>]/ with ID in A1 A2 B1 B2 C1 C2, and
experiments/ablations/.../<name>[_s<seed>]/. Old-style top-level runs (experiments/A1_svtr_tiny_aug)
are mapped to their ID by prefix. Pretraining dirs (encoder.pt, no best.pt) are skipped.
Runs are grouped by (ID, name without the _s<seed> suffix); a run without a suffix counts as one seed
(its config seed). If an ID has several groups, the one with the most evaluated seeds is the main one.

Statistics: mean and sample std (ddof=1) over seeds. Comparison tables give delta = mean(B) - mean(A)
in test CER (negative = B better), the standard error of that difference, and flag deltas whose size
is below the larger of the two seed stds ("~ noise") or that rest on a single seed.
CER is over graphemes and is the primary metric; WER is indicative only (Khmer has no word spaces).

Standard library only (PyYAML is used when installed, else a minimal reader for the simple configs).
"""
import argparse
import json
import math
import os
import re
import time

ARCH_NAMES = {"svtr": "SVTR-T", "wavenet_svtr": "WaveNet-SVTR"}
ID_RE = re.compile(r"^(A|B|C)([12])$")
STRATEGY = {"A": "scratch", "B": "char-contrastive", "C": "line-contrastive"}
ARCH_OF = {"1": "svtr", "2": "wavenet_svtr"}
SEED_RE = re.compile(r"^(.*)_s(\d+)$")
METRICS = ("cer", "exact_acc", "wer", "loss", "oov_cer_lower_bound")


# ----------------------------------------------------------------------------- yaml
def _scalar(v):
    v = v.strip()
    if not v or v in ("null", "~", "None"):
        return None
    if v[0] in "'\"" and v[-1] == v[0]:
        return v[1:-1]
    if v in ("true", "True"):
        return True
    if v in ("false", "False"):
        return False
    if v[0] == "[" and v[-1] == "]":
        return [_scalar(x) for x in v[1:-1].split(",") if x.strip()]
    for t in (int, float):
        try:
            return t(v)
        except ValueError:
            pass
    return v


def _mini_yaml(text):
    """Nested block mappings with scalar / flow-list values and comments. Enough for our configs."""
    root, stack = {}, [(-1, None)]
    stack[0] = (-1, root)
    for raw in text.splitlines():
        line = re.sub(r"\s+#.*$", "", raw) if not raw.lstrip().startswith("#") else ""
        if not line.strip():
            continue
        ind = len(line) - len(line.lstrip())
        key, _, val = line.strip().partition(":")
        while stack[-1][0] >= ind:
            stack.pop()
        parent = stack[-1][1]
        if val.strip():
            parent[key.strip()] = _scalar(val)
        else:
            parent[key.strip()] = {}
            stack.append((ind, parent[key.strip()]))
    return root


def load_yaml(path):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    try:
        import yaml
        return yaml.safe_load(text) or {}
    except ImportError:
        return _mini_yaml(text)


# ----------------------------------------------------------------------------- collection
def _load_json(p):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def read_log(path):
    """log.jsonl -> list of records, last record per epoch wins (resume can repeat epochs)."""
    recs = {}
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            recs[r.get("epoch", len(recs) + 1)] = r
    return [recs[k] for k in sorted(recs)]


def is_run_dir(d):
    f = set(os.listdir(d))
    if "config.yaml" not in f or ("encoder.pt" in f and "best.pt" not in f):
        return False
    return bool(f & {"best.pt", "test_results.json", "log.jsonl"})


def exp_id_for(rel_parts):
    """(group id, category) from the run dir path relative to the experiments root."""
    if rel_parts[0] == "ablations":
        return ("ablations/" + "/".join(rel_parts[1:-1])).rstrip("/"), "ablation"
    if len(rel_parts) >= 2:
        return rel_parts[0], "main" if ID_RE.match(rel_parts[0]) else "other"
    m = re.match(r"^([ABC][12])_", rel_parts[0])      # old layout: experiments/A1_svtr_tiny_aug
    return (m.group(1), "main") if m else ("misc", "other")


def collect_runs(root):
    runs = []
    for dirpath, dirnames, _ in os.walk(root):
        dirnames.sort()
        if not is_run_dir(dirpath):
            continue
        rel = os.path.relpath(dirpath, root).replace("\\", "/").split("/")
        eid, cat = exp_id_for(rel)
        name = rel[-1]
        cfg = load_yaml(os.path.join(dirpath, "config.yaml"))
        m = SEED_RE.match(name)
        base, seed = (m.group(1), int(m.group(2))) if m else (name, cfg.get("seed"))
        if base.startswith(eid + "_"):
            base = base[len(eid) + 1:]                 # A1_svtr_tiny_aug -> svtr_tiny_aug
        log = read_log(os.path.join(dirpath, "log.jsonl"))
        vlog = [r for r in log if r.get("val_cer") is not None]
        best = min(vlog, key=lambda r: r["val_cer"]) if vlog else None
        bench = {dev: _load_json(os.path.join(dirpath, f"benchmark_{dev}.json")) for dev in ("cuda", "cpu")}
        model = cfg.get("model") or {}
        runs.append({
            "path": dirpath.replace("\\", "/"), "id": eid, "category": cat, "group": base,
            "seed": seed, "seed_suffix": bool(m), "arch": model.get("arch", "svtr"),
            "init_from": model.get("init_from"),
            "epochs_done": log[-1].get("epoch", len(log)) if log else 0,
            "epochs_cfg": (cfg.get("train") or {}).get("epochs"),
            "best_val_cer": best["val_cer"] if best else None,
            "best_val_epoch": best.get("epoch") if best else None,
            "test": _load_json(os.path.join(dirpath, "test_results.json")),
            "bench": {k: v for k, v in bench.items() if v},
        })
    return runs


# ----------------------------------------------------------------------------- statistics
def stats(xs):
    xs = [x for x in xs if isinstance(x, (int, float)) and not math.isnan(x)]
    if not xs:
        return None
    n = len(xs)
    mean = sum(xs) / n
    std = math.sqrt(sum((x - mean) ** 2 for x in xs) / (n - 1)) if n > 1 else None
    return {"mean": mean, "std": std, "n": n, "min": min(xs), "max": max(xs)}


def bench_summary(runs):
    """Efficiency numbers of a group, from the first run with a benchmark (CUDA preferred).
    Inference cost does not depend on the seed, so one run is enough."""
    for dev in ("cuda", "cpu"):
        for r in runs:
            b = r["bench"].get(dev)
            if not b:
                continue
            lat, mem, hw = b.get("latency", {}), b.get("memory", {}), b.get("hardware", {})
            return {"device": dev, "hardware": hw.get("gpu") or hw.get("cpu"), "threads": hw.get("threads"),
                    "params": b.get("params"), "encoder_params": b.get("encoder_params"),
                    "gflops": b.get("gflops"),
                    "lat_b1_ms": (lat.get("b1") or {}).get("median_ms"),
                    "lat_b1_p90_ms": (lat.get("b1") or {}).get("p90_ms"),
                    "lat_b32_ms_per_img": (lat.get("b32") or {}).get("median_ms_per_image"),
                    "peak_mem_b1_mb": (mem.get("b1") or {}).get("peak_mb"),
                    "peak_mem_b32_mb": (mem.get("b32") or {}).get("peak_mb"),
                    "ckpt_mb": b.get("ckpt_mb"), "weights_mb": b.get("weights_mb_fp32"),
                    "from": r["path"]}
    return None


def build_groups(runs):
    groups = {}
    for r in runs:
        key = f"{r['id']}/{r['group']}"
        g = groups.setdefault(key, {"key": key, "id": r["id"], "group": r["group"], "category": r["category"],
                                    "arch": r["arch"], "runs": []})
        g["runs"].append(r)
    for g in groups.values():
        ev = [r for r in g["runs"] if r["test"]]
        g["seeds"] = sorted(r["seed"] for r in ev if r["seed"] is not None)
        g["n_evaluated"] = len(ev)
        g["pending"] = [r["path"] for r in g["runs"] if not r["test"]]
        g["test"] = {k: stats([r["test"].get(k) for r in ev]) for k in METRICS}
        g["val_cer"] = stats([r["best_val_cer"] for r in g["runs"]])
        g["efficiency"] = bench_summary(g["runs"])
        g["arch_mismatch"] = len({r["arch"] for r in g["runs"]}) > 1
        m = ID_RE.match(g["id"])
        if m and ARCH_OF[m.group(2)] != g["arch"]:
            g["warning"] = f"{g['key']}: ID {g['id']} expects arch {ARCH_OF[m.group(2)]}, config says {g['arch']}"
    return groups


def main_groups(groups):
    """ID -> main group (most evaluated seeds, then most runs, then name)."""
    by_id = {}
    for g in groups.values():
        if g["category"] != "main":
            continue
        cur = by_id.get(g["id"])
        rank = (g["n_evaluated"], len(g["runs"]), g["group"])
        if cur is None or rank > (cur["n_evaluated"], len(cur["runs"]), cur["group"]):
            by_id[g["id"]] = g
    return by_id


def compare(a, b, label, metric="cer"):
    """delta = b - a on the test metric (for CER: negative = b better)."""
    if not a or not b or not a["test"].get(metric) or not b["test"].get(metric):
        return {"label": label, "a": a and a["key"], "b": b and b["key"], "available": False}
    sa, sb = a["test"][metric], b["test"][metric]
    delta = sb["mean"] - sa["mean"]
    single = sa["std"] is None or sb["std"] is None
    se = None if single else math.sqrt(sa["std"] ** 2 / sa["n"] + sb["std"] ** 2 / sb["n"])
    noise = None if single else max(sa["std"], sb["std"])
    flag = "single seed" if single else ("~ noise" if abs(delta) < noise else "")
    return {"label": label, "a": a["key"], "b": b["key"], "available": True, "metric": metric,
            "a_mean": sa["mean"], "a_std": sa["std"], "a_n": sa["n"],
            "b_mean": sb["mean"], "b_std": sb["std"], "b_n": sb["n"],
            "delta": delta, "rel_delta": delta / sa["mean"] if sa["mean"] else None,
            "se": se, "seed_std": noise, "flag": flag}


def interaction(by_id, strat):
    """(X2 - A2) - (X1 - A1): does pretraining help the two architectures differently?"""
    label = f"{STRATEGY[strat]}: gain WaveNet-SVTR vs gain SVTR-T"
    ids = ["A1", "A2", f"{strat}1", f"{strat}2"]
    if not all(i in by_id and by_id[i]["test"]["cer"] for i in ids):
        return {"label": label, "available": False}
    s = {i: by_id[i]["test"]["cer"] for i in ids}
    g1 = s[f"{strat}1"]["mean"] - s["A1"]["mean"]
    g2 = s[f"{strat}2"]["mean"] - s["A2"]["mean"]
    single = any(x["std"] is None for x in s.values())
    se = None if single else math.sqrt(sum(x["std"] ** 2 / x["n"] for x in s.values()))
    return {"label": label, "available": True, "gain_svtr": g1, "gain_wavenet": g2,
            "interaction": g2 - g1, "se": se,
            "flag": "single seed" if single else ("~ noise" if abs(g2 - g1) < 2 * se else "")}


def analyse(groups):
    by_id = main_groups(groups)
    strategies = ["A", "B", "C"]
    grid = {}
    for k, arch in ARCH_OF.items():
        grid[arch] = {}
        for s in strategies:
            g = by_id.get(f"{s}{k}")
            t = g["test"] if g else {}
            grid[arch][STRATEGY[s]] = {"id": f"{s}{k}", "key": g and g["key"], "cer": t.get("cer"),
                                       "exact_acc": t.get("exact_acc"), "efficiency": g and g["efficiency"]}
    G = by_id.get
    arch = lambda k: ARCH_NAMES[ARCH_OF[k]]
    rq = {
        "RQ1": [compare(G(f"{s}1"), G(f"{s}2"), f"{STRATEGY[s]}: WaveNet-SVTR vs SVTR-T") for s in strategies],
        "RQ2": [compare(G(f"A{k}"), G(f"{s}{k}"), f"{arch(k)}: {STRATEGY[s]} vs scratch")
                for k in "12" for s in strategies[1:]],
        "RQ3": [compare(G(f"B{k}"), G(f"C{k}"), f"{arch(k)}: line vs char pretraining") for k in "12"],
        "RQ4": [interaction(by_id, s) for s in strategies[1:]],
    }
    return by_id, grid, rq, strategies


# ----------------------------------------------------------------------------- markdown
def f_ms(s, digits=2):
    """'mean ± std (n=..)' of a stats dict, in percent."""
    if not s:
        return "-"
    out = f"{s['mean'] * 100:.{digits}f}"
    if s["std"] is not None:
        out += f" ± {s['std'] * 100:.{digits}f}"
    return out + f" (n={s['n']})"


def f_num(x, fmt="{:.2f}", k=1.0):
    return "-" if x is None else fmt.format(x * k)


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join("-" if c is None else str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def cmp_rows(items):
    rows = []
    for c in items:
        if not c.get("available"):
            rows.append([c["label"], c.get("a") or "-", c.get("b") or "-", "-", "-", "-", "not available"])
            continue
        spread = f_num(c["se"], "{:.2f}", 100) + (f" / {c['seed_std'] * 100:.2f}" if c["seed_std"] else "")
        rows.append([c["label"], f"{c['a_mean'] * 100:.2f} (n={c['a_n']})", f"{c['b_mean'] * 100:.2f} (n={c['b_n']})",
                     f"{c['delta'] * 100:+.2f}", f_num(c["rel_delta"], "{:+.1f}%", 100), spread, c["flag"]])
    return rows


EFF_HEADER = ["params M", "enc params M", "GFLOPs", "b1 ms", "b32 ms/img", "peak MB (b32)", "ckpt MB", "device"]


def efficiency_row(label, e, extra=()):
    if not e:
        return [label, *extra] + ["-"] * len(EFF_HEADER)
    dev = f"{e['device']} ({e['hardware']}" + (f", {e['threads']} thr" if e["device"] == "cpu" else "") + ")"
    return [label, *extra, f_num(e["params"], "{:.2f}", 1e-6), f_num(e["encoder_params"], "{:.2f}", 1e-6),
            f_num(e["gflops"]), f_num(e["lat_b1_ms"]), f_num(e["lat_b32_ms_per_img"]),
            f_num(e["peak_mem_b32_mb"], "{:.0f}"), f_num(e["ckpt_mb"], "{:.1f}"), dev]


def ablation_kind(g):
    k = g["key"].lower()
    if "/arch" in k:
        return "arch"
    if "pretrain" in k or "/finetune" in k or "/ft_" in k:
        return "pretrain"
    return "other"


def to_markdown(groups, by_id, grid, rq, strategies):
    L = ["# Results: Khmer handwritten text-line recognition", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python -m evaluation.aggregate_results`.",
         "Test CER over graphemes in %, mean ± sample std over seeds (n = evaluated seeds). Checkpoints "
         "selected on val; test evaluated once per run. WER is indicative only (Khmer has no word spaces).", ""]
    cols = [STRATEGY[s] for s in strategies]
    rows = [[ARCH_NAMES[a]] + [f"{grid[a][c]['id']}: {f_ms(grid[a][c]['cer'])}" for c in cols] for a in ARCH_OF.values()]
    L += ["## Main grid (test CER %, lower is better)", "", table(["model"] + cols, rows), ""]
    rows = [[ARCH_NAMES[a]] + [f_ms(grid[a][c]["exact_acc"]) for c in cols] for a in ARCH_OF.values()]
    L += ["Exact line accuracy (%, higher is better):", "", table(["model"] + cols, rows), ""]

    hdr = ["comparison", "A: CER %", "B: CER %", "Δ (B−A) pp", "rel Δ", "SE / max seed std", "flag"]
    titles = {"RQ1": "RQ1: convolution (WaveNet-SVTR) vs attention (SVTR-T)",
              "RQ2": "RQ2: contrastive pretraining vs supervised from scratch",
              "RQ3": "RQ3: character-level vs text-line-level pretraining"}
    for k, title in titles.items():
        L += [f"## {title}", "", table(hdr, cmp_rows(rq[k])), ""]
    L += ["Δ < 0: B is better. `~ noise`: |Δ| is smaller than the larger seed std. "
          "SE = sqrt(sA²/nA + sB²/nB).", ""]

    rows = []
    for c in rq["RQ4"]:
        if not c.get("available"):
            rows.append([c["label"], "-", "-", "-", "-", "not available"])
        else:
            rows.append([c["label"], f"{c['gain_svtr'] * 100:+.2f}", f"{c['gain_wavenet'] * 100:+.2f}",
                         f"{c['interaction'] * 100:+.2f}", f_num(c["se"], "{:.2f}", 100), c["flag"]])
    L += ["## RQ4: interaction and efficiency", "",
          "Pretraining gain = Δ CER vs scratch (pp, negative = helps); interaction = WaveNet gain − SVTR gain "
          "(`~ noise` if smaller than 2 SE).", "",
          table(["strategy", "gain SVTR-T", "gain WaveNet-SVTR", "interaction", "SE", "flag"], rows), ""]
    rows = [efficiency_row(f"{grid[a][c]['id']} {ARCH_NAMES[a]}", grid[a][c]["efficiency"], (c, f_ms(grid[a][c]["cer"])))
            for a in ARCH_OF.values() for c in cols]
    L += ["Accuracy next to efficiency (one benchmarked run per cell; batch-1 latency is the median per forward "
          "pass, batch-32 is per image):", "", table(["exp", "strategy", "test CER %"] + EFF_HEADER, rows), ""]

    abl = [g for g in groups.values() if g["category"] == "ablation"]
    for kind in ("arch", "pretrain", "other"):
        sel = sorted((g for g in abl if ablation_kind(g) == kind), key=lambda g: g["key"])
        if not sel:
            continue
        rows = [[g["key"], ARCH_NAMES.get(g["arch"], g["arch"]), f_ms(g["test"]["cer"]), f_ms(g["test"]["exact_acc"]),
                 f_ms(g["val_cer"]), f_num((g["efficiency"] or {}).get("params"), "{:.2f}", 1e-6),
                 f_num((g["efficiency"] or {}).get("gflops")), f_num((g["efficiency"] or {}).get("lat_b1_ms"))]
                for g in sel]
        L += [f"## Ablations: {kind}", "", table(["run", "arch", "test CER %", "exact %", "best val CER %",
                                                    "params M", "GFLOPs", "b1 ms"], rows), ""]

    rows = []
    for g in sorted(groups.values(), key=lambda g: g["key"]):
        rows.append([g["key"] + (" *" if by_id.get(g["id"]) is g else ""), ARCH_NAMES.get(g["arch"], g["arch"]),
                     ",".join(map(str, g["seeds"])) or "-", f_ms(g["test"]["cer"]), f_ms(g["test"]["exact_acc"]),
                     f_ms(g["test"]["wer"]), f_ms(g["val_cer"]), f_ms(g["test"]["oov_cer_lower_bound"]),
                     len(g["pending"])])
    L += ["## All groups", "", table(["group (* = main)", "arch", "seeds", "test CER %", "exact %", "WER % (indic.)",
                                      "best val CER %", "OOV CER floor %", "not evaluated"], rows), ""]
    L += ["## Efficiency (all groups)", "",
          table(["group"] + EFF_HEADER, [efficiency_row(g["key"], g["efficiency"])
                                         for g in sorted(groups.values(), key=lambda g: g["key"])]), ""]
    rows = []
    for g in sorted(groups.values(), key=lambda g: g["key"]):
        for r in sorted(g["runs"], key=lambda r: (r["seed"] is None, r["seed"] or 0)):
            t = r["test"] or {}
            rows.append([r["path"], r["seed"], f"{r['epochs_done']}/{r['epochs_cfg']}",
                         f_num(r["best_val_cer"], "{:.2f}", 100), r["best_val_epoch"],
                         f_num(t.get("cer"), "{:.2f}", 100), f_num(t.get("exact_acc"), "{:.2f}", 100),
                         t.get("ckpt_epoch")])
    L += ["## Runs", "", table(["run", "seed", "epochs", "best val CER %", "@epoch", "test CER %", "test exact %",
                                "ckpt epoch"], rows), ""]
    warns = [g["warning"] for g in groups.values() if g.get("warning")]
    warns += [f"{g['key']}: mixed architectures across seeds" for g in groups.values() if g["arch_mismatch"]]
    warns += [f"{r['path']}: training incomplete ({r['epochs_done']}/{r['epochs_cfg']} epochs)"
              for g in groups.values() for r in g["runs"]
              if isinstance(r["epochs_cfg"], int) and r["epochs_done"] < r["epochs_cfg"]]
    if warns:
        L += ["## Warnings", ""] + [f"- {w}" for w in warns] + [""]
    return "\n".join(L)


def aggregate(root="experiments", out="reports", quiet=False):
    runs = collect_runs(root) if os.path.isdir(root) else []
    groups = build_groups(runs)
    by_id, grid, rq, strategies = analyse(groups)
    os.makedirs(out, exist_ok=True)
    slim = {k: {**{kk: vv for kk, vv in g.items() if kk != "runs"}, "runs": [r["path"] for r in g["runs"]]}
            for k, g in groups.items()}
    data = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "root": root,
            "main": {i: g["key"] for i, g in by_id.items()}, "strategies": [STRATEGY[s] for s in strategies],
            "arch_names": ARCH_NAMES, "grid": grid, "rq": rq, "groups": slim,
            "runs": [{k: v for k, v in r.items() if k != "bench"} for r in runs]}
    jp, mp = os.path.join(out, "results.json"), os.path.join(out, "results.md")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    with open(mp, "w", encoding="utf-8") as f:
        f.write(to_markdown(groups, by_id, grid, rq, strategies))
    if not quiet:
        print(f"{len(runs)} runs in {len(groups)} groups ({sum(g['n_evaluated'] for g in groups.values())} "
              f"evaluated); wrote {jp} and {mp}")
    return data


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="experiments")
    ap.add_argument("--out", default="reports")
    a = ap.parse_args(argv)
    return aggregate(a.root, a.out)


if __name__ == "__main__":
    main()
