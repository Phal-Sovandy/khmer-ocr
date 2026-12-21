"""Figures and reports for the recognition experiments.

    python -m evaluation.visualization curves  --runs experiments/A1/svtr_tiny_aug_s42 experiments/A2/... --out reports/curves.png
    python -m evaluation.visualization grid    --results reports/results.json --out reports/grid.png
    python -m evaluation.visualization scatter --results reports/results.json --x latency --out reports/cer_vs_latency.png
    python -m evaluation.visualization errors  --exp experiments/A1/svtr_tiny_aug_s42 --n 30 --out reports/errors_A1.html

matplotlib only draws charts (labels are ASCII: run names, experiment IDs). Khmer text is shown only in
the HTML error report, which the browser renders with a Khmer font; images are embedded as base64.
`errors` needs <exp>/test_predictions.tsv from scripts/evaluate.py and the HF dataset for the images.
"""
import argparse
import base64
import difflib
import html
import io
import json
import os
import random

from evaluation.aggregate_results import read_log

ARCH_LABEL = {"svtr": "SVTR-T", "wavenet_svtr": "WaveNet-SVTR"}
STRAT_COLOR = {"scratch": "#4C72B0", "char-contrastive": "#DD8452", "line-contrastive": "#55A868"}
ARCH_MARKER = {"svtr": "o", "wavenet_svtr": "s"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _save(fig, out):
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"wrote {out}")


def run_label(path):
    p = os.path.normpath(path).replace("\\", "/").rstrip("/")
    if p.endswith("log.jsonl"):
        p = os.path.dirname(p)
    parts = p.split("/")
    return "/".join(parts[-2:]) if len(parts) >= 2 and parts[-2] != "experiments" else parts[-1]


# ----------------------------------------------------------------------------- curves
def plot_curves(runs, out, labels=None, title=None):
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    cmap = plt.get_cmap("tab10")
    for i, r in enumerate(runs):
        log = read_log(r if r.endswith(".jsonl") else os.path.join(r, "log.jsonl"))
        if not log:
            print(f"warning: no log for {r}")
            continue
        lab = labels[i] if labels and i < len(labels) else run_label(r)
        c = cmap(i % 10)
        ep = [x["epoch"] for x in log]
        vc = [x.get("val_cer") for x in log]
        if any(v is not None for v in vc):
            axes[0].plot(ep, vc, color=c, label=lab, lw=1.3)
            b = min((x for x in log if x.get("val_cer") is not None), key=lambda x: x["val_cer"])
            axes[0].scatter([b["epoch"]], [b["val_cer"]], color=c, s=18, zorder=3)
        if any("train_loss" in x for x in log):
            axes[1].plot(ep, [x.get("train_loss") for x in log], color=c, lw=1.3, label=f"{lab} train")
        if any("val_loss" in x for x in log):
            axes[1].plot(ep, [x.get("val_loss") for x in log], color=c, lw=1.3, ls="--", label=f"{lab} val")
        if any("loss" in x and "train_loss" not in x for x in log):     # pretraining logs
            axes[1].plot(ep, [x.get("loss") for x in log], color=c, lw=1.3, label=f"{lab} loss")
        if any("lr" in x for x in log):
            axes[2].plot(ep, [x.get("lr") for x in log], color=c, lw=1.3, label=lab)
    axes[0].set(title="Validation CER (dot = selected checkpoint)", xlabel="epoch", ylabel="CER")
    axes[0].set_ylim(bottom=0)
    axes[1].set(title="CTC loss (solid train, dashed val)", xlabel="epoch", ylabel="loss")
    axes[2].set(title="Learning rate", xlabel="epoch", ylabel="lr", yscale="log")
    for ax in axes:
        ax.grid(alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    _save(fig, out)
    plt.close(fig)


# ----------------------------------------------------------------------------- grid / scatter
def _load_results(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def plot_grid(results, out, metric="cer"):
    """Heatmap arch x strategy of mean test CER (%) with ± std and n."""
    import numpy as np
    plt = _plt()
    R = _load_results(results)
    archs, strats = list(R["grid"]), R["strategies"]
    M = np.full((len(archs), len(strats)), np.nan)
    txt = [["" for _ in strats] for _ in archs]
    for i, a in enumerate(archs):
        for j, s in enumerate(strats):
            cell = R["grid"][a][s]
            st = cell.get(metric)
            if st:
                M[i, j] = st["mean"] * 100
                txt[i][j] = f"{cell['id']}\n{st['mean'] * 100:.2f}" + (f" ± {st['std'] * 100:.2f}" if st["std"] is not None else "") + f"\nn={st['n']}"
            else:
                txt[i][j] = f"{cell['id']}\n(no result)"
    fig, ax = plt.subplots(figsize=(2.6 * len(strats) + 1.5, 1.6 * len(archs) + 1))
    cmap = plt.get_cmap("viridis_r" if metric == "cer" else "viridis").copy()
    cmap.set_bad("#eeeeee")
    im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, aspect="auto")
    finite = M[np.isfinite(M)]
    mid = (finite.min() + finite.max()) / 2 if finite.size else 0
    for i in range(len(archs)):
        for j in range(len(strats)):
            dark = np.isfinite(M[i, j]) and ((M[i, j] > mid) if metric == "cer" else (M[i, j] < mid))
            ax.text(j, i, txt[i][j], ha="center", va="center", fontsize=9, color="white" if dark else "black")
    ax.set_xticks(range(len(strats)), strats)
    ax.set_yticks(range(len(archs)), [ARCH_LABEL.get(a, a) for a in archs])
    name = {"cer": "test CER %", "exact_acc": "test exact line accuracy %"}.get(metric, metric)
    ax.set_title(f"{name} (mean ± std over seeds)")
    if finite.size:
        fig.colorbar(im, ax=ax, label=name)
    fig.tight_layout()
    _save(fig, out)
    plt.close(fig)


X_KEYS = {"latency": ("lat_b1_ms", "latency, batch 1 (ms, median)"),
          "latency32": ("lat_b32_ms_per_img", "latency, batch 32 (ms / image)"),
          "params": ("params", "parameters (M)"),
          "flops": ("gflops", "GFLOPs per line image")}


def plot_scatter(results, out, x="latency"):
    """RQ4: test CER (mean ± std) vs an efficiency measure, one point per main experiment."""
    plt = _plt()
    R = _load_results(results)
    key, xlabel = X_KEYS[x]
    fig, ax = plt.subplots(figsize=(7, 5))
    seen_s, seen_a, n = set(), set(), 0
    for a, row in R["grid"].items():
        for s, cell in row.items():
            st, eff = cell.get("cer"), cell.get("efficiency") or {}
            if not st or eff.get(key) is None:
                continue
            xv = eff[key] / 1e6 if key == "params" else eff[key]
            ax.errorbar(xv, st["mean"] * 100, yerr=(st["std"] or 0) * 100, fmt=ARCH_MARKER.get(a, "o"),
                        color=STRAT_COLOR.get(s, "gray"), ms=8, capsize=3)
            ax.annotate(cell["id"], (xv, st["mean"] * 100), textcoords="offset points", xytext=(6, 4), fontsize=9)
            seen_s.add(s)
            seen_a.add(a)
            n += 1
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=STRAT_COLOR.get(s, "gray"), marker="o", ls="", label=s) for s in sorted(seen_s)]
    handles += [Line2D([], [], color="black", marker=ARCH_MARKER.get(a, "o"), ls="", mfc="none",
                       label=ARCH_LABEL.get(a, a)) for a in sorted(seen_a)]
    if handles:
        ax.legend(handles=handles, fontsize=8)
    dev = {(c.get("efficiency") or {}).get("device") for r in R["grid"].values() for c in r.values()} - {None}
    ax.set(xlabel=xlabel + (f" [{'/'.join(sorted(dev))}]" if dev else ""), ylabel="test CER % (mean ± std)",
           title="Accuracy vs efficiency (RQ4)")
    ax.grid(alpha=0.3)
    if not n:
        ax.text(0.5, 0.5, "no experiments with both test results and a benchmark", ha="center",
                transform=ax.transAxes)
    fig.tight_layout()
    _save(fig, out)
    plt.close(fig)


# ----------------------------------------------------------------------------- error report
def read_predictions(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        next(f)
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 4:
                rows.append({"idx": int(p[0]), "gt": p[1], "pred": p[2], "cer": float(p[3])})
    return rows


def diff_html(gt, pred, unit="grapheme"):
    """Grapheme-aligned diff: deletions (missing in pred) red, insertions green, substitutions both."""
    from khmer_data.preprocessing import tokenize
    a, b = tokenize(gt, unit), tokenize(pred, unit)
    g_out, p_out = [], []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        ga, pb = html.escape("".join(a[i1:i2])), html.escape("".join(b[j1:j2]))
        if op == "equal":
            g_out.append(ga)
            p_out.append(pb)
        else:
            if ga:
                g_out.append(f'<span class="del">{ga}</span>')
            if pb:
                p_out.append(f'<span class="ins">{pb}</span>')
    return "".join(g_out), "".join(p_out)


def _img_b64(img, max_w=900):
    img = img.convert("RGB")
    if img.width > max_w:
        img = img.resize((max_w, max(1, round(img.height * max_w / img.width))))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


CSS = """
body{font-family:system-ui,sans-serif;margin:24px;max-width:1100px}
.km{font-family:"Khmer OS Siemreap","Khmer OS","Noto Sans Khmer","Noto Serif Khmer","Leelawadee UI","Khmer UI",sans-serif;font-size:20px;line-height:1.9}
table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #ddd;padding:8px;vertical-align:top;text-align:left}
.del{background:#f8c4c4}.ins{background:#c4ecc4}.meta{color:#666;font-size:12px}img{max-width:100%;border:1px solid #eee}
.sum td{border:none;padding:2px 12px 2px 0}
"""


def error_report(exp, out, n=30, split="test", order="worst", hf_path=None, seed=0):
    from evaluation.aggregate_results import load_yaml
    pred_path = os.path.join(exp, f"{split}_predictions.tsv")
    if not os.path.isfile(pred_path):
        raise SystemExit(f"{pred_path} missing: run scripts/evaluate.py --exp {exp} --split {split} first")
    rows = read_predictions(pred_path)
    if order == "worst":
        sel = sorted(rows, key=lambda r: -r["cer"])[:n]
    elif order == "best":
        sel = sorted(rows, key=lambda r: r["cer"])[:n]
    else:
        sel = random.Random(seed).sample(rows, min(n, len(rows)))
    cfg = load_yaml(os.path.join(exp, "config.yaml"))
    unit = (cfg.get("data") or {}).get("unit", "grapheme")
    images = {}
    try:
        from khmer_data.line_sources import load_lines
        d = cfg["data"]
        ds = load_lines({k: v for k, v in d.items() if k != "lines"} | {"hf_path": hf_path} if hf_path else d,
                        verbose=False)[split]
        images = {r["idx"]: ds[r["idx"]]["image"] for r in sel}
    except Exception as e:                          # report still useful without images
        print(f"warning: images unavailable ({e!r})")
    res = {}
    rp = os.path.join(exp, f"{split}_results.json")
    if os.path.isfile(rp):
        with open(rp, encoding="utf-8") as f:
            res = json.load(f)
    cers = sorted(r["cer"] for r in rows)
    summary = {"run": exp.replace("\\", "/"), "split": split, "samples": len(rows),
               "corpus CER": f"{res['cer'] * 100:.2f}%" if "cer" in res else "-",
               "exact": f"{res['exact_acc'] * 100:.2f}%" if "exact_acc" in res else "-",
               "median line CER": f"{cers[len(cers) // 2] * 100:.1f}%" if cers else "-",
               "lines with CER 0": sum(c == 0 for c in cers),
               "OOV CER floor": f"{res['oov_cer_lower_bound'] * 100:.2f}%" if "oov_cer_lower_bound" in res else "-",
               "checkpoint": f"{res.get('ckpt', '-')} (epoch {res.get('ckpt_epoch', '-')})",
               "shown": f"{len(sel)} ({order})"}
    H = ["<!DOCTYPE html><html lang='km'><head><meta charset='utf-8'>",
         f"<title>Errors: {html.escape(summary['run'])}</title><style>{CSS}</style></head><body>",
         f"<h2>Recognition errors: {html.escape(summary['run'])}</h2><table class='sum'>"]
    H += [f"<tr><td>{html.escape(k)}</td><td>{html.escape(str(v))}</td></tr>" for k, v in summary.items()]
    H += ["</table><p class='meta'>Red = in ground truth but missing/wrong in prediction, green = predicted "
          "but not in ground truth (grapheme alignment).</p><table><tr><th>#</th><th>image / text</th></tr>"]
    for r in sel:
        g, p = diff_html(r["gt"], r["pred"], unit)
        img = images.get(r["idx"])
        tag = f"<img src='data:image/png;base64,{_img_b64(img)}'>" if img is not None else "<i>(no image)</i>"
        H.append(f"<tr><td>{r['idx']}<div class='meta'>CER {r['cer'] * 100:.1f}%</div></td><td>{tag}"
                 f"<div class='km'><b class='meta'>GT </b>{g}</div><div class='km'><b class='meta'>PR </b>{p}</div></td></tr>")
    H.append("</table></body></html>")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(H))
    print(f"wrote {out} ({len(sel)} samples)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("curves", help="val CER / loss / lr vs epoch from log.jsonl")
    c.add_argument("--runs", nargs="+", required=True)
    c.add_argument("--labels", nargs="*")
    c.add_argument("--title")
    c.add_argument("--out", default="reports/curves.png")
    g = sub.add_parser("grid", help="arch x strategy heatmap from reports/results.json")
    g.add_argument("--results", default="reports/results.json")
    g.add_argument("--metric", default="cer", choices=["cer", "exact_acc"])
    g.add_argument("--out", default="reports/grid.png")
    s = sub.add_parser("scatter", help="test CER vs latency / params / FLOPs (RQ4)")
    s.add_argument("--results", default="reports/results.json")
    s.add_argument("--x", default="latency", choices=list(X_KEYS))
    s.add_argument("--out", default="reports/cer_vs_latency.png")
    e = sub.add_parser("errors", help="HTML report of per-sample errors (image + gt + pred)")
    e.add_argument("--exp", required=True)
    e.add_argument("--n", type=int, default=30)
    e.add_argument("--split", default="test")
    e.add_argument("--order", default="worst", choices=["worst", "random", "best"])
    e.add_argument("--hf-path")
    e.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "curves":
        plot_curves(a.runs, a.out, a.labels, a.title)
    elif a.cmd == "grid":
        plot_grid(a.results, a.out, a.metric)
    elif a.cmd == "scatter":
        plot_scatter(a.results, a.out, a.x)
    else:
        name = run_label(a.exp).replace("/", "_")
        error_report(a.exp, a.out or f"reports/errors_{name}.html", a.n, a.split, a.order, a.hf_path)


if __name__ == "__main__":
    main()
