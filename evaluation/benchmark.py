"""Efficiency benchmark for recognition models (RQ4).

    python -m evaluation.benchmark --exp experiments/A1/svtr_tiny_aug_s42 [more runs] --device cuda
    python -m evaluation.benchmark --config configs/A1/train.yaml configs/A2/train.yaml --device cpu

Measures, for one fixed input size (the run's data.img_h x data.img_w; the reference size is 48x1100,
the SVTR models' input, and a warning is printed for other sizes, which are still timed as given):
    params           total, encoder only, CTC head
    flops / macs     one forward pass, batch 1, torch.utils.flop_counter.FlopCounterMode
                     (counts matmul / conv / bmm / attention; norms, activations and softmax are not
                     counted, which is the usual convention). macs = flops / 2.
    latency          per batch size: warmup, then N timed forward passes under torch.no_grad,
                     median / p90 / mean in ms per batch and ms per image (cuda.synchronize on GPU)
    peak memory      CUDA: torch.cuda.max_memory_allocated during a forward pass (total and above
                     the resident weights). CPU: not measured (tracemalloc does not see PyTorch's
                     allocator), reported as null.
    checkpoint size  best.pt on disk (includes optimizer state) and fp32 weights only

--exp writes <exp>/benchmark_<device>.json; --config (random weights, no checkpoint, so A1 vs A2
can be compared before training) writes reports/benchmark/<config id>_<device>.json.
Compare models only on the same device, same thread count and same input.
"""
import argparse
import io
import json
import os
import platform
import statistics
import time

import torch
import yaml

REF_SIZE = (48, 1100)


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def count_flops(model, x):
    from torch.utils.flop_counter import FlopCounterMode
    with torch.no_grad():
        fc = FlopCounterMode(display=False)
        with fc:
            model(x)
    return int(fc.get_total_flops())


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def time_forward(model, x, warmup=10, runs=50):
    dev = x.device
    for _ in range(warmup):
        model(x)
    _sync(dev)
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model(x)
        _sync(dev)
        ts.append((time.perf_counter() - t0) * 1000)
    ts.sort()
    p90 = ts[min(len(ts) - 1, int(round(0.9 * (len(ts) - 1))))]
    bs = x.size(0)
    med = statistics.median(ts)
    return {"batch_size": bs, "runs": runs, "warmup": warmup,
            "median_ms": med, "p90_ms": p90, "mean_ms": statistics.fmean(ts), "min_ms": ts[0],
            "median_ms_per_image": med / bs, "p90_ms_per_image": p90 / bs,
            "images_per_sec": 1000 * bs / med}


@torch.no_grad()
def peak_memory(model, x):
    if x.device.type != "cuda":
        return {"peak_mb": None, "activation_peak_mb": None,
                "note": "not measured on CPU (tracemalloc does not track PyTorch allocations)"}
    torch.cuda.empty_cache()
    _sync(x.device)
    base = torch.cuda.memory_allocated(x.device)
    torch.cuda.reset_peak_memory_stats(x.device)
    model(x)
    _sync(x.device)
    peak = torch.cuda.max_memory_allocated(x.device)
    return {"peak_mb": peak / 2**20, "activation_peak_mb": (peak - base) / 2**20}


def weights_mb(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 2**20


def hardware(device):
    info = {"device": str(device), "torch": torch.__version__, "python": platform.python_version(),
            "platform": platform.platform(), "cpu": platform.processor() or platform.machine(),
            "threads": torch.get_num_threads()}
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
        info["cuda"] = torch.version.cuda
    return info


def benchmark_model(model, img_size, device, batch_sizes=(1, 32), warmup=10, runs=50):
    device = torch.device(device)
    model = model.to(device).eval()
    h, w = img_size
    if tuple(img_size) != REF_SIZE:
        print(f"warning: input {h}x{w} differs from the reference {REF_SIZE[0]}x{REF_SIZE[1]}; "
              "results are not comparable with the main experiments")
    enc = getattr(model, "encoder", None)
    res = {"input": [1, 3, h, w], "params": count_params(model),
           "encoder_params": count_params(enc) if enc is not None else None}
    res["head_params"] = res["params"] - (res["encoder_params"] or 0)
    x1 = torch.randn(1, 3, h, w, device=device)
    try:
        res["flops"] = count_flops(model, x1)
        res["macs"] = res["flops"] // 2
        res["gflops"] = res["flops"] / 1e9
        if enc is not None:
            res["encoder_flops"] = count_flops(enc, x1)
    except Exception as e:                            # FlopCounterMode missing an op
        res["flops"] = res["macs"] = res["gflops"] = None
        res["flops_error"] = repr(e)
    res["latency"] = {}
    res["memory"] = {}
    for bs in batch_sizes:
        x = torch.randn(bs, 3, h, w, device=device)
        res["latency"][f"b{bs}"] = time_forward(model, x, warmup, runs)
        res["memory"][f"b{bs}"] = peak_memory(model, x)
    res["weights_mb_fp32"] = weights_mb(model)
    res["hardware"] = hardware(device)
    res["date"] = time.strftime("%Y-%m-%d %H:%M:%S")
    return res


def _cfg_id(path):
    p = os.path.normpath(path).replace("\\", "/").split("/")
    if "configs" in p:
        p = p[p.index("configs") + 1:]
    return "_".join(p)[: -len(".yaml")] if p[-1].endswith(".yaml") else "_".join(p)


def run_exp(exp, device, args):
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "evaluate_script", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "evaluate.py"))
    mod = importlib.util.module_from_spec(spec)              # loaded by path: `evaluate` is also a pip package
    spec.loader.exec_module(mod)
    load_run = mod.load_run
    ck_path = os.path.join(exp, args.ckpt)
    has_ck = os.path.isfile(ck_path)
    if not has_ck:
        print(f"note: {ck_path} missing, benchmarking random weights")
    model, vocab, cfg, _ = load_run(exp, args.ckpt, "cpu", with_weights=has_ck)
    res = benchmark_model(model, (cfg["data"]["img_h"], cfg["data"]["img_w"]), device,
                          args.batch_size, args.warmup, args.runs)
    res.update(source="exp", exp=exp.replace("\\", "/"), arch=cfg["model"].get("arch", "svtr"),
               vocab_size=len(vocab), ckpt=args.ckpt if has_ck else None,
               ckpt_mb=os.path.getsize(ck_path) / 2**20 if has_ck else None)
    out = os.path.join(exp, f"benchmark_{device.type}.json")
    return res, out


def run_config(path, device, args):
    from models.factory import build_model
    cfg = yaml.safe_load(open(path, encoding="utf-8"))
    vocab_size = args.vocab_size
    vp = os.path.join(cfg.get("out_dir", ""), cfg.get("name", ""), "vocab.json")
    if vocab_size is None and os.path.isfile(vp):
        vocab_size = 1 + len(json.load(open(vp, encoding="utf-8"))["units"])
    vocab_size = vocab_size or 1431                    # khmer_lines_v1: 1,430 train graphemes + blank
    model = build_model(cfg, vocab_size, load_pretrained=False)
    res = benchmark_model(model, (cfg["data"]["img_h"], cfg["data"]["img_w"]), device,
                          args.batch_size, args.warmup, args.runs)
    res.update(source="config", config=path.replace("\\", "/"), arch=cfg["model"].get("arch", "svtr"),
               vocab_size=vocab_size, ckpt=None, ckpt_mb=None)
    out = os.path.join(args.out_dir, f"{_cfg_id(path)}_{device.type}.json")
    return res, out


def summary(res):
    lat = res["latency"]
    parts = [f"params {res['params'] / 1e6:.2f}M (enc {(res['encoder_params'] or 0) / 1e6:.2f}M)"]
    if res.get("gflops") is not None:
        parts.append(f"{res['gflops']:.2f} GFLOPs")
    for k, v in lat.items():
        parts.append(f"{k}: {v['median_ms']:.1f} ms (p90 {v['p90_ms']:.1f}) = {v['median_ms_per_image']:.2f} ms/img")
    for k, v in res["memory"].items():
        if v.get("peak_mb") is not None:
            parts.append(f"{k} peak {v['peak_mb']:.0f} MB")
    if res.get("ckpt_mb"):
        parts.append(f"ckpt {res['ckpt_mb']:.1f} MB")
    parts.append(f"weights {res['weights_mb_fp32']:.1f} MB")
    return " | ".join(parts)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", nargs="*", default=[], help="run dirs (config.yaml, vocab.json, best.pt)")
    ap.add_argument("--config", nargs="*", default=[], help="train configs (random weights)")
    ap.add_argument("--device", default="cpu", help="cpu | cuda")
    ap.add_argument("--batch-size", type=int, nargs="+", default=[1, 32])
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--threads", type=int, default=None, help="torch.set_num_threads (CPU); recorded")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--vocab-size", type=int, default=None, help="--config only (default: run vocab or 1431)")
    ap.add_argument("--out-dir", default="reports/benchmark", help="--config only")
    a = ap.parse_args(argv)
    if not a.exp and not a.config:
        ap.error("give --exp and/or --config")
    device = torch.device(a.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        ap.error("CUDA not available")
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    results = []
    jobs = [(run_exp, e) for e in a.exp] + [(run_config, c) for c in a.config]
    for fn, src in jobs:
        res, out = fn(src, device, a)
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
        print(f"{src} [{device}]: {summary(res)}\n  wrote {out}")
        results.append(res)
    return results


if __name__ == "__main__":
    main()
