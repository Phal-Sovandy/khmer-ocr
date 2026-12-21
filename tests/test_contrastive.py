"""Phase 3 contrastive pretraining: loss, model, loop, and encoder transfer to CTC fine-tuning.

    python -m pytest tests/test_contrastive.py -q        (or: python tests/test_contrastive.py)
"""
import math
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.utils.data import Dataset

from losses.contrastive_loss import contrastive_stats, nt_xent
from models.contrastive_encoder import ContrastiveModel
from models.factory import _resize_pos_embed, build_encoder, build_model
from training.pretrain import run_pretraining

MODEL_A1 = {"arch": "svtr", "variant": "tiny", "drop_path_rate": 0.1}


# ----------------------------------------------------------------------------- loss
def _reference(z1, z2, ids, t, mode):
    """Naive per-anchor loop, written straight from the definitions."""
    z = torch.nn.functional.normalize(torch.cat([z1, z2]).double(), dim=1)
    n = z1.size(0)
    ids2 = list(ids) * 2
    tot = 0.0
    for i in range(2 * n):
        p = (i + n) % (2 * n)
        s = [(z[i] @ z[a]).item() / t for a in range(2 * n)]
        if mode == "positive":
            others = [a for a in range(2 * n) if a != i]
            lse = math.log(sum(math.exp(s[a]) for a in others))
            pos = [a for a in others if ids2[a] == ids2[i]]
            tot += sum(lse - s[a] for a in pos) / len(pos)
        else:
            den = [a for a in range(2 * n) if a != i and
                   (mode == "none" or a == p or ids2[a] != ids2[i])]
            tot += math.log(sum(math.exp(s[a]) for a in den)) - s[p]
    return tot / (2 * n)


def test_matches_reference():
    torch.manual_seed(0)
    z1, z2 = torch.randn(6, 16), torch.randn(6, 16)
    ids = torch.tensor([0, 1, 0, 2, 1, 3])
    for mode in ("mask", "positive", "none"):
        for t in (0.07, 0.5):
            got = nt_xent(z1, z2, ids, t, mode).item()
            assert abs(got - _reference(z1, z2, ids.tolist(), t, mode)) < 1e-4, (mode, t)


def test_identical_views_low_loss():
    n, t = 8, 0.1
    z = torch.eye(n, 32)                            # orthogonal samples, identical views
    loss = nt_xent(z, z.clone(), temperature=t).item()
    expected = math.log(1 + (2 * n - 2) * math.exp(-1 / t))
    assert loss < 0.01 and abs(loss - expected) < 1e-5
    rand = nt_xent(z, torch.randn(n, 32), temperature=t).item()
    assert rand > 1.0
    s = contrastive_stats(z, z.clone())
    assert s["top1"] == 1.0 and abs(s["pos_sim"] - 1) < 1e-6 and s["align"] < 1e-9


def test_distinct_ids_all_modes_equal_simclr():
    torch.manual_seed(1)
    z1, z2 = torch.randn(5, 8), torch.randn(5, 8)
    base = nt_xent(z1, z2, None)
    for mode in ("mask", "positive", "none"):
        assert torch.allclose(nt_xent(z1, z2, torch.arange(5) * 7, same_id=mode), base, atol=1e-6)


def test_same_id_masking():
    """Samples 0 and 1 are the same text (duplicates), embedded identically. As negatives
    ('none') they inflate the loss; masked, the loss is as if they were not in the batch."""
    ids = torch.tensor([0, 0, 1, 2])
    z = torch.nn.functional.one_hot(ids, 8).float()
    t = 0.1
    masked = nt_xent(z, z.clone(), ids, t, "mask").item()
    plain = nt_xent(z, z.clone(), ids, t, "none").item()
    supcon = nt_xent(z, z.clone(), ids, t, "positive").item()
    assert masked < 0.01                             # nothing left to push apart
    assert plain > 0.4                               # duplicates (sim 1) sit in the denominator
    # SupCon: anchors of the duplicate group have 3 equally similar positives -> floor log(3)
    e = math.exp(1 / t)
    exp_sup = (4 * (math.log(3 * e + 4) - 1 / t) + 4 * (math.log(e + 6) - 1 / t)) / 8
    assert abs(supcon - exp_sup) < 1e-4


def test_stable_low_precision_and_small_temperature():
    z1 = (torch.randn(16, 32) * 50).half()
    z2 = (torch.randn(16, 32) * 50).half().requires_grad_()
    loss = nt_xent(z1, z2, torch.randint(0, 4, (16,)), temperature=0.01)
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(z2.grad).all()


# ----------------------------------------------------------------------------- model
def _cfg(tmp, img_w=96, epochs=1, **pre):
    return {"name": "pre", "seed": 0, "out_dir": tmp,
            "data": {"img_h": 48, "img_w": img_w},
            "model": dict(MODEL_A1),
            "pretrain": {"temperature": 0.1, "same_id": "mask", "proj_dim": 32, "proj_hidden": 64,
                         "pool": "mean", **pre},
            "train": {"epochs": epochs, "batch_size": 4, "lr": 1e-3, "weight_decay": 0.05,
                      "warmup_epochs": 1, "min_lr": 1e-6, "grad_clip": 5.0, "num_workers": 0,
                      "amp": True, "max_steps_per_epoch": 2},
            "monitor": {"n": 6, "every": 1, "batch_size": 3}}


def test_contrastive_model_shapes():
    cfg = _cfg("unused")
    for w in (96, 800):
        enc = build_encoder(cfg, (48, w))
        for pool in ("mean", "meanmax"):
            m = ContrastiveModel(enc, proj_dim=128, hidden=256, pool=pool)
            x = torch.randn(2, 3, 48, w)
            assert m(x).shape == (2, 128)
            assert m.features(x).shape == (2, enc.out_dim * (2 if pool == "meanmax" else 1))


class FakePairs(Dataset):
    """In-memory stand-in for the contrastive datasets: (view1, view2, id), with duplicates."""
    def __init__(self, n=10, h=48, w=96):
        g = torch.Generator().manual_seed(0)
        self.base = torch.rand(n, 3, h, w, generator=g) * 2 - 1
        self.ids = [i // 2 for i in range(n)]       # pairs of duplicates

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        x = self.base[i]
        return x + 0.05 * torch.randn_like(x), x + 0.05 * torch.randn_like(x), self.ids[i]


# ----------------------------------------------------------------------------- loop + transfer
def test_pretrain_resume_and_transfer():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _cfg(tmp, tensor_aug={"erase_p": 0.5})
        out = run_pretraining(cfg, FakePairs(), device=torch.device("cpu"))
        for f in ("encoder.pt", "encoder_best.pt", "last.pt", "log.jsonl", "config.yaml"):
            assert os.path.exists(os.path.join(out, f)), f
        with open(os.path.join(out, "log.jsonl")) as fh:
            rec = [l for l in fh if l.strip()]
        assert len(rec) == 1 and '"mon_top1_h"' in rec[0]

        cfg2 = _cfg(tmp, epochs=2, tensor_aug={"erase_p": 0.5})
        run_pretraining(cfg2, FakePairs(), resume=os.path.join(out, "last.pt"), device=torch.device("cpu"))
        ck = torch.load(os.path.join(out, "last.pt"), map_location="cpu")
        assert ck["epoch"] == 2 and ck["step"] == 4

        enc_ck = torch.load(os.path.join(out, "encoder.pt"), map_location="cpu")
        assert enc_ck["img_size"] == [48, 96] and enc_ck["arch"] == "svtr"

        # fine-tune model at 48x800 initialised from the 48x96 encoder
        ft_cfg = {"data": {"img_h": 48, "img_w": 800},
                  "model": dict(MODEL_A1, init_from=os.path.join(out, "encoder.pt"))}
        model = build_model(ft_cfg, 50).eval()
        sd = enc_ck["encoder"]
        exp_pe = _resize_pos_embed(sd["pos_embed"], (12, 24), (12, 200))
        assert torch.allclose(model.encoder.pos_embed.data, exp_pe, atol=1e-6)
        k = "patch_embed.proj.0.weight"
        assert torch.equal(model.encoder.state_dict()[k], sd[k])
        with torch.no_grad():
            assert model(torch.randn(2, 3, 48, 800)).shape == (2, 200, 50)

        # B then C: line pretraining initialised from the char encoder
        cfg_line = _cfg(tmp, img_w=800, init_from=os.path.join(out, "encoder.pt"))
        cfg_line["name"], cfg_line["monitor"]["n"] = "line", 0
        cfg_line["train"]["max_steps_per_epoch"] = 1
        out_line = run_pretraining(cfg_line, FakePairs(n=4, w=800), device=torch.device("cpu"))
        assert torch.load(os.path.join(out_line, "encoder.pt"), map_location="cpu")["img_size"] == [48, 800]


def test_wavenet_encoder_transfer():
    try:
        import models.wavenet_svtr  # noqa: F401
    except ImportError:
        print("skip: models/wavenet_svtr.py not available")
        return
    from models.factory import load_encoder, save_encoder
    cfg = {"data": {"img_h": 48, "img_w": 96},
           "model": {"arch": "wavenet_svtr", "variant": "tiny", "drop_path_rate": 0.1,
                     "wavenet": {"local": "gated", "global": "dilated", "dilations": [1, 2, 4, 8],
                                 "global_dims": "1d", "gated": True, "groups": "dw", "kernel": 3}}}
    enc = build_encoder(cfg, (48, 96))
    m = ContrastiveModel(enc, proj_dim=32, hidden=64)
    assert m(torch.randn(2, 3, 48, 96)).shape == (2, 32)
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "enc.pt")
        save_encoder(enc, p, cfg, (48, 96))
        big = build_encoder(cfg, (48, 800))
        load_encoder(big, p)
        with torch.no_grad():
            assert big.eval()(torch.randn(1, 3, 48, 800)).shape == (1, 200, big.out_dim)


def test_textline_refuses_heldout_split():
    from training.pretrain_textline import build_dataset
    cfg = {"data": {"img_h": 48, "img_w": 800,
                    "sources": [{"hf_path": "data/built/khmer_lines_v1/splits", "split": "val"}]}}
    try:
        build_dataset(cfg)
    except ValueError as e:
        assert "held-out" in str(e)
    else:
        raise AssertionError("val split was accepted for pretraining")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
