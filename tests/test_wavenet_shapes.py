import glob
import os
import sys
import tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch
import torch.nn.functional as F
import yaml

from models.convolution_blocks import DilatedGlobalConv, GatedLocalConv, receptive_field
from models.factory import build_model, load_encoder, save_encoder
from models.svtr import SVTRRecognizer, svtr_tiny
from models.wavenet_svtr import build_wavenet_svtr, width_receptive_field

DEFAULT = {"arch": "wavenet_svtr", "variant": "tiny", "drop_path_rate": 0.1,
           "wavenet": {"local": "gated", "global": "dilated", "dilations": [1, 2, 4, 8],
                       "global_dims": "1d", "gated": True, "groups": "dw", "kernel": 3}}


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def load_cfg(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_receptive_fields():
    assert receptive_field([1, 2, 4, 8]) == 31
    assert receptive_field([1, 2, 3, 5]) == 23
    assert receptive_field([1, 2, 1, 2]) == 13
    assert receptive_field([1, 1, 1, 1]) == 9
    # empirical check: gradient footprint of one output token of a single global mixer
    for dil, rf in [([1, 2, 4, 8], 31), ([1, 2, 3, 5], 23), ([1, 2, 1, 2], 13)]:
        m = DilatedGlobalConv(8, (1, 64), dil).eval()
        x = torch.randn(1, 64, 8, requires_grad=True)
        m(x)[0, 32].sum().backward()
        nz = (x.grad[0].abs().sum(-1) > 0).nonzero().flatten()
        assert nz.max() - nz.min() + 1 == rf, (dil, nz.min(), nz.max())
    h, w = 48, 1100                                   # the configs' input size: T = w // 4 = 275
    for dil, tok in [([1, 2, 4, 8], 197), ([1, 2, 3, 5], 149), ([1, 2, 1, 2], 89)]:
        m = build_wavenet_svtr(dict(DEFAULT, wavenet=dict(DEFAULT["wavenet"], dilations=dil)),
                               (h, w), 10)
        rf_tok, rf_px = width_receptive_field(m.encoder)
        print(f"dilations {dil}: per-block RF {receptive_field(dil)} tokens, "
              f"whole-model width RF {rf_tok} tokens / {rf_px} px "
              f"(= {rf_tok / (w // 4):.0%} of T={w // 4} at {h}x{w})")
        assert rf_tok == tok
        assert rf_px == 7 + 4 * (tok - 1)


def test_1d_mixes_width_only():
    m = DilatedGlobalConv(8, (3, 40), [1, 2], dims="1d").eval()
    x = torch.randn(1, 3 * 40, 8, requires_grad=True)
    m(x)[0, 1 * 40 + 20].sum().backward()          # row 1, col 20
    g = x.grad[0].abs().sum(-1).reshape(3, 40)
    assert g[0].sum() == 0 and g[2].sum() == 0 and g[1].sum() > 0
    m2 = DilatedGlobalConv(8, (3, 40), [1, 2], dims="2d").eval()
    x.grad = None
    m2(x)[0, 1 * 40 + 20].sum().backward()
    assert (x.grad[0].abs().sum(-1).reshape(3, 40).sum(1) > 0).all()


def test_shapes_and_params():
    m = build_wavenet_svtr(DEFAULT, (48, 800), 120).eval()
    out = m(torch.randn(2, 3, 48, 800))
    assert out.shape == (2, 200, 120), out.shape
    assert m.encoder.stage_hw == [(12, 200), (6, 200), (3, 200)]
    assert m.encoder.pos_hw == (12, 200)
    assert m.encoder.pos_embed.shape == (1, 12 * 200, 64)
    assert m.encoder(torch.randn(1, 3, 48, 800)).shape == (1, 200, m.encoder.out_dim)
    a1 = SVTRRecognizer(svtr_tiny(img_size=(48, 800)), num_classes=120)
    print(f"params @48x800, V=120: A2 WaveNet-SVTR {n_params(m) / 1e6:.3f}M "
          f"(encoder {n_params(m.encoder) / 1e6:.3f}M) | A1 SVTR-T {n_params(a1) / 1e6:.3f}M "
          f"(encoder {n_params(a1.encoder) / 1e6:.3f}M)")
    m2 = build_wavenet_svtr(DEFAULT, (32, 400), 120).eval()
    assert m2(torch.randn(1, 3, 32, 400)).shape == (1, 100, 120)


def test_ablation_configs_build_and_run():
    paths = [os.path.join(ROOT, "configs", "A2", "train.yaml")] + \
        sorted(glob.glob(os.path.join(ROOT, "configs", "ablations", "**", "arch_*.yaml"), recursive=True))
    assert len(paths) >= 10, paths
    for p in paths:
        cfg = load_cfg(p)
        assert cfg["model"]["arch"] == "wavenet_svtr"
        # small width keeps local-attention masks cheap on CPU; T = W/4 still checked
        m = build_model(cfg, 50, img_size=(48, 160), load_pretrained=False).eval()
        out = m(torch.randn(1, 3, 48, 160))
        assert out.shape == (1, 40, 50), (p, out.shape)
        full = build_model(cfg, 120, load_pretrained=False)
        print(f"{os.path.basename(p):36s} params @48x800 {n_params(full) / 1e6:.3f}M "
              f"width RF {width_receptive_field(full.encoder)[0]}")


def test_backward_ctc():
    torch.manual_seed(0)
    m = build_wavenet_svtr(DEFAULT, (48, 400), 30).train()
    x = torch.randn(2, 3, 48, 400)
    logits = m(x)                                     # (B, T, V)
    T = logits.shape[1]
    tgt = torch.randint(1, 30, (2, 12))
    loss = F.ctc_loss(logits.log_softmax(-1).transpose(0, 1), tgt,
                      torch.full((2,), T, dtype=torch.long), torch.full((2,), 12, dtype=torch.long),
                      blank=0, zero_infinity=True)
    loss.backward()
    assert torch.isfinite(loss)
    assert m.encoder.pos_embed.grad is not None
    for name, p in m.named_parameters():
        assert p.grad is not None, name
    opt = torch.optim.AdamW(m.parameters(), lr=5e-4)
    opt.step()
    print(f"ctc loss on random batch: {loss.item():.3f}")


def test_load_encoder_roundtrip():
    cfg = {"data": {"img_h": 48, "img_w": 800}, "model": dict(DEFAULT)}
    src = build_model(cfg, 2, img_size=(48, 200), load_pretrained=False).encoder
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "enc.pt")
        save_encoder(src, path, cfg, (48, 200))
        dst = build_model(cfg, 120, load_pretrained=False)   # 48x800 -> pos grid (12, 200)
        load_encoder(dst.encoder, path, verbose=False)
    assert dst.encoder.pos_embed.shape == (1, 12 * 200, 64)
    sd_src, sd_dst = src.state_dict(), dst.encoder.state_dict()
    for k in sd_src:
        if k != "pos_embed":
            assert torch.equal(sd_src[k], sd_dst[k]), k
    # bicubic resize of a ~N(0, 0.02) grid keeps its mean
    g = sd_src["pos_embed"].reshape(12, 50, 64)
    gd = sd_dst["pos_embed"].reshape(12, 200, 64)
    assert torch.allclose(g.mean(), gd.mean(), atol=1e-2)
    assert dst(torch.randn(1, 3, 48, 800)).shape == (1, 200, 120)


if __name__ == "__main__":
    test_receptive_fields()
    test_1d_mixes_width_only()
    test_shapes_and_params()
    test_backward_ctc()
    test_load_encoder_roundtrip()
    test_ablation_configs_build_and_run()
    print("ok")
