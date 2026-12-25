"""WaveNet-SVTR (A2, proposal section 5.2): SVTR-T with convolutional token mixers.

Everything except the two mixers is SVTR-T (models/svtr.py, A1): progressive overlapping patch
embedding, learned pos_embed, 3 stages with dims (64,128,256), depths (3,6,3), [L]6[G]6 mixer
placement, post-norm blocks x = LN(x + DropPath(mixer(x))); x = LN(x + DropPath(MLP(x))), MLP ratio
4, linear drop-path schedule, (2,1)-stride merging between stages (height 12 -> 6 -> 3 at 48 px, width
kept), height averaging, Linear->192 + Hardswish, CTC head. T = img_w // 4. Only the mixer changes
(one-change-at-a-time control rule), and local / global mixers are swappable independently.

Config schema (cfg["model"]):

    model:
      arch: wavenet_svtr
      variant: tiny                # tiny | small (stage dims/depths/heads from models/svtr.py)
      drop_path_rate: 0.1
      wavenet:
        local: gated               # gated   : depthwise kxk conv, tanh*sigmoid gate (WaveNet)
                                   # plain   : same conv, GELU (non-gated)
                                   # grouped : grouped kxk conv (groups = `groups` if int, else 8), GELU
                                   # attn    : SVTR local window attention (7x11), as in A1
                                   # none    : no local mixing (block = norm + MLP only)
        global: dilated            # dilated : WaveNet dilated conv stack (non-causal)
                                   # attn    : SVTR global self-attention, as in A1
                                   # none    : no global mixing
        dilations: [1, 2, 4, 8]    # per global mixer; [1,1,1,1] = standard (undilated) conv
        global_dims: 1d            # 1d: kernel 1xk, dilated along width only (rows = 1D sequences)
                                   # 2d: kernel kxk, dilated along width, dilation 1 along height
        gated: true                # activation of the dilated global stack (tanh*sigmoid vs GELU)
        groups: dw                 # dw (depthwise) or an int, for the conv mixers
        kernel: 3

Dilation mapping: every global block contains the FULL dilation stack (e.g. 4 layers 1,2,4,8 with
WaveNet residual + skip connections, see models/convolution_blocks.DilatedGlobalConv), rather than
cycling one dilation per block. Reasons: (1) each global block is then a self-contained multi-scale
mixer with RF 31 tokens, so it is "global" in the WaveNet sense on its own and ablations that move or
remove a single block do not break the schedule; (2) with 6 global blocks the whole model reaches
197 tokens of width context, far more than cycling would give (1 + 2*(1+2+4+8+1+2) = 37 tokens of
dilated context); (3) parameters match attention: L=4 layers cost 4*C^2 pointwise weights, the same
as qkv + proj.

Unlike global attention, this receptive field is bounded: it does NOT span the whole line at the
configs' input width (see below), so a frame only sees +-98 tokens (+-392 px) around itself.

Receptive field along width (tokens at stride 4; independent of the input width, default config):
    [L]6[G]6 over depths (3,6,3): stage 1 = 3 L, stage 2 = 3 L + 3 G, stage 3 = 3 G.
    local 3x3 block: +2 each (6), global [1,2,4,8] block: +30 each (6), merging 3x3: +2 each (2).
    Total = 1 + 6*2 + 6*30 + 2*2 = 197 tokens = 7 + 4*(197-1) = 791 px
    ([1,2,3,5]: 1 + 12 + 6*22 + 4 = 149; [1,2,1,2]: 1 + 12 + 6*12 + 4 = 89)
    Coverage of the CTC sequence T = img_w // 4:
        48x1100 (all configs, T = 275): 197 / 275 = ~72% of the steps, 791 of 1100 px
        48x800  (T = 200):              197 / 200 = ~98%
    See width_receptive_field().

1D vs 2D: stage 1 (12 rows) and the local mixers stay fully 2D (3x3) so subscripts / diacritics
above and below the base line are mixed with the base consonant; height is reduced only by the
existing (2,1) merges. With global_dims=1d the global mixers treat each feature row as a 1D
sequence along width (long-range context is horizontal in a text line); 2d adds 3x3 height context.
"""
from dataclasses import dataclass, field, fields

import torch
import torch.nn as nn

from models.svtr import (CTCHead, DropPath, Merging, Mixer, PatchEmbed, SVTRConfig,
                         svtr_small, svtr_tiny)
from models.convolution_blocks import DilatedGlobalConv, GatedLocalConv

VARIANTS = {"tiny": svtr_tiny, "small": svtr_small}
LOCAL_KINDS = ("gated", "plain", "grouped", "attn", "none")
GLOBAL_KINDS = ("dilated", "attn", "none")


@dataclass
class WaveNetOptions:
    local: str = "gated"
    global_: str = "dilated"
    dilations: list = field(default_factory=lambda: [1, 2, 4, 8])
    global_dims: str = "1d"
    gated: bool = True
    groups: object = "dw"
    kernel: int = 3

    @classmethod
    def from_dict(cls, d):
        d = dict(d or {})
        if "global" in d:
            d["global_"] = d.pop("global")
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown model.wavenet options: {sorted(unknown)}")
        o = cls(**d)
        if o.local not in LOCAL_KINDS:
            raise ValueError(f"wavenet.local must be one of {LOCAL_KINDS}, got {o.local}")
        if o.global_ not in GLOBAL_KINDS:
            raise ValueError(f"wavenet.global must be one of {GLOBAL_KINDS}, got {o.global_}")
        o.dilations = [int(x) for x in o.dilations]
        return o


def build_mixer(kind, dim, heads, hw, window, cfg: SVTRConfig, opt: WaveNetOptions):
    """kind: 'L' or 'G' (position in the [L]6[G]6 schedule); the module comes from opt."""
    choice = opt.local if kind == "L" else opt.global_
    if choice == "none":
        return None
    if choice == "attn":
        return Mixer(dim, heads, kind, hw, window, cfg.qkv_bias, cfg.attn_drop_rate, cfg.drop_rate)
    if choice == "gated":
        return GatedLocalConv(dim, hw, opt.kernel, opt.groups, gated=True, drop=cfg.drop_rate)
    if choice == "plain":
        return GatedLocalConv(dim, hw, opt.kernel, opt.groups, gated=False, drop=cfg.drop_rate)
    if choice == "grouped":
        g = opt.groups if isinstance(opt.groups, int) else 8
        return GatedLocalConv(dim, hw, opt.kernel, g, gated=False, drop=cfg.drop_rate)
    if choice == "dilated":
        return DilatedGlobalConv(dim, hw, opt.dilations, opt.kernel, opt.global_dims, opt.groups,
                                 opt.gated, cfg.drop_rate, cfg.ln_eps)
    raise ValueError(choice)


class WaveNetBlock(nn.Module):
    """SVTR post-norm block with a pluggable mixer (None = no token mixing)."""
    def __init__(self, dim, mixer, cfg: SVTRConfig, dp):
        super().__init__()
        self.mixer = mixer
        self.norm1 = nn.LayerNorm(dim, eps=cfg.ln_eps)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * cfg.mlp_ratio)), nn.GELU(), nn.Dropout(cfg.drop_rate),
            nn.Linear(int(dim * cfg.mlp_ratio), dim), nn.Dropout(cfg.drop_rate))
        self.norm2 = nn.LayerNorm(dim, eps=cfg.ln_eps)
        self.dp = DropPath(dp)

    def forward(self, x):
        x = self.norm1(x if self.mixer is None else x + self.dp(self.mixer(x)))
        return self.norm2(x + self.dp(self.mlp(x)))


class WaveNetSVTRBackbone(nn.Module):
    """Same interface as SVTRBackbone: forward(img) -> (B, W/4, out_dim); pos_embed, pos_hw,
    stage_hw, out_dim."""
    def __init__(self, cfg: SVTRConfig, opt: WaveNetOptions):
        super().__init__()
        self.cfg, self.opt = cfg, opt
        assert sum(cfg.depth) == len(cfg.mixer)
        self.patch_embed = PatchEmbed(cfg.in_chans, cfg.embed_dim[0])
        H, W = cfg.img_size[0] // 4, cfg.img_size[1] // 4
        self.pos_hw = (H, W)
        self.pos_embed = nn.Parameter(torch.zeros(1, H * W, cfg.embed_dim[0]))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.pos_drop = nn.Dropout(cfg.drop_rate)

        dps = torch.linspace(0, cfg.drop_path_rate, sum(cfg.depth)).tolist()
        self.stages, self.merges, self.stage_hw = nn.ModuleList(), nn.ModuleList(), []
        i = 0
        for s, (d, n, h) in enumerate(zip(cfg.embed_dim, cfg.depth, cfg.num_heads)):
            self.stage_hw.append((H, W))
            self.stages.append(nn.ModuleList([
                WaveNetBlock(d, build_mixer(cfg.mixer[i + j], d, h, (H, W), cfg.local_window[s],
                                            cfg, opt), cfg, dps[i + j])
                for j in range(n)]))
            i += n
            if s < len(cfg.depth) - 1:
                self.merges.append(Merging(d, cfg.embed_dim[s + 1], cfg.ln_eps))
                H = (H - 1) // 2 + 1
        self.comb = nn.Sequential(nn.Linear(cfg.embed_dim[-1], cfg.out_dim),
                                  nn.Hardswish(), nn.Dropout(cfg.last_drop))
        self.out_dim = cfg.out_dim

    def forward(self, img):
        x, hw = self.patch_embed(img)
        x = self.pos_drop(x + self.pos_embed)
        for s, blocks in enumerate(self.stages):
            for blk in blocks:
                x = blk(x)
            if s < len(self.merges):
                x, hw = self.merges[s](x, hw)
        B, N, C = x.shape
        H, W = hw
        x = x.reshape(B, H, W, C).mean(1)
        return self.comb(x)


class WaveNetSVTRRecognizer(nn.Module):
    def __init__(self, cfg: SVTRConfig, opt: WaveNetOptions, num_classes: int):
        super().__init__()
        self.encoder = WaveNetSVTRBackbone(cfg, opt)
        self.head = CTCHead(cfg.out_dim, num_classes)

    def forward(self, img):
        return self.head(self.encoder(img))


def width_receptive_field(encoder):
    """Theoretical receptive field along width of one output frame, in stride-4 tokens and in input
    pixels. Returns (None, None) when any block uses global attention (unbounded)."""
    rf = 1
    for s, blocks in enumerate(encoder.stages):
        for blk in blocks:
            m = blk.mixer
            if m is None:
                continue
            if isinstance(m, Mixer):
                if m.mask is None:
                    return None, None
                rf += encoder.cfg.local_window[s][1] - 1
            else:
                rf += m.width_rf_growth()
        if s < len(encoder.merges):
            rf += 2                                  # 3x3 merging conv
    return rf, 7 + 4 * (rf - 1)                      # patch embed: RF 7 px, stride 4


def build_wavenet_svtr(mcfg, img_size, num_classes):
    """Entry point used by models.factory.build_model for model.arch == 'wavenet_svtr'."""
    cfg = VARIANTS[mcfg.get("variant", "tiny")](img_size=tuple(img_size),
                                                drop_path_rate=mcfg.get("drop_path_rate", 0.1))
    opt = WaveNetOptions.from_dict(mcfg.get("wavenet"))
    return WaveNetSVTRRecognizer(cfg, opt, num_classes)
