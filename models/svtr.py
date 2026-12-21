import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


@dataclass
class SVTRConfig:
    img_size: tuple = (32, 100)          # (H, W). Original SVTR-T; Khmer will override W.
    in_chans: int = 3
    embed_dim: tuple = (64, 128, 256)    # D0, D1, D2
    depth: tuple = (3, 6, 3)
    num_heads: tuple = (2, 4, 8)
    mixer: tuple = ("L",) * 6 + ("G",) * 6   # [L]6[G]6, split across stages by depth
    local_window: tuple = ((7, 11), (7, 11), (7, 11))  # (h, w) per stage
    out_dim: int = 192                   # D3
    mlp_ratio: float = 4.0
    qkv_bias: bool = True
    drop_rate: float = 0.0
    attn_drop_rate: float = 0.0
    drop_path_rate: float = 0.1
    last_drop: float = 0.1
    ln_eps: float = 1e-6


def svtr_tiny(**kw):
    return SVTRConfig(**kw)


def svtr_small(**kw):  # placeholder for later; verify values against paper Table 1
    return SVTRConfig(embed_dim=(96, 192, 256), depth=(3, 6, 6),
                      num_heads=(2, 4, 8), mixer=("L",) * 8 + ("G",) * 7,
                      out_dim=192, **kw)


class DropPath(nn.Module):
    def __init__(self, p=0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if self.p == 0.0 or not self.training:
            return x
        keep = 1 - self.p
        mask = x.new_empty((x.shape[0],) + (1,) * (x.dim() - 1)).bernoulli_(keep)
        return x * mask / keep


class PatchEmbed(nn.Module):
    """Progressive overlapping embedding: 2x (3x3 conv, stride 2, BN, GELU).
    (B,3,H,W) -> (B, H/4 * W/4, D0)"""
    def __init__(self, in_chans, dim):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_chans, dim // 2, 3, 2, 1), nn.BatchNorm2d(dim // 2), nn.GELU(),
            nn.Conv2d(dim // 2, dim, 3, 2, 1), nn.BatchNorm2d(dim), nn.GELU(),
        )

    def forward(self, x):
        x = self.proj(x)                      # (B, D0, H/4, W/4)
        B, C, H, W = x.shape
        return x.flatten(2).transpose(1, 2), (H, W)


def local_mask(H, W, kh, kw):
    """Additive mask (N,N): 0 inside the (kh x kw) neighbourhood, -inf outside."""
    m = torch.full((H * W, H * W), float("-inf"))
    for h in range(H):
        for w in range(W):
            hs, he = max(0, h - kh // 2), min(H, h + kh // 2 + 1)
            ws, we = max(0, w - kw // 2), min(W, w + kw // 2 + 1)
            for hh in range(hs, he):
                m[h * W + w, hh * W + ws: hh * W + we] = 0
    return m


class Mixer(nn.Module):
    """Multi-head self-attention. kind='G' full; kind='L' masked to a local 2D window."""
    def __init__(self, dim, heads, kind, hw, window, qkv_bias, attn_drop, proj_drop):
        super().__init__()
        self.h = heads
        self.scale = (dim // heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        if kind == "L":
            self.register_buffer("mask", local_mask(hw[0], hw[1], *window), persistent=False)
        else:
            self.mask = None

    def forward(self, x):
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        # fused kernel: same softmax(qk^T * scale + mask) v, but never stores the full NxN scores
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=self.mask, scale=self.scale,
                                           dropout_p=self.attn_drop.p if self.training else 0.0)
        x = x.transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(x))


class Block(nn.Module):
    """Post-norm block (as in SVTR): x = LN(x + mix(x)); x = LN(x + mlp(x))."""
    def __init__(self, dim, heads, kind, hw, window, cfg, dp):
        super().__init__()
        self.mixer = Mixer(dim, heads, kind, hw, window, cfg.qkv_bias,
                           cfg.attn_drop_rate, cfg.drop_rate)
        self.norm1 = nn.LayerNorm(dim, eps=cfg.ln_eps)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * cfg.mlp_ratio)), nn.GELU(), nn.Dropout(cfg.drop_rate),
            nn.Linear(int(dim * cfg.mlp_ratio), dim), nn.Dropout(cfg.drop_rate))
        self.norm2 = nn.LayerNorm(dim, eps=cfg.ln_eps)
        self.dp = DropPath(dp)

    def forward(self, x):
        x = self.norm1(x + self.dp(self.mixer(x)))
        return self.norm2(x + self.dp(self.mlp(x)))


class Merging(nn.Module):
    """3x3 conv, stride (2,1): halves height, keeps width, changes dim."""
    def __init__(self, din, dout, eps):
        super().__init__()
        self.conv = nn.Conv2d(din, dout, 3, (2, 1), 1)
        self.norm = nn.LayerNorm(dout, eps=eps)

    def forward(self, x, hw):
        B, N, C = x.shape
        H, W = hw
        x = self.conv(x.transpose(1, 2).reshape(B, C, H, W))
        H, W = x.shape[2:]
        return self.norm(x.flatten(2).transpose(1, 2)), (H, W)


class SVTRBackbone(nn.Module):
    def __init__(self, cfg: SVTRConfig):
        super().__init__()
        self.cfg = cfg
        assert sum(cfg.depth) == len(cfg.mixer)
        self.patch_embed = PatchEmbed(cfg.in_chans, cfg.embed_dim[0])
        H, W = cfg.img_size[0] // 4, cfg.img_size[1] // 4
        self.pos_hw = (H, W)                  # token grid of pos_embed (used for weight transfer)
        self.pos_embed = nn.Parameter(torch.zeros(1, H * W, cfg.embed_dim[0]))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.pos_drop = nn.Dropout(cfg.drop_rate)

        dps = torch.linspace(0, cfg.drop_path_rate, sum(cfg.depth)).tolist()
        self.stages, self.merges, self.stage_hw = nn.ModuleList(), nn.ModuleList(), []
        i = 0
        for s, (d, n, h) in enumerate(zip(cfg.embed_dim, cfg.depth, cfg.num_heads)):
            self.stage_hw.append((H, W))
            self.stages.append(nn.ModuleList([
                Block(d, h, cfg.mixer[i + j], (H, W), cfg.local_window[s], cfg, dps[i + j])
                for j in range(n)]))
            i += n
            if s < len(cfg.depth) - 1:
                self.merges.append(Merging(d, cfg.embed_dim[s + 1], cfg.ln_eps))
                H = (H - 1) // 2 + 1
        # final feature-height combining: avg-pool over H -> linear -> hardswish -> dropout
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
        x = x.reshape(B, H, W, C).mean(1)     # (B, W, C): height combined
        return self.comb(x)                    # (B, T=W/4, 192)


class CTCHead(nn.Module):
    def __init__(self, in_dim, num_classes):  # num_classes includes blank (index 0)
        super().__init__()
        self.fc = nn.Linear(in_dim, num_classes)

    def forward(self, x):
        return self.fc(x)                      # logits (B, T, V)


class SVTRRecognizer(nn.Module):
    def __init__(self, cfg: SVTRConfig, num_classes: int):
        super().__init__()
        self.encoder = SVTRBackbone(cfg)       # this is what contrastive pretraining transfers
        self.head = CTCHead(cfg.out_dim, num_classes)

    def forward(self, img):
        return self.head(self.encoder(img))
