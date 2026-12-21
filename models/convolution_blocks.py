"""Convolutional token mixers for WaveNet-SVTR (A2, proposal section 5.2).

All mixers follow the SVTR mixer contract: forward(x) with x of shape (B, N, C) where
N = H * W tokens on a fixed (H, W) grid given at construction (like the local-attention mask in
models/svtr.py), and return (B, N, C). The surrounding block adds the residual and the norm.

    GatedLocalConv     local mixing: k x k (default 3x3) depthwise / grouped conv, dilation 1,
                       WaveNet gated activation tanh(filter_conv(x)) * sigmoid(gate_conv(x))
                       (or GELU when gated=False), then a pointwise projection.
    DilatedGlobalConv  global mixing: stack of NON-causal dilated conv layers (kernel k,
                       dilations e.g. [1, 2, 4, 8]) with WaveNet residual + skip connections and a
                       pre-LayerNorm per layer. dims="1d" dilates along width only (each feature
                       row is treated as a 1D sequence), dims="2d" uses k x k kernels dilated along
                       width (height dilation 1: the token grid is only 12/6/3 rows high).

Receptive field of a kernel-k stack with dilations d_i: 1 + (k - 1) * sum(d_i)
(k=3: [1,2,4,8] -> 31, [1,2,3,5] -> 23, [1,2,1,2] -> 13).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def receptive_field(dilations, kernel=3):
    """Receptive field (in tokens, along the dilated axis) of a stack of stride-1 convolutions."""
    return 1 + (kernel - 1) * sum(dilations)


def resolve_groups(groups, dim, default_int=None):
    """'dw' -> depthwise (groups = dim); int -> that many groups (must divide dim)."""
    if groups in ("dw", "depthwise", None):
        g = dim if default_int is None else default_int
    else:
        g = int(groups)
    if dim % g:
        raise ValueError(f"groups={g} does not divide dim={dim}")
    return g


def _tokens_to_map(x, hw):
    B, N, C = x.shape
    return x.transpose(1, 2).reshape(B, C, hw[0], hw[1])


def _map_to_tokens(x):
    return x.flatten(2).transpose(1, 2)


class GatedLocalConv(nn.Module):
    """Local mixer: 2D k x k conv (dilation 1) over the token grid, gated or GELU activation,
    pointwise output projection. The block around it provides the residual connection.

    gated=True : h = tanh(filter_conv(x)) * sigmoid(gate_conv(x))     (WaveNet)
    gated=False: h = GELU(filter_conv(x))                              (plain / grouped conv)
    """
    def __init__(self, dim, hw, kernel=3, groups="dw", gated=True, drop=0.0):
        super().__init__()
        self.hw = tuple(hw)
        self.gated = gated
        g = resolve_groups(groups, dim)
        pad = kernel // 2
        self.filter_conv = nn.Conv2d(dim, dim, kernel, padding=pad, groups=g)
        self.gate_conv = nn.Conv2d(dim, dim, kernel, padding=pad, groups=g) if gated else None
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(drop)
        self.kernel = kernel

    def forward(self, x):
        m = _tokens_to_map(x, self.hw)
        if self.gated:
            h = torch.tanh(self.filter_conv(m)) * torch.sigmoid(self.gate_conv(m))
        else:
            h = F.gelu(self.filter_conv(m))
        return self.drop(self.proj(_map_to_tokens(h)))

    def width_rf_growth(self):
        return self.kernel - 1


class DilatedConvLayer(nn.Module):
    """One WaveNet layer (non-causal): h = act(dilated_conv(LN(x))). Returns h; the residual and
    skip projections live in DilatedGlobalConv."""
    def __init__(self, dim, hw, dilation, kernel=3, dims="1d", groups="dw", gated=True, eps=1e-6):
        super().__init__()
        self.hw = tuple(hw)
        self.gated = gated
        g = resolve_groups(groups, dim)
        if dims == "1d":
            ks, dil, pad = (1, kernel), (1, dilation), (0, dilation * (kernel // 2))
        elif dims == "2d":
            ks, dil, pad = (kernel, kernel), (1, dilation), (kernel // 2, dilation * (kernel // 2))
        else:
            raise ValueError(f"global_dims must be 1d or 2d, got {dims}")
        self.norm = nn.LayerNorm(dim, eps=eps)
        self.filter_conv = nn.Conv2d(dim, dim, ks, padding=pad, dilation=dil, groups=g)
        self.gate_conv = nn.Conv2d(dim, dim, ks, padding=pad, dilation=dil, groups=g) if gated else None

    def forward(self, x):
        m = _tokens_to_map(self.norm(x), self.hw)
        if self.gated:
            h = torch.tanh(self.filter_conv(m)) * torch.sigmoid(self.gate_conv(m))
        else:
            h = F.gelu(self.filter_conv(m))
        return _map_to_tokens(h)


class DilatedGlobalConv(nn.Module):
    """Global mixer: full WaveNet dilation stack inside one mixer.

        for layer i:  h_i = act(conv_{d_i}(LN(z_i)))
                      z_{i+1} = z_i + res_i(h_i)          (residual 1x1; none after the last layer)
                      skip   += h_i
        out = proj(skip / sqrt(L))                        (shared skip projection)

    Parameter budget: (L-1) residual 1x1 + 1 output 1x1 = L * C^2 weights, so for L=4 it matches
    the 4 * C^2 of an attention mixer (qkv + proj); depthwise dilated convs add only O(C * k).
    """
    def __init__(self, dim, hw, dilations=(1, 2, 4, 8), kernel=3, dims="1d", groups="dw",
                 gated=True, drop=0.0, eps=1e-6):
        super().__init__()
        self.dilations = list(dilations)
        self.kernel = kernel
        self.layers = nn.ModuleList([DilatedConvLayer(dim, hw, d, kernel, dims, groups, gated, eps)
                                     for d in self.dilations])
        self.res = nn.ModuleList([nn.Linear(dim, dim) for _ in self.dilations[:-1]])
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(drop)
        self.skip_scale = 1.0 / math.sqrt(len(self.dilations))

    def forward(self, x):
        z, skip = x, 0.0
        for i, layer in enumerate(self.layers):
            h = layer(z)
            skip = skip + h
            if i < len(self.res):
                z = z + self.res[i](h)
        return self.drop(self.proj(skip * self.skip_scale))

    def receptive_field(self):
        return receptive_field(self.dilations, self.kernel)

    def width_rf_growth(self):
        return self.receptive_field() - 1
