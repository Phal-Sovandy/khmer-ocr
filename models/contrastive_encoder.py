"""Encoder + projection head for contrastive pretraining (experiments B and C).

    img (B,3,H,W) -> encoder -> (B, T, C) -> pool over T -> (B, C') -> MLP head -> z (B, proj_dim)

The encoder comes from models.factory.build_encoder, so any architecture with the shared
interface (SVTR A1, WaveNet-SVTR A2) works. Only `.encoder` is kept after pretraining
(factory.save_encoder); the pooling and projection head are thrown away, as in SimCLR, and the
fine-tuning model attaches a fresh CTC head to the encoder's per-timestep features.

Pooling: "mean" averages the T column features, so the encoder's sequence output itself is what
the loss shapes (the CTC head later reads those same features). "meanmax" concatenates mean and
max pooling (2C) for a slightly more peaky summary; an ablation option.
"""
import torch
import torch.nn as nn

POOLS = ("mean", "meanmax")


class ContrastiveModel(nn.Module):
    def __init__(self, encoder, proj_dim=128, hidden=512, pool="mean"):
        super().__init__()
        if pool not in POOLS:
            raise ValueError(f"pool must be one of {POOLS}, got {pool!r}")
        self.encoder, self.pool = encoder, pool
        c = encoder.out_dim * (2 if pool == "meanmax" else 1)
        self.head = nn.Sequential(nn.Linear(c, hidden), nn.BatchNorm1d(hidden),
                                  nn.ReLU(inplace=True), nn.Linear(hidden, proj_dim))

    def features(self, img):
        """Pooled encoder representation h (B, C') -- what transfers; used for monitoring."""
        x = self.encoder(img)                          # (B, T, C)
        if self.pool == "mean":
            return x.mean(1)
        return torch.cat([x.mean(1), x.amax(1)], dim=1)

    def forward(self, img):
        """Projection z (B, proj_dim), unnormalized (the loss normalizes)."""
        return self.head(self.features(img))
