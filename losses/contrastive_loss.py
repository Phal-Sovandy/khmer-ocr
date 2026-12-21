"""NT-Xent (SimCLR) contrastive loss with sample ids, for experiments B (character) and C (text line).

Batch of N samples, two augmented views each -> 2N embeddings. For anchor i the positive is the
other view of the same sample; every other embedding is a negative, except embeddings of OTHER
samples that share i's id (same grapheme class in B, identical line text in C). Those are
handled by `same_id`:

    "mask"      excluded from the denominator: never pushed apart, not pulled together either
                (the proposal's rule for C: duplicates must not act as negatives).
    "positive"  treated as extra positives (SupCon "L_out", Khosla et al. 2020): the loss for
                anchor i is the mean over all its positives p of -log softmax_i(p), with the
                softmax over all non-self entries.
    "none"      plain SimCLR: same-id samples are ordinary negatives (ablation only).

With ids=None (or all ids distinct) the three modes are identical to SimCLR's NT-Xent.
Computed in float32 regardless of autocast; log-softmax via logsumexp, so it is stable for
small temperatures.
"""
import contextlib

import torch
import torch.nn.functional as F

SAME_ID_MODES = ("mask", "positive", "none")


def _prepare(z1, z2, ids):
    n = z1.size(0)
    z = F.normalize(torch.cat([z1, z2], 0).float(), dim=1)          # (2N, D)
    if ids is None:
        ids = torch.arange(n, device=z.device)
    ids = torch.as_tensor(ids, device=z.device).view(-1)
    assert ids.numel() == n, f"ids has {ids.numel()} entries for {n} samples"
    ids2 = torch.cat([ids, ids])
    idx = torch.arange(2 * n, device=z.device)
    pos_idx = (idx + n) % (2 * n)                                   # the other view
    return n, z, ids2, idx, pos_idx


def nt_xent(z1, z2, ids=None, temperature=0.1, same_id="mask"):
    """z1, z2: (N, D) projections of view 1 / view 2 (row i of both = same sample).
    ids: optional (N,) int ids; samples with equal ids are 'the same thing'. Returns a scalar."""
    if same_id not in SAME_ID_MODES:
        raise ValueError(f"same_id must be one of {SAME_ID_MODES}, got {same_id!r}")
    no_amp = torch.autocast("cuda", enabled=False) if z1.is_cuda else contextlib.nullcontext()
    with no_amp:
        n, z, ids2, idx, pos_idx = _prepare(z1, z2, ids)
        logits = z @ z.t() / temperature                            # (2N, 2N)
        self_mask = torch.eye(2 * n, dtype=torch.bool, device=z.device)
        same = ids2[:, None] == ids2[None, :]
        other_view = torch.zeros_like(self_mask)
        other_view[idx, pos_idx] = True
        neg_inf = torch.finfo(logits.dtype).min

        if same_id == "positive":
            pos = same & ~self_mask                                 # other view + same-id samples
            log_prob = logits.masked_fill(self_mask, neg_inf)
            log_prob = log_prob - torch.logsumexp(log_prob, dim=1, keepdim=True)
            per_anchor = -torch.where(pos, log_prob, 0.0).sum(1) / pos.sum(1)
            return per_anchor.mean()

        drop = self_mask.clone()
        if same_id == "mask":
            drop |= same & ~other_view                              # same-id others leave the denominator
        denom = torch.logsumexp(logits.masked_fill(drop, neg_inf), dim=1)
        return (denom - logits[idx, pos_idx]).mean()


@torch.no_grad()
def contrastive_stats(z1, z2, ids=None):
    """Cheap monitoring numbers for a batch (all from the normalized embeddings):
    top1:       fraction of the 2N anchors whose nearest neighbour (self excluded) has the same id
                (i.e. its other view, or a same-id duplicate)
    pos_sim:    mean cosine similarity of the two views
    align:      Wang & Isola alignment E||z1 - z2||^2 (lower = more invariant)
    uniform:    Wang & Isola uniformity log E exp(-2||zi - zj||^2) over distinct samples of view 1
                (lower = more spread out; collapse -> 0)"""
    n, z, ids2, idx, pos_idx = _prepare(z1, z2, ids)
    sim = z @ z.t()
    sim.fill_diagonal_(-2.0)
    top1 = (ids2[sim.argmax(1)] == ids2).float().mean().item()
    a, b = z[:n], z[n:]
    pos_sim = (a * b).sum(1).mean().item()
    align = (a - b).pow(2).sum(1).mean().item()
    if n > 1:
        d2 = torch.cdist(a, a).pow(2)
        off = ~torch.eye(n, dtype=torch.bool, device=z.device)
        uniform = torch.logsumexp(-2 * d2[off], 0).item() - torch.log(torch.tensor(float(off.sum()))).item()
    else:
        uniform = float("nan")
    return {"top1": top1, "pos_sim": pos_sim, "align": align, "uniform": uniform}
