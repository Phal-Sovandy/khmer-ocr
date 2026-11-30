import torch
import torch.nn as nn
import torch.nn.functional as F


def dice_loss(pred, gt, mask, eps=1e-6):
    inter = (pred * gt * mask).sum()
    union = (pred * mask).sum() + (gt * mask).sum() + eps
    return 1 - 2 * inter / union


def bce_ohem(pred, gt, mask, ratio=3.0, eps=1e-6):
    pos, neg = gt * mask, (1 - gt) * mask
    n_pos = int(pos.sum().item())
    n_neg = min(int(neg.sum().item()), int(n_pos * ratio))
    loss = F.binary_cross_entropy(pred.clamp(1e-6, 1 - 1e-6), gt, reduction="none")
    neg_loss = (loss * neg).flatten()
    neg_loss = torch.topk(neg_loss, n_neg)[0] if n_neg > 0 else neg_loss.new_zeros(1)
    return ((loss * pos).sum() + neg_loss.sum()) / (n_pos + n_neg + eps)


class DBLoss(nn.Module):
    """L = alpha * L_prob(BCE+OHEM) + L_binary(Dice) + beta * L_thresh(L1)."""
    def __init__(self, alpha=5.0, beta=10.0, ohem=3.0):
        super().__init__()
        self.alpha, self.beta, self.ohem = alpha, beta, ohem

    def forward(self, out, batch):
        p, t, b = out["prob"][:, 0], out["thresh"][:, 0], out["binary"][:, 0]
        ls = bce_ohem(p, batch["shrink_map"], batch["shrink_mask"], self.ohem)
        lb = dice_loss(b, batch["shrink_map"], batch["shrink_mask"])
        tm = batch["thresh_mask"]
        lt = (torch.abs(t - batch["thresh_map"]) * tm).sum() / (tm.sum() + 1e-6)
        loss = self.alpha * ls + lb + self.beta * lt
        return loss, {"prob": ls.item(), "binary": lb.item(), "thresh": lt.item()}
