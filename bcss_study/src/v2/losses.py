"""v2 losses: CE (optionally class-weighted) + soft Dice, ignore_index=255."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IGNORE = 255


class SoftDice(nn.Module):
    def __init__(self, n: int, eps: float = 1e-6):
        super().__init__()
        self.n, self.eps = n, eps

    def forward(self, logits, target):
        probs = F.softmax(logits.float(), dim=1)
        valid = (target != IGNORE) & (target >= 0) & (target < self.n)
        tgt = torch.where(valid, target, torch.zeros_like(target))
        onehot = F.one_hot(tgt, self.n).permute(0, 3, 1, 2).float() * valid.unsqueeze(1).float()
        probs = probs * valid.unsqueeze(1).float()
        dims = (0, 2, 3)
        inter = (probs * onehot).sum(dims)
        denom = probs.sum(dims) + onehot.sum(dims)
        support = onehot.sum(dims)
        dice = (2 * inter + self.eps) / (denom + self.eps)
        sel = support > 0
        return (1 - dice[sel]).mean() if sel.any() else logits.sum() * 0.0


class Loss(nn.Module):
    def __init__(self, n: int, kind: str = "ce_dice", weights: np.ndarray | None = None):
        super().__init__()
        self.kind = kind
        w = None if weights is None else torch.as_tensor(weights, dtype=torch.float32)
        self.ce = nn.CrossEntropyLoss(weight=w, ignore_index=IGNORE)
        self.dice = SoftDice(n) if "dice" in kind else None
        self.use_ce = "ce" in kind

    def forward(self, logits, target):
        out = self.ce(logits, target) if self.use_ce else logits.sum() * 0.0
        if self.dice is not None:
            out = out + self.dice(logits, target)
        return out


def inverse_sqrt_weights(counts: np.ndarray) -> np.ndarray:
    c = np.asarray(counts, dtype=np.float64)
    w = np.zeros(len(c))
    p = c > 0
    w[p] = 1.0 / np.sqrt(c[p])
    w[p] *= p.sum() / w[p].sum()
    return w.astype(np.float32)
