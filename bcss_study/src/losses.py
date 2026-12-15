"""Losses: CE, soft Dice, and their combination, all honouring ignore_index."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftDiceLoss(nn.Module):
    def __init__(self, n_classes: int, ignore_index: int = 0, class_weights: np.ndarray | None = None,
                 eps: float = 1e-6):
        super().__init__()
        self.n = n_classes
        self.ignore = ignore_index
        self.eps = eps
        w = torch.ones(n_classes) if class_weights is None else torch.as_tensor(class_weights, dtype=torch.float32)
        self.register_buffer("class_weights", w)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits.float(), dim=1)
        valid = (target != self.ignore) & (target >= 0) & (target < self.n)
        tgt = torch.where(valid, target, torch.zeros_like(target))
        onehot = F.one_hot(tgt, self.n).permute(0, 3, 1, 2).float()
        onehot = onehot * valid.unsqueeze(1).float()
        probs = probs * valid.unsqueeze(1).float()
        dims = (0, 2, 3)
        inter = (probs * onehot).sum(dims)
        denom = probs.sum(dims) + onehot.sum(dims)
        support = onehot.sum(dims)
        dice = (2 * inter + self.eps) / (denom + self.eps)
        present = support > 0
        if present.any():
            w = self.class_weights.to(dice.device)[present]
            dice = dice[present]
            loss = (1 - dice) * w
            return loss.sum() / w.sum()
        return logits.sum() * 0.0


class CombinedLoss(nn.Module):
    def __init__(self, n_classes: int, ignore_index: int = 0, kind: str = "ce_dice",
                 class_weights: np.ndarray | None = None, dice_weight: float = 1.0):
        super().__init__()
        self.kind = kind
        self.ce = nn.CrossEntropyLoss(
            weight=None if class_weights is None else torch.as_tensor(class_weights, dtype=torch.float32),
            ignore_index=ignore_index)
        self.dice = SoftDiceLoss(n_classes, ignore_index) if "dice" in kind else None
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = self.ce(logits, target) if "ce" in self.kind else logits.sum() * 0.0
        if self.dice is not None:
            loss = loss + self.dice_weight * self.dice(logits, target)
        return loss


def inverse_sqrt_weights(class_counts: np.ndarray, n_classes: int, ignore_index: int = 0,
                         present_only: bool = True) -> np.ndarray:
    """w_c = 1/sqrt(freq_c), normalised to mean 1 over classes that occur."""
    counts = np.asarray(class_counts, dtype=np.float64)[:n_classes].copy()
    counts[ignore_index] = 0
    w = np.zeros(n_classes)
    present = counts > 0
    if present_only:
        w[present] = 1.0 / np.sqrt(counts[present])
        w[present] *= present.sum() / w[present].sum()
    else:
        w[present] = 1.0 / np.sqrt(counts[present])
    return w.astype(np.float32)
