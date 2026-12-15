"""Loss functions supporting ignore_index=255 and severe class imbalance for BCSS."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.constants import IGNORE_INDEX, NUM_CLASSES, SQRT_INV_CLASS_WEIGHTS


class BatchMultiClassDiceLoss(nn.Module):
    """Soft Multi-Class Dice Loss computed across the entire batch (prevents missing-class noise)."""

    def __init__(self, num_classes: int = NUM_CLASSES, ignore_index: int = IGNORE_INDEX, smooth: float = 1.0, class_weights=None):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.smooth = smooth
        if class_weights is not None:
            self.register_buffer("class_weights", torch.tensor(class_weights, dtype=torch.float32))
        else:
            self.class_weights = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        valid = targets != self.ignore_index
        if not valid.any():
            return logits.sum() * 0.0

        probs = F.softmax(logits, dim=1)  # (B, C, H, W)
        safe_targets = torch.where(valid, targets, torch.zeros_like(targets))
        one_hot = F.one_hot(safe_targets, num_classes=self.num_classes).permute(0, 3, 1, 2).float()

        valid_f = valid.unsqueeze(1).float()
        probs = probs * valid_f
        one_hot = one_hot * valid_f

        # Sum over batch and spatial dims -> (C,)
        dims = (0, 2, 3)
        inter = (probs * one_hot).sum(dim=dims)
        denom = probs.sum(dim=dims) + one_hot.sum(dim=dims)
        present = one_hot.sum(dim=dims) > 0

        dice_per_class = (2.0 * inter + self.smooth) / (denom + self.smooth)
        loss_per_class = 1.0 - dice_per_class

        if self.class_weights is not None:
            w = self.class_weights.to(logits.device)
            w_present = torch.where(present, w, torch.zeros_like(w))
            return (loss_per_class * w_present).sum() / (w_present.sum() + 1e-6)
        return loss_per_class[present].mean()


class FocalLoss(nn.Module):
    """Multi-class Focal Loss with ignore_index and optional class weights."""

    def __init__(self, gamma: float = 2.0, weight=None, ignore_index: int = IGNORE_INDEX):
        super().__init__()
        self.gamma = gamma
        self.ignore_index = ignore_index
        if weight is not None:
            self.register_buffer("weight", torch.tensor(weight, dtype=torch.float32))
        else:
            self.weight = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        valid = targets != self.ignore_index
        if not valid.any():
            return logits.sum() * 0.0

        ce = F.cross_entropy(logits, targets, reduction="none", ignore_index=self.ignore_index)
        pt = torch.exp(-ce)
        focal = ((1.0 - pt) ** self.gamma) * ce

        if self.weight is not None:
            w = self.weight.to(logits.device)
            safe_t = torch.where(valid, targets, torch.zeros_like(targets))
            alpha = w[safe_t]
            focal = focal * alpha
            return focal[valid].sum() / (alpha[valid].sum() + 1e-6)
        return focal[valid].mean()


def lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
    p = len(gt_sorted)
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1 - gt_sorted).float().cumsum(0)
    jaccard = 1.0 - intersection / union
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard


class LovaszSoftmaxLoss(nn.Module):
    """Direct surrogate for mIoU optimization (Berman et al., CVPR 2018) with ignore_index."""

    def __init__(self, num_classes: int = NUM_CLASSES, ignore_index: int = IGNORE_INDEX):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        valid = targets != self.ignore_index
        if not valid.any():
            return logits.sum() * 0.0

        probs = F.softmax(logits.float(), dim=1)
        # Flatten valid pixels
        probs_flat = probs.permute(0, 2, 3, 1)[valid]  # (N_valid, C)
        labels_flat = targets[valid]  # (N_valid,)

        losses = []
        for c in range(self.num_classes):
            fg = (labels_flat == c).float()
            if fg.sum() == 0:
                continue
            errors = (fg - probs_flat[:, c]).abs()
            errors_sorted, perm = torch.sort(errors, descending=True)
            fg_sorted = fg[perm]
            losses.append(torch.dot(errors_sorted, lovasz_grad(fg_sorted)))

        if not losses:
            return logits.sum() * 0.0
        return torch.stack(losses).mean()


class HybridSegLoss(nn.Module):
    """Configurable loss wrapper for ablation studies."""

    def __init__(self, loss_type: str = "wce_dice", class_weights=None, ignore_index: int = IGNORE_INDEX):
        super().__init__()
        self.loss_type = loss_type
        w = class_weights if class_weights is not None else SQRT_INV_CLASS_WEIGHTS

        if loss_type == "ce":
            self.ce = nn.CrossEntropyLoss(ignore_index=ignore_index)
        elif loss_type == "wce_dice":
            self.ce = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32), ignore_index=ignore_index)
            self.dice = BatchMultiClassDiceLoss(ignore_index=ignore_index)
        elif loss_type == "focal_dice":
            self.focal = FocalLoss(gamma=1.5, weight=w, ignore_index=ignore_index)
            self.dice = BatchMultiClassDiceLoss(ignore_index=ignore_index)
        elif loss_type == "wce_dice_lovasz":
            self.ce = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32), ignore_index=ignore_index)
            self.dice = BatchMultiClassDiceLoss(ignore_index=ignore_index)
            self.lovasz = LovaszSoftmaxLoss(ignore_index=ignore_index)
        else:
            raise ValueError(f"Unknown loss_type: {loss_type}")

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.loss_type == "ce":
            return self.ce(logits, targets)
        if self.loss_type == "wce_dice":
            return 0.5 * self.ce(logits, targets) + 0.5 * self.dice(logits, targets)
        if self.loss_type == "focal_dice":
            return 0.5 * self.focal(logits, targets) + 0.5 * self.dice(logits, targets)
        if self.loss_type == "wce_dice_lovasz":
            return 0.4 * self.ce(logits, targets) + 0.3 * self.dice(logits, targets) + 0.3 * self.lovasz(logits, targets)
        raise RuntimeError()
