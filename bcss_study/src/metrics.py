"""Segmentation metrics from confusion matrices, with bootstrap CIs."""
from __future__ import annotations

import numpy as np


class ConfusionMatrix:
    """Accumulates a C x C confusion matrix, ignoring `ignore_index` ground truth."""

    def __init__(self, n_classes: int, ignore_index: int = 0):
        self.n = n_classes
        self.ignore = ignore_index
        self.reset()

    def reset(self) -> None:
        self.mat = np.zeros((self.n, self.n), dtype=np.int64)

    def add(self, pred: np.ndarray, gt: np.ndarray) -> None:
        pred = pred.ravel().astype(np.int64)
        gt = gt.ravel().astype(np.int64)
        keep = (gt != self.ignore) & (gt >= 0) & (gt < self.n)
        if not keep.any():
            return
        idx = gt[keep] * self.n + pred[keep]
        self.mat += np.bincount(idx, minlength=self.n * self.n).reshape(self.n, self.n)

    def add_matrix(self, m: np.ndarray) -> None:
        self.mat += m

    def per_class(self) -> dict:
        tp = np.diag(self.mat).astype(np.float64)
        fp = self.mat.sum(0) - tp
        fn = self.mat.sum(1) - tp
        support = self.mat.sum(1).astype(np.float64)
        iou = np.where(tp + fp + fn > 0, tp / np.maximum(tp + fp + fn, 1), np.nan)
        dice = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), np.nan)
        return {"iou": iou, "dice": dice, "support": support, "tp": tp, "fp": fp, "fn": fn}

    def summary(self) -> dict:
        pc = self.per_class()
        present = pc["support"] > 0
        valid = pc["iou"][present]
        # mean over classes present in the ground truth of the evaluated set (documented)
        miou = float(np.nanmean(valid)) if valid.size else float("nan")
        mdice = float(np.nanmean(pc["dice"][present])) if valid.size else float("nan")
        total = self.mat.sum()
        pixacc = float(pc["tp"].sum() / total) if total else float("nan")
        return {
            "miou": miou,
            "mdice": mdice,
            "pixel_acc": pixacc,
            "n_classes_present": int(present.sum()),
            "per_class_iou": {int(i): (None if np.isnan(v) else float(v)) for i, v in enumerate(pc["iou"]) if present[i]},
            "per_class_dice": {int(i): (None if np.isnan(v) else float(v)) for i, v in enumerate(pc["dice"]) if present[i]},
            "per_class_support": {int(i): int(v) for i, v in enumerate(pc["support"]) if present[i]},
            "confusion_matrix": self.mat.tolist(),
        }


def matrices_to_metrics(mats: np.ndarray, present_from: np.ndarray | None = None) -> tuple[float, float]:
    """mIoU / mDice from a summed CxC matrix; classes present = support > 0."""
    m = mats.astype(np.float64)
    tp = np.diag(m)
    fp = m.sum(0) - tp
    fn = m.sum(1) - tp
    support = m.sum(1)
    iou = np.where(tp + fp + fn > 0, tp / np.maximum(tp + fp + fn, 1), np.nan)
    dice = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), np.nan)
    present = support > 0 if present_from is None else present_from
    return float(np.nanmean(iou[present])), float(np.nanmean(dice[present]))


def bootstrap_ci_grouped(per_image_mats: np.ndarray, groups: np.ndarray, n_boot: int = 1000,
                         seed: int = 0, alpha: float = 0.05) -> dict:
    """Bootstrap over groups (e.g. TCGA cases) instead of images: resample whole cases."""
    rng = np.random.RandomState(seed)
    uniq = np.unique(groups)
    idx_by_group = [np.where(groups == g)[0] for g in uniq]
    present = per_image_mats.sum(0).sum(1) > 0
    vals = np.empty((n_boot, 2), dtype=np.float64)
    for b in range(n_boot):
        pick = rng.randint(0, len(uniq), size=len(uniq))
        idx = np.concatenate([idx_by_group[i] for i in pick])
        vals[b] = matrices_to_metrics(per_image_mats[idx].sum(0), present)
    return {
        "miou_ci": [float(np.quantile(vals[:, 0], alpha / 2)), float(np.quantile(vals[:, 0], 1 - alpha / 2))],
        "mdice_ci": [float(np.quantile(vals[:, 1], alpha / 2)), float(np.quantile(vals[:, 1], 1 - alpha / 2))],
        "n_groups": int(len(uniq)), "n_boot": n_boot, "seed": seed,
    }


def bootstrap_ci(per_image_mats: np.ndarray, n_boot: int = 1000, seed: int = 0,
                 alpha: float = 0.05) -> dict:
    """Bootstrap over images: resample per-image confusion matrices."""
    rng = np.random.RandomState(seed)
    n = per_image_mats.shape[0]
    # classes present is fixed to the full evaluated set so all replicates share the class set
    present = per_image_mats.sum(0).sum(1) > 0  # row sums = ground-truth support per class
    vals = np.empty((n_boot, 2), dtype=np.float64)
    for b in range(n_boot):
        idx = rng.randint(0, n, size=n)
        vals[b] = matrices_to_metrics(per_image_mats[idx].sum(0), present)
    return {
        "miou_ci": [float(np.quantile(vals[:, 0], alpha / 2)), float(np.quantile(vals[:, 0], 1 - alpha / 2))],
        "mdice_ci": [float(np.quantile(vals[:, 1], alpha / 2)), float(np.quantile(vals[:, 1], 1 - alpha / 2))],
        "n_boot": n_boot,
        "seed": seed,
    }
