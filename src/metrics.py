"""Global Confusion Matrix and per-hospital / per-slide segmentation metrics."""

from collections import defaultdict
import numpy as np
import torch

from src.constants import CLASS_NAMES, IGNORE_INDEX, NUM_CLASSES


class ConfusionMatrixMeter:
    """Accumulates global pixel confusion matrix across all valid pixels (mask != 255)."""

    def __init__(self, num_classes: int = NUM_CLASSES, ignore_index: int = IGNORE_INDEX):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.mat = np.zeros((num_classes, num_classes), dtype=np.int64)

    def reset(self):
        self.mat.fill(0)

    def update(self, preds: np.ndarray, targets: np.ndarray):
        """preds, targets: integer arrays of same shape (..., H, W)."""
        if isinstance(preds, torch.Tensor):
            preds = preds.detach().cpu().numpy()
        if isinstance(targets, torch.Tensor):
            targets = targets.detach().cpu().numpy()

        valid = targets != self.ignore_index
        t = targets[valid].astype(np.int64)
        p = preds[valid].astype(np.int64)
        if t.size == 0:
            return
        idx = t * self.num_classes + p
        bc = np.bincount(idx, minlength=self.num_classes * self.num_classes)
        self.mat += bc.reshape(self.num_classes, self.num_classes)

    def compute(self) -> dict:
        cm = self.mat.astype(np.float64)
        tp = np.diag(cm)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp
        support = cm.sum(axis=1)
        total = support.sum()

        iou = np.where((tp + fp + fn) > 0, tp / np.maximum(tp + fp + fn, 1e-12), np.nan)
        dice = np.where((2 * tp + fp + fn) > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12), np.nan)
        prec = np.where((tp + fp) > 0, tp / np.maximum(tp + fp, 1e-12), np.nan)
        rec = np.where((tp + fn) > 0, tp / np.maximum(tp + fn, 1e-12), np.nan)

        valid_cls = ~np.isnan(iou)
        miou = float(np.nanmean(iou)) if valid_cls.any() else 0.0
        mdice = float(np.nanmean(dice)) if valid_cls.any() else 0.0
        fw_iou = float(np.nansum(support * iou) / max(total, 1.0))
        pixel_acc = float(tp.sum() / max(total, 1.0))

        return {
            "mIoU": round(miou, 5),
            "mDice": round(mdice, 5),
            "fwIoU": round(fw_iou, 5),
            "pixel_acc": round(pixel_acc, 5),
            "per_class_iou": {CLASS_NAMES[i]: round(float(iou[i]), 5) if not np.isnan(iou[i]) else None for i in range(self.num_classes)},
            "per_class_dice": {CLASS_NAMES[i]: round(float(dice[i]), 5) if not np.isnan(dice[i]) else None for i in range(self.num_classes)},
            "per_class_precision": {CLASS_NAMES[i]: round(float(prec[i]), 5) if not np.isnan(prec[i]) else None for i in range(self.num_classes)},
            "per_class_recall": {CLASS_NAMES[i]: round(float(rec[i]), 5) if not np.isnan(rec[i]) else None for i in range(self.num_classes)},
            "confusion_matrix": self.mat.tolist(),
        }


class GroupedMetricsTracker:
    """Tracks global, per-hospital (institute), and per-slide confusion matrices simultaneously."""

    def __init__(self, num_classes: int = NUM_CLASSES, ignore_index: int = IGNORE_INDEX):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.global_meter = ConfusionMatrixMeter(num_classes, ignore_index)
        self.by_hospital = defaultdict(lambda: ConfusionMatrixMeter(num_classes, ignore_index))
        self.by_slide = defaultdict(lambda: ConfusionMatrixMeter(num_classes, ignore_index))

    def update_batch(self, preds: np.ndarray, targets: np.ndarray, institutes: list, slide_ids: list):
        self.global_meter.update(preds, targets)
        for i in range(len(institutes)):
            self.by_hospital[institutes[i]].update(preds[i], targets[i])
            self.by_slide[slide_ids[i]].update(preds[i], targets[i])

    def summarize(self) -> dict:
        res = self.global_meter.compute()
        res["per_hospital"] = {k: self.by_hospital[k].compute() for k in sorted(self.by_hospital.keys())}
        slide_mious = [self.by_slide[s].compute()["mIoU"] for s in sorted(self.by_slide.keys())]
        res["slide_miou_mean"] = round(float(np.mean(slide_mious)), 5) if slide_mious else 0.0
        res["slide_miou_std"] = round(float(np.std(slide_mious)), 5) if slide_mious else 0.0
        res["per_slide_miou"] = {s: self.by_slide[s].compute()["mIoU"] for s in sorted(self.by_slide.keys())}
        return res
