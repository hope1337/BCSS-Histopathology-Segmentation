"""Training, evaluation, D4 TTA inference, EMA, and error visualization utilities."""

import copy
import os
import heapq
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from src.constants import (
    CLASS_LABELS_DISPLAY,
    CLASS_NAMES,
    IGNORE_INDEX,
    IMAGENET_MEAN,
    IMAGENET_STD,
    NUM_CLASSES,
    PALETTE_RGB,
    colorize_mask,
)
from src.metrics import ConfusionMatrixMeter, GroupedMetricsTracker


class ModelEMA:
    """Exponential Moving Average of model weights for smoother generalization."""

    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(msd[k])


def forward_with_tta(model: nn.Module, images: torch.Tensor, tta_views: int = 1, amp_dtype=torch.bfloat16) -> torch.Tensor:
    """Run forward pass with optional D4 dihedral TTA (1, 4, or 8 views). Returns probabilities (B, C, H, W)."""
    if tta_views == 1:
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            return F.softmax(model(images), dim=1)

    probs_sum = None
    # 4 views: identity, hflip, vflip, hvflip
    # 8 views: add rot90 + hflip/vflip/hvflip of rot90 (complete D4 symmetry group)
    ops = [
        (lambda x: x, lambda x: x),
        (lambda x: torch.flip(x, [3]), lambda x: torch.flip(x, [3])),
        (lambda x: torch.flip(x, [2]), lambda x: torch.flip(x, [2])),
        (lambda x: torch.flip(x, [2, 3]), lambda x: torch.flip(x, [2, 3])),
    ]
    if tta_views >= 8:
        ops.extend(
            [
                (lambda x: torch.rot90(x, 1, [2, 3]), lambda x: torch.rot90(x, -1, [2, 3])),
                (lambda x: torch.flip(torch.rot90(x, 1, [2, 3]), [3]), lambda x: torch.rot90(torch.flip(x, [3]), -1, [2, 3])),
                (lambda x: torch.flip(torch.rot90(x, 1, [2, 3]), [2]), lambda x: torch.rot90(torch.flip(x, [2]), -1, [2, 3])),
                (lambda x: torch.rot90(x, 3, [2, 3]), lambda x: torch.rot90(x, -3, [2, 3])),
            ]
        )

    for fwd_op, inv_op in ops[:tta_views]:
        x_aug = fwd_op(images)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            p = F.softmax(model(x_aug), dim=1)
        p = inv_op(p)
        probs_sum = p if probs_sum is None else probs_sum + p

    return probs_sum / len(ops[:tta_views])


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler=None,
    ema: ModelEMA = None,
    grad_clip: float = 1.0,
    amp_dtype=torch.bfloat16,
    scheduler=None,
):
    model.train()
    meter = ConfusionMatrixMeter()
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            logits = model(images)
            loss = criterion(logits, masks)

        if scaler is not None:
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        if scheduler is not None:
            scheduler.step()
        if ema is not None:
            ema.update(model)

        total_loss += float(loss.detach().item())
        n_batches += 1
        preds = logits.detach().argmax(dim=1)
        meter.update(preds, masks)

    metrics = meter.compute()
    metrics["loss"] = round(total_loss / max(n_batches, 1), 5)
    return metrics


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    tta_views: int = 1,
    amp_dtype=torch.bfloat16,
    collect_worst_k: int = 0,
):
    model.eval()
    tracker = GroupedMetricsTracker()
    total_loss = 0.0
    n_batches = 0
    # Max-heap by (-error_rate) -> keep K highest error patches (min-heap of (error_rate, tie, sample_dict))
    worst_heap = []
    tie = 0

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        if tta_views == 1:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits = model(images)
                loss = criterion(logits, masks) if criterion is not None else torch.tensor(0.0, device=device)
            preds = logits.argmax(dim=1)
        else:
            probs = forward_with_tta(model, images, tta_views=tta_views, amp_dtype=amp_dtype)
            if criterion is not None:
                log_p = torch.log(probs.clamp(min=1e-7))
                loss = F.nll_loss(log_p, masks, ignore_index=IGNORE_INDEX)
            else:
                loss = torch.tensor(0.0, device=device)
            preds = probs.argmax(dim=1)

        total_loss += float(loss.detach().item())
        n_batches += 1

        preds_np = preds.cpu().numpy().astype(np.uint8)
        masks_np = masks.cpu().numpy().astype(np.uint8)
        tracker.update_batch(preds_np, masks_np, batch["institute"], batch["slide_id"])

        if collect_worst_k > 0:
            imgs_np = batch["image"].numpy()
            for i in range(len(preds_np)):
                valid = masks_np[i] != IGNORE_INDEX
                v_cnt = int(valid.sum())
                # Only rank patches with at least 25% valid tissue so error gallery is informative
                if v_cnt < 0.25 * masks_np[i].size:
                    continue
                err_rate = float((preds_np[i][valid] != masks_np[i][valid]).mean())
                item = (
                    err_rate,
                    tie,
                    {
                        "image": imgs_np[i],
                        "mask": masks_np[i],
                        "pred": preds_np[i],
                        "filename": batch["filename"][i],
                        "institute": batch["institute"][i],
                        "err_rate": err_rate,
                    },
                )
                tie += 1
                if len(worst_heap) < collect_worst_k:
                    heapq.heappush(worst_heap, item)
                elif err_rate > worst_heap[0][0]:
                    heapq.heapreplace(worst_heap, item)

    res = tracker.summarize()
    res["loss"] = round(total_loss / max(n_batches, 1), 5)
    worst_samples = [x[2] for x in sorted(worst_heap, key=lambda x: -x[0])]
    return res, worst_samples


def denormalize_image(tensor_chw: np.ndarray) -> np.ndarray:
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)[:, None, None]
    std = np.array(IMAGENET_STD, dtype=np.float32)[:, None, None]
    img = (tensor_chw * std + mean).clip(0.0, 1.0)
    return (img.transpose(1, 2, 0) * 255.0).astype(np.uint8)


def save_confusion_matrix_plot(cm_list, out_path: str, title: str = "Normalized Confusion Matrix"):
    cm = np.array(cm_list, dtype=np.float64)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.where(row_sums > 0, cm / np.maximum(row_sums, 1.0) * 100.0, 0.0)

    fig, ax = plt.subplots(figsize=(7.5, 6.2), dpi=150, facecolor="white")
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(CLASS_LABELS_DISPLAY, fontsize=10, rotation=20, ha="right")
    ax.set_yticklabels(CLASS_LABELS_DISPLAY, fontsize=10)
    ax.set_xlabel("Predicted Class", fontsize=11, fontweight="bold")
    ax.set_ylabel("Ground Truth Class", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)

    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            val = cm_norm[i, j]
            col = "white" if val > 50 else "black"
            ax.text(j, i, f"{val:.1f}%", ha="center", va="center", fontsize=10, color=col, fontweight="bold" if i == j else "normal")

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row-normalized %", fontsize=9.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_worst_predictions_plot(worst_samples: list, out_path: str, title: str = "Worst Predictions Error Analysis"):
    if not worst_samples:
        return
    k = min(len(worst_samples), 8)
    fig, axes = plt.subplots(k, 4, figsize=(13.5, 3.0 * k), dpi=140, facecolor="white")
    if k == 1:
        axes = axes[None, :]

    for r in range(k):
        s = worst_samples[r]
        rgb = denormalize_image(s["image"])
        gt = s["mask"]
        pr = s["pred"]
        valid = gt != IGNORE_INDEX

        # Error map: green=correct, red=wrong, dark=ignore
        err_rgb = np.full((*gt.shape, 3), 35, dtype=np.uint8)
        err_rgb[valid & (gt == pr)] = (34, 197, 94)
        err_rgb[valid & (gt != pr)] = (239, 68, 68)

        axes[r, 0].imshow(rgb)
        axes[r, 1].imshow(colorize_mask(gt))
        axes[r, 2].imshow(colorize_mask(pr))
        axes[r, 3].imshow(err_rgb)

        if r == 0:
            axes[r, 0].set_title("Input RGB (H&E)", fontsize=10, fontweight="bold")
            axes[r, 1].set_title("Ground Truth", fontsize=10, fontweight="bold")
            axes[r, 2].set_title("Prediction", fontsize=10, fontweight="bold")
            axes[r, 3].set_title("Error Map (Red=Wrong)", fontsize=10, fontweight="bold")

        axes[r, 0].set_ylabel(f"{s['institute']} | Err={s['err_rate']*100:.1f}%", fontsize=9, fontweight="bold")
        for c in range(4):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])

    handles = [mpatches.Patch(color=np.array(col) / 255.0, label=f"{k}: {CLASS_LABELS_DISPLAY[k] if k < 5 else 'Ignore'}") for k, col in PALETTE_RGB.items()]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=9, frameon=True, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0.025, 1, 0.985])
    plt.savefig(out_path, dpi=140)
    plt.close(fig)
