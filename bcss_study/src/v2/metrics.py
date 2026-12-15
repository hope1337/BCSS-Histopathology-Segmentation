"""v2 metrics: project the 20-class confusion matrix into CORE / L5 / 4-main / ALL-PRESENT."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
_CFG = json.loads((REPO / "configs/core_classes.json").read_text())
CLASSES20 = _CFG["classes"]
CORE_NAMES = _CFG["core_names"]
CORE_IDX = [CLASSES20.index(n) for n in CORE_NAMES]
L5_NAMES = _CFG["l5_names"]
L5_HEAD = ["tumor", "stroma", "lymphocytic_infiltrate", "necrosis_or_debris"]


def l5_groups() -> list[list[int]]:
    head = [[CLASSES20.index(n)] for n in L5_HEAD]
    used = {g[0] for g in head}
    return head + [[i for i in range(len(CLASSES20)) if i not in used]]


def _iou_dice(m: np.ndarray) -> dict:
    m = m.astype(np.float64)
    tp = np.diag(m)
    fp = m.sum(0) - tp
    fn = m.sum(1) - tp
    support = m.sum(1)
    iou = np.where(tp + fp + fn > 0, tp / np.maximum(tp + fp + fn, 1), np.nan)
    dice = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), np.nan)
    return {"iou": iou, "dice": dice, "support": support, "tp": tp, "fp": fp, "fn": fn}


def merge(mat: np.ndarray, groups: list[list[int]]) -> np.ndarray:
    idx = np.zeros(mat.shape[0], dtype=int)
    for gi, g in enumerate(groups):
        for c in g:
            idx[c] = gi
    out = np.zeros((len(groups), len(groups)), dtype=np.int64)
    np.add.at(out, (idx[:, None].repeat(mat.shape[1], 1), idx[None, :].repeat(mat.shape[0], 0)), mat)
    return out


def all_metrics(mat20: np.ndarray) -> dict:
    """mat20: (20,20) confusion. Returns CORE / L5 / 4main / ALL-PRESENT mIoU, mDice, pixel acc."""
    r = _iou_dice(mat20)
    present = r["support"] > 0
    core_mask = np.zeros(len(CLASSES20), dtype=bool)
    core_mask[CORE_IDX] = True
    sel = present & core_mask

    l5 = merge(mat20, l5_groups())
    r5 = _iou_dice(l5)
    p5 = r5["support"] > 0
    m4 = r5["iou"][:4][p5[:4]]

    out = {
        "core_miou": float(np.nanmean(r["iou"][sel])) if sel.any() else float("nan"),
        "core_mdice": float(np.nanmean(r["dice"][sel])) if sel.any() else float("nan"),
        "core_n_classes": int(sel.sum()),
        "l5_miou": float(np.nanmean(r5["iou"][p5])) if p5.any() else float("nan"),
        "l5_mdice": float(np.nanmean(r5["dice"][p5])) if p5.any() else float("nan"),
        "m4main_iou": float(np.nanmean(m4)) if m4.size else float("nan"),
        "all20_miou": float(np.nanmean(r["iou"][present])) if present.any() else float("nan"),
        "all20_mdice": float(np.nanmean(r["dice"][present])) if present.any() else float("nan"),
        "pixel_acc": float(r["tp"].sum() / mat20.sum()) if mat20.sum() else float("nan"),
        "core_per_class_iou": {CORE_NAMES[j]: float(r["iou"][i]) for j, i in enumerate(CORE_IDX)},
        "core_per_class_support": {CORE_NAMES[j]: float(r["support"][i]) for j, i in enumerate(CORE_IDX)},
    }
    return out


def per_site(mat_by_site: dict[str, np.ndarray]) -> dict:
    return {s: all_metrics(m)["core_miou"] for s, m in mat_by_site.items()}
