"""v2 label handling: everything is derived from gtruth_codes_512.tsv, never hard-coded.

Training space = every valid code (all tsv codes except 0 outside_roi and the code named
"exclude"), mapped to contiguous indices 0..N-1. Ignore is 255 so it can never collide with a class.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

IGNORE = 255


def load_codes(tsv: Path) -> tuple[dict[int, str], dict[str, int]]:
    rows = [ln.split("\t") for ln in Path(tsv).read_text(encoding="utf-8").strip().splitlines()][1:]
    code2name = {int(c): n.strip() for n, c in rows}
    return code2name, {v: k for k, v in code2name.items()}


def valid_codes(code2name: dict[int, str]) -> list[int]:
    ignore_names = {"outside_roi", "exclude"}
    return [c for c in sorted(code2name) if code2name[c] not in ignore_names]


def build_train_lut(code2name: dict[int, str]) -> np.ndarray:
    lut = np.full(256, IGNORE, dtype=np.int64)
    for idx, code in enumerate(valid_codes(code2name)):
        lut[code] = idx
    return lut


def class_names(code2name: dict[int, str]) -> list[str]:
    return [code2name[c] for c in valid_codes(code2name)]


def l5_groups(code2name: dict[int, str]) -> list[list[int]]:
    """Groups of train-class indices: tumor / stroma / lymphocytic / necrosis / other."""
    codes = valid_codes(code2name)
    head = ["tumor", "stroma", "lymphocytic_infiltrate", "necrosis_or_debris"]
    idx = {c: i for i, c in enumerate(codes)}
    groups = [[idx[code_by_name(code2name, n)]] for n in head]
    used = {g[0] for g in groups}
    groups.append([i for i in range(len(codes)) if i not in used])
    return groups


def code_by_name(code2name: dict[int, str], name: str) -> int:
    for c, n in code2name.items():
        if n == name:
            return c
    raise KeyError(name)


L5_NAMES = ["tumor", "stroma", "lymphocytic_infiltrate", "necrosis_or_debris", "other"]


def project_matrix(mat: np.ndarray, groups: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    """Merge a (C,C) confusion matrix (rows=GT, cols=pred) into `groups`.

    Predictions whose class is not part of any group (impossible here because groups cover the
    whole space) would go to a void column of false negatives; groups always cover 0..C-1 here.
    Returns (merged (G,G) matrix, group_sizes).
    """
    C = mat.shape[0]
    covered = np.zeros(C, dtype=int)
    for gi, g in enumerate(groups):
        for c in g:
            covered[c] = gi
    assert (covered >= 0).all(), "groups must cover the whole class space"
    G = len(groups)
    out = np.zeros((G, G), dtype=np.int64)
    for i in range(C):
        for j in range(C):
            if mat[i, j]:
                out[covered[i], covered[j]] += mat[i, j]
    return out, np.array([len(g) for g in groups])


def miou_from_matrix(mat: np.ndarray, present_mask: np.ndarray | None = None) -> dict:
    m = mat.astype(np.float64)
    tp = np.diag(m)
    fp = m.sum(0) - tp
    fn = m.sum(1) - tp
    support = m.sum(1)
    iou = np.where(tp + fp + fn > 0, tp / np.maximum(tp + fp + fn, 1), np.nan)
    dice = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), np.nan)
    present = support > 0 if present_mask is None else present_mask
    return {
        "miou": float(np.nanmean(iou[present])) if present.any() else float("nan"),
        "mdice": float(np.nanmean(dice[present])) if present.any() else float("nan"),
        "pixel_acc": float(tp.sum() / m.sum()) if m.sum() else float("nan"),
        "n_classes": int(present.sum()),
        "iou": iou, "dice": dice, "support": support, "present": present,
    }


def compute_core(stats: dict, min_cases: int = 8, min_sites: int = 4) -> list[str]:
    """CORE = valid classes present in >= min_cases cases AND >= min_sites sites of the pool."""
    return [n for n, s in stats.items() if s["cases"] >= min_cases and s["sites"] >= min_sites]
