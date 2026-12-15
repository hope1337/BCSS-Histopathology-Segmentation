"""Shared helpers for slides_v2 figures.

Reuses A's slide_style palette / rcParams (imported read-only) but writes every file under
archive/slides_v2/ (A and B are never modified).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ARCHIVE = Path(r"E:\Download Chrome\archive")
A = ARCHIVE / "bcss_study"
B = ARCHIVE / "BCSS-Histopathology-Segmentation"
V2 = ARCHIVE / "slides_v2"
TAB = V2 / "tables"

sys.path.insert(0, str(A / "scripts"))
import slide_style as S  # noqa: E402  (sets rcParams: font >= 14, white bg, 300 dpi, svg.fonttype none)

assert S.PALETTE["tumor"] == "#D62728" and S.PALETTE["stroma"] == "#2CA02C"
assert S.PALETTE["lymphocytic_infiltrate"] == "#1F77B4" and S.PALETTE["necrosis_or_debris"] == "#FFBF00"
assert S.PALETTE["other"] == "#8C8C8C" and S.PALETTE["void"] == "#000000"
assert S.PALETTE["train"] == "#1F77B4" and S.PALETTE["test"] == "#E76F51"

COL = {
    "tumor": "#D62728", "stroma": "#2CA02C", "inflammatory": "#1F77B4", "necrosis": "#FFBF00",
    "other": "#8C8C8C", "other_tissue": "#8C8C8C", "ignored": "#000000",
    "train": "#1F77B4", "val": "#2A9D8F", "test": "#E76F51",
}
B_CLASSES = ["tumor", "stroma", "inflammatory", "necrosis", "other_tissue"]
B_LABELS = ["Tumor", "Stroma", "Inflammatory", "Necrosis", "Other"]


def b_lut() -> np.ndarray:
    """B's LUT_5CLS parsed from B/src/constants.py (read-only)."""
    src = (B / "src" / "constants.py").read_text(encoding="utf-8")
    m = re.search(r"LUT_5CLS = np\.array\(\s*\[(.*?)\]", src, re.S)
    vals = [int(x) for x in re.findall(r"^\s*(\d+),", m.group(1), re.M)]
    assert len(vals) == 22
    lut = np.full(256, 255, dtype=np.int64)
    lut[:22] = vals
    return lut


def save(fig, rel: str, tight: bool = False) -> list[str]:
    """rel like 's04/s04_sample_triplet' or 'appendix/A_label_map' -> .png + .svg (300 dpi)."""
    base = V2 / rel
    base.parent.mkdir(parents=True, exist_ok=True)
    kw = {"bbox_inches": "tight"} if tight else {}
    fig.savefig(str(base) + ".png", dpi=300, **kw)
    fig.savefig(str(base) + ".svg", **kw)
    plt.close(fig)
    return [str(base.relative_to(ARCHIVE)) + ".png", str(base.relative_to(ARCHIVE)) + ".svg"]


def tex_escape(s: str) -> str:
    return s.replace("_", r"\_")
