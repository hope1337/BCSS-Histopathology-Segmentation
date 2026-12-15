"""Shared palette + matplotlib rcParams for the BCSS_512 slide assets.

Every slide figure imports this module so colors, fonts and sizes are identical everywhere.
Palette follows the slide spec (L5 groups, train/test split colors, ignore colors) and is
color-blind-safe (Okabe-Ito family for arms, fixed L5 hues).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SLIDES = REPO / "outputs" / "slides"
FIG_DIR = SLIDES / "figures"
TAB_DIR = SLIDES / "tables"
ROOT = Path(os.environ.get("BCSS_ROOT", r"E:\Download Chrome\archive"))

# ---- palette -------------------------------------------------------------------------------
L5_NAMES = ["tumor", "stroma", "lymphocytic_infiltrate", "necrosis_or_debris", "other"]
PALETTE = {
    "tumor": "#D62728",
    "stroma": "#2CA02C",
    "lymphocytic_infiltrate": "#1F77B4",
    "necrosis_or_debris": "#FFBF00",
    "other": "#8C8C8C",
    "void": "#000000",       # ignore in masks
    "ignore_bar": "#D9D9D9",  # ignore in bars
    "train": "#1F77B4",
    "test": "#E76F51",
}
L5_COLORS = [PALETTE[n] for n in L5_NAMES]

# color-blind-safe per-arm colors (Okabe-Ito); consistent across every result figure
ARM_COLORS = {
    "unet_r34": "#7F7F7F",
    "segformer_b2": "#E69F00",
    "pfm_dec": "#009E73",
    "pfm_adapter": "#0072B2",
    "vitin_adapter": "#CC79A7",
    "pfm_lora": "#56B4E9",
    "dinov2_adapter": "#D55E00",
}
ARM_LABELS = {
    "unet_r34": "U-Net ResNet34 (full FT)",
    "segformer_b2": "SegFormer-B2 (full FT)",
    "pfm_dec": "Phikon frozen + decoder",
    "pfm_adapter": "Phikon frozen + CNN adapter",
    "vitin_adapter": "ViT-B ImageNet + CNN adapter",
    "pfm_lora": "Phikon + LoRA",
    "dinov2_adapter": "DINOv2 + CNN adapter",
}

FIGSIZE_WIDE = (12, 4)     # 3:1 single-row slides
FIGSIZE_TALL = (12, 6.75)  # 16:9

# exact target sizes (inches) for the final slide deck; figsize=(w, h) and no tight bbox
TARGET_SIZES = {
    "F1_sample_triplet": (12.1, 4.0),
    "F2a_site_gallery": (7.6, 5.3),
    "F3_class_distribution": (7.8, 5.4),
    "F4a_data_quality": (12.1, 4.0),
    "F4b_split_scheme": (12.1, 4.0),
    "R2_forest_plot": (7.2, 4.8),
    "R3_per_class_iou": (12.1, 4.6),
    "R4_site_heatmap": (12.1, 4.2),
    "R5_insite_vs_crosssite": (5.95, 4.2),
    "R6_ablation_bars": (5.95, 4.2),
    "R8_confusion_L5": (5.2, 5.0),
    "R9_label_space_lesson": (6.6, 4.4),
    "R7a_qualitative_random": (12.1, 5.2),
    "R7b_qualitative_worst": (12.1, 5.2),
}


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 14,
        "axes.titlesize": 14,
        "axes.labelsize": 14,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 14,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#E6E6E6",
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "savefig.dpi": 300,
        "figure.dpi": 100,
        "svg.fonttype": "none",
        "lines.linewidth": 2.0,
    })


def save(fig, name: str, also_svg: bool = True, tight: bool = False) -> list[str]:
    """Save figure as 300-dpi PNG (+ SVG) under outputs/slides/figures/.

    tight=False keeps the exact figsize (PNG = w*300 x h*300 px); the target-size figures
    rely on it, so their layout must fit inside figsize without bbox cropping.
    """
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = []
    kw = {"bbox_inches": "tight"} if tight else {}
    png = FIG_DIR / f"{name}.png"
    fig.savefig(png, dpi=300, **kw)
    out.append(str(png.relative_to(REPO)))
    if also_svg:
        svg = FIG_DIR / f"{name}.svg"
        fig.savefig(svg, **kw)
        out.append(str(svg.relative_to(REPO)))
    plt.close(fig)
    return out


def text_color_for(bg: str) -> str:
    r, g, b = to_rgb(bg)
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "black" if lum > 0.55 else "white"


def l5_groups_from_tsv(tsv: Path | None = None):
    """Return (code2name, valid_codes, class_names, code->l5group idx, ignore_codes) from the tsv."""
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from src.v2.labels import build_train_lut, class_names, load_codes, l5_groups, valid_codes

    tsv = tsv or (ROOT / "gtruth_codes_512.tsv")
    code2name, _ = load_codes(tsv)
    names = class_names(code2name)
    codes = valid_codes(code2name)
    groups = l5_groups(code2name)
    code2l5: dict[int, int] = {}
    for gi, g in enumerate(groups):
        for ci in g:
            code2l5[codes[ci]] = gi
    ignore_codes = [c for c, n in code2name.items() if n in ("outside_roi", "exclude")]
    return code2name, codes, names, code2l5, ignore_codes, build_train_lut


def load_core_cfg() -> dict:
    from src.v2.metrics import CORE_IDX, CORE_NAMES, CLASSES20, L5_NAMES as M_L5

    cfg = json.loads((REPO / "configs/core_classes.json").read_text())
    assert cfg["core_names"] == CORE_NAMES and cfg["classes"] == CLASSES20
    assert cfg["l5_names"] == M_L5
    return cfg


def ensure_dirs() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)


apply_style()
