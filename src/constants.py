"""Shared constants for BCSS 5-class histopathology semantic segmentation."""

import numpy as np

NUM_CLASSES = 5
IGNORE_INDEX = 255
CLASS_NAMES = ["tumor", "stroma", "inflammatory", "necrosis", "other_tissue"]
CLASS_LABELS_DISPLAY = ["Tumor", "Stroma", "Inflammatory", "Necrosis", "Other"]

# Exact hospital-level (TSS) split — 0% overlap across train / val / test
VAL_INSTITUTES = {"C8", "AN", "A8", "A1"}
TEST_INSTITUTES = {"E2", "EW", "GM", "LL", "OL", "S3"}

# Raw BCSS (0..21) -> {0..4, 255}
LUT_5CLS = np.array(
    [
        255,  # 0: outside_roi
        0,    # 1: tumor
        1,    # 2: stroma
        2,    # 3: lymphocytic_infiltrate
        3,    # 4: necrosis_or_debris
        4,    # 5: glandular_secretions
        4,    # 6: blood
        255,  # 7: exclude
        4,    # 8: metaplasia_NOS
        4,    # 9: fat
        2,    # 10: plasma_cells
        2,    # 11: other_immune_infiltrate
        4,    # 12: mucoid_material
        4,    # 13: normal_acinus_or_duct
        4,    # 14: lymphatics
        255,  # 15: undetermined
        4,    # 16: nerve
        4,    # 17: skin_adnexa
        4,    # 18: blood_vessel
        0,    # 19: angioinvasion
        0,    # 20: dcis
        4,    # 21: other
    ],
    dtype=np.uint8,
)

# ImageNet normalization stats (standard for pretrained encoders)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Train-only RGB stats on BCSS_256
BCSS_MEAN = (0.718222, 0.494312, 0.679157)
BCSS_STD = (0.197756, 0.232518, 0.175041)

# Sqrt inverse frequency weights computed strictly on train split
SQRT_INV_CLASS_WEIGHTS = [0.4917, 0.5331, 0.8970, 1.1743, 1.9040]
INV_CLASS_WEIGHTS = [0.2418, 0.2842, 0.8046, 1.3790, 3.6252]

# Visualization RGB palette
PALETTE_RGB = {
    0: (220, 38, 38),    # Tumor (Red)
    1: (16, 185, 129),   # Stroma (Emerald Green)
    2: (37, 99, 235),    # Inflammatory (Royal Blue)
    3: (245, 158, 11),   # Necrosis (Amber/Orange)
    4: (236, 72, 153),   # Other tissue (Pink)
    255: (35, 35, 35),   # Ignore (Dark Gray)
}


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    """Convert HxW class-ID mask into HxWx3 RGB uint8 image."""
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for k, col in PALETTE_RGB.items():
        rgb[mask == k] = col
    return rgb
