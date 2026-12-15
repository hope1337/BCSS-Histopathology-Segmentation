"""Histopathology-specific augmentations (D4 symmetry + HED Stain Jitter) using Albumentations."""

import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2

from src.constants import IGNORE_INDEX, IMAGENET_MEAN, IMAGENET_STD

# Ruifrok & Johnston (2001) standard H&E optical density stain matrix (rows: H, E, Residual)
_HE_MATRIX = np.array(
    [
        [0.650, 0.704, 0.286],
        [0.072, 0.990, 0.105],
        [0.268, 0.570, 0.776],
    ],
    dtype=np.float32,
)
_HE_MATRIX = _HE_MATRIX / np.linalg.norm(_HE_MATRIX, axis=1, keepdims=True)
_HE_INV = np.linalg.inv(_HE_MATRIX)


class HEDStainJitter(A.ImageOnlyTransform):
    """Perturb Hematoxylin & Eosin stain concentrations in Optical Density space.

    Directly simulates cross-hospital H&E staining intensity & hue shifts without creating
    unrealistic colors (unlike unconstrained RGB/HSV jitter).
    """

    def __init__(self, alpha_range=0.15, beta_range=0.05, p=0.7):
        super().__init__(p=p)
        self.alpha_range = alpha_range
        self.beta_range = beta_range

    def apply(self, img, alpha=None, beta=None, **params):
        # img: uint8 HxWx3 RGB -> Optical Density OD = -log10((I + 1) / 256)
        od = -np.log10(np.clip(img.astype(np.float32) + 1.0, 1.0, 256.0) / 256.0)
        hed = od @ _HE_INV
        hed = hed * alpha[None, None, :] + beta[None, None, :]
        od_aug = np.maximum(hed @ _HE_MATRIX, 0.0)
        rgb_aug = 256.0 * np.power(10.0, -od_aug) - 1.0
        return np.clip(rgb_aug, 0, 255).astype(np.uint8)

    def get_params(self):
        alpha = np.random.uniform(1.0 - self.alpha_range, 1.0 + self.alpha_range, size=(3,)).astype(np.float32)
        beta = np.random.uniform(-self.beta_range, self.beta_range, size=(3,)).astype(np.float32)
        # Keep residual channel perturbation mild
        alpha[2] = np.random.uniform(0.95, 1.05)
        beta[2] = np.random.uniform(-0.02, 0.02)
        return {"alpha": alpha, "beta": beta}


def get_transforms(aug_mode: str = "histopath", split: str = "train"):
    """Build Albumentations pipeline.

    aug_mode:
      - 'none'      : only normalization (used for sanity overfit & val/test)
      - 'basic'     : D4 dihedral symmetry (HFlip, VFlip, RandomRotate90)
      - 'histopath' : D4 + mild Affine/Scale + HED Stain Jitter + gentle Brightness/Contrast + mild Blur
    """
    norm = [
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ]

    if split != "train" or aug_mode == "none":
        return A.Compose(norm)

    if aug_mode == "basic":
        return A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                *norm,
            ]
        )

    if aug_mode == "histopath":
        return A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.Affine(
                    scale=(0.90, 1.10),
                    translate_percent=(-0.05, 0.05),
                    rotate=(-20, 20),
                    interpolation=cv2.INTER_LINEAR,
                    mask_interpolation=cv2.INTER_NEAREST,
                    border_mode=cv2.BORDER_CONSTANT,
                    fill=255,
                    fill_mask=IGNORE_INDEX,
                    p=0.4,
                ),
                HEDStainJitter(alpha_range=0.15, beta_range=0.05, p=0.7),
                A.RandomBrightnessContrast(brightness_limit=0.12, contrast_limit=0.12, p=0.4),
                A.OneOf(
                    [
                        A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                        A.GaussNoise(std_range=(0.01, 0.03), p=1.0),
                    ],
                    p=0.15,
                ),
                *norm,
            ]
        )

    raise ValueError(f"Unknown aug_mode: {aug_mode}")
