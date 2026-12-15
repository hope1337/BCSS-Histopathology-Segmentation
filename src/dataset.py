"""PyTorch Datasets and Class-Aware Sampler for BCSS_256 and BCSS_512."""

import csv
import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from src.constants import IGNORE_INDEX, LUT_5CLS, TEST_INSTITUTES, VAL_INSTITUTES


class BCSS256Dataset(Dataset):
    """Clean 256x256 BCSS dataset built by scripts/build_bcss_256.py."""

    def __init__(self, root: str, split: str, transform=None, max_samples: int = None):
        assert split in ("train", "val", "test")
        self.root = root
        self.split = split
        self.transform = transform
        self.img_dir = os.path.join(root, split, "images")
        self.msk_dir = os.path.join(root, split, "masks")

        # Load metadata rows for this split (preserves institute/slide/class fractions)
        meta_path = os.path.join(root, "metadata.csv")
        self.records = []
        with open(meta_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["split"] == split:
                    self.records.append(row)

        if max_samples is not None:
            self.records = self.records[:max_samples]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        fn = rec["filename"]
        img = cv2.imread(os.path.join(self.img_dir, fn), cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(os.path.join(self.msk_dir, fn), cv2.IMREAD_GRAYSCALE)

        if self.transform is not None:
            aug = self.transform(image=img, mask=mask)
            img = aug["image"]
            mask = aug["mask"]

        if isinstance(img, np.ndarray):
            img = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0
        if isinstance(mask, np.ndarray):
            mask = torch.from_numpy(mask).long()
        else:
            mask = mask.long()

        return {
            "image": img,
            "mask": mask,
            "filename": fn,
            "institute": rec["institute"],
            "slide_id": rec["slide_id"],
            "parent_512": rec["parent_512"],
            "h": int(rec["h"]),
            "w": int(rec["w"]),
        }

    def build_class_aware_sampler(self, boost_necrosis: float = 1.5, boost_other: float = 1.5, boost_inflam: float = 0.5):
        """Upweight patches containing rare tissue classes (necrosis, other_tissue, inflammatory)."""
        weights = []
        for rec in self.records:
            p_inf = float(rec["pct_inflammatory"])
            p_nec = float(rec["pct_necrosis"])
            p_oth = float(rec["pct_other"])
            w = 1.0 + boost_inflam * (p_inf > 0.05) + boost_necrosis * (p_nec > 0.03) + boost_other * (p_oth > 0.02)
            weights.append(w)
        weights_t = torch.DoubleTensor(weights)
        return WeightedRandomSampler(weights_t, num_samples=len(weights), replacement=True)


class BCSS512Dataset(Dataset):
    """512x512 BCSS dataset using the EXACT same hospital split & 5-class LUT as BCSS_256.

    Enables a strictly controlled scientific comparison of 256x256 crop vs 512x512 full context
    (and multi-scale 256+512 ensembling on the exact same 6 hold-out test hospitals!).
    """

    def __init__(self, root: str, split: str, transform=None, min_valid_ratio: float = None):
        assert split in ("train", "val", "test")
        self.root = root
        self.split = split
        self.transform = transform

        if min_valid_ratio is None:
            min_valid_ratio = 0.05 if split in ("train", "val") else 0.0

        if split in ("train", "val"):
            self.img_dir = os.path.join(root, "train_512")
            self.msk_dir = os.path.join(root, "train_mask_512")
        else:
            self.img_dir = os.path.join(root, "val_512")
            self.msk_dir = os.path.join(root, "val_mask_512")

        self.records = []
        for fn in sorted(os.listdir(self.img_dir)):
            inst = fn[5:7]
            if split == "train" and (inst in VAL_INSTITUTES or inst in TEST_INSTITUTES):
                continue
            if split == "val" and inst not in VAL_INSTITUTES:
                continue
            if split == "test" and inst not in TEST_INSTITUTES:
                continue

            raw = cv2.imread(os.path.join(self.msk_dir, fn), cv2.IMREAD_GRAYSCALE)
            mapped = LUT_5CLS[raw]
            valid = mapped != IGNORE_INDEX
            v_cnt = int(valid.sum())
            v_ratio = v_cnt / (512 * 512)
            if v_cnt == 0 or v_ratio < min_valid_ratio:
                continue

            cls_cnts = np.bincount(mapped[valid], minlength=5)[:5] / v_cnt
            pts = fn.replace(".png", "").split("_")
            slide_id = "_".join(pts[:-3])
            self.records.append(
                {
                    "filename": fn,
                    "institute": inst,
                    "slide_id": slide_id,
                    "valid_ratio": v_ratio,
                    "pct_tumor": float(cls_cnts[0]),
                    "pct_stroma": float(cls_cnts[1]),
                    "pct_inflammatory": float(cls_cnts[2]),
                    "pct_necrosis": float(cls_cnts[3]),
                    "pct_other": float(cls_cnts[4]),
                }
            )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        fn = rec["filename"]
        img = cv2.imread(os.path.join(self.img_dir, fn), cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        raw = cv2.imread(os.path.join(self.msk_dir, fn), cv2.IMREAD_GRAYSCALE)
        mask = LUT_5CLS[raw]

        if self.transform is not None:
            aug = self.transform(image=img, mask=mask)
            img = aug["image"]
            mask = aug["mask"]

        if isinstance(img, np.ndarray):
            img = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0
        if isinstance(mask, np.ndarray):
            mask = torch.from_numpy(mask).long()
        else:
            mask = mask.long()

        return {
            "image": img,
            "mask": mask,
            "filename": fn,
            "institute": rec["institute"],
            "slide_id": rec["slide_id"],
        }

    def build_class_aware_sampler(self, boost_necrosis: float = 1.5, boost_other: float = 1.5, boost_inflam: float = 0.5):
        weights = []
        for rec in self.records:
            w = (
                1.0
                + boost_inflam * (rec["pct_inflammatory"] > 0.05)
                + boost_necrosis * (rec["pct_necrosis"] > 0.03)
                + boost_other * (rec["pct_other"] > 0.02)
            )
            weights.append(w)
        return WeightedRandomSampler(torch.DoubleTensor(weights), num_samples=len(weights), replacement=True)
