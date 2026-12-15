"""Dataset, label spaces and augmentation for BCSS patches."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

MAIN5_CODES = [1, 2, 3, 4]  # tumor, stroma, lymphocytic_infiltrate, necrosis_or_debris
MAIN5_NAMES = ["tumor", "stroma", "lymphocytic_infiltrate", "necrosis_or_debris", "other"]
FULL21_NAMES = [
    "outside_roi", "tumor", "stroma", "lymphocytic_infiltrate", "necrosis_or_debris",
    "glandular_secretions", "blood", "exclude", "metaplasia_NOS", "fat", "plasma_cells",
    "other_immune_infiltrate", "mucoid_material", "normal_acinus_or_duct", "lymphatics",
    "undetermined", "nerve", "skin_adnexa", "blood_vessel", "angioinvasion", "dcis", "other",
]

SPACES = {
    "full21": {"n_classes": 22, "ignore_index": 0, "names": FULL21_NAMES},
    "main5": {"n_classes": 5, "ignore_index": 0, "names": MAIN5_NAMES},
    # corrected 5-class space: index 0 is tumor, outside_roi is 255 so it never collides with a class
    "main5v2": {"n_classes": 5, "ignore_index": 255, "names": MAIN5_NAMES},
}

NORM = {
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "half": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
}


def label_map(label_space: str) -> np.ndarray:
    lut = np.zeros(256, dtype=np.int64)
    if label_space == "full21":
        lut[:22] = np.arange(22)
    elif label_space == "main5":
        lut[:] = 4
        for new, code in enumerate(MAIN5_CODES):
            lut[code] = new
        lut[0] = 0
    elif label_space == "main5v2":
        lut[:] = 4
        for new, code in enumerate(MAIN5_CODES):
            lut[code] = new
        lut[0] = 255  # outside_roi -> ignore, never a class index
    else:
        raise ValueError(label_space)
    return lut


def resolve_dirs(root: Path, split: str) -> tuple[Path, Path]:
    if split == "test_final":
        return root / "BCSS_512/val_512", root / "BCSS_512/val_mask_512"
    return root / "BCSS_512/train_512", root / "BCSS_512/train_mask_512"


class PatchDataset(Dataset):
    def __init__(self, root: str | Path, names: list[str], split: str, label_space: str,
                 img_size: int, train: bool, aug: dict | None = None,
                 norm: str = "imagenet", seed: int = 0):
        self.root = Path(root)
        self.img_dir, self.mask_dir = resolve_dirs(self.root, split)
        self.names = names
        self.lut = label_map(label_space)
        self.n_classes = SPACES[label_space]["n_classes"]
        self.img_size = img_size
        self.train = train
        self.aug = aug or {}
        self.mean = np.array(NORM[norm][0], dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array(NORM[norm][1], dtype=np.float32).reshape(1, 1, 3)
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.names)

    def _augment(self, img: np.ndarray, mask: np.ndarray, rng: np.random.RandomState):
        if self.aug.get("hflip", 0) and rng.rand() < self.aug["hflip"]:
            img, mask = img[:, ::-1], mask[:, ::-1]
        if self.aug.get("vflip", 0) and rng.rand() < self.aug["vflip"]:
            img, mask = img[::-1, :], mask[::-1, :]
        if self.aug.get("rot90", 0) and rng.rand() < self.aug["rot90"]:
            k = int(rng.randint(1, 4))
            img, mask = np.rot90(img, k), np.rot90(mask, k)
        img = np.ascontiguousarray(img)
        mask = np.ascontiguousarray(mask)
        j = self.aug.get("color", 0)
        if j > 0:
            img = img * rng.uniform(1 - j, 1 + j)                       # brightness
            m = img.mean(axis=(0, 1), keepdims=True)
            img = (img - m) * rng.uniform(1 - j, 1 + j) + m              # contrast
            gray = (img @ np.array([0.299, 0.587, 0.114], dtype=np.float32))[..., None]
            img = gray + (img - gray) * rng.uniform(1 - j, 1 + j)        # saturation
            img = np.clip(img, 0.0, 1.0)
        return img, mask

    def __getitem__(self, idx: int):
        name = self.names[idx]
        img = np.asarray(Image.open(self.img_dir / name).convert("RGB"), dtype=np.float32) / 255.0
        mask = np.asarray(Image.open(self.mask_dir / name).convert("L"), dtype=np.int64)
        mask = self.lut[np.clip(mask, 0, 255)]

        if self.train:
            rng = np.random.RandomState((self.seed * 100003 + self.epoch * 7919 + idx) % (2 ** 31 - 1))
            img, mask = self._augment(img, mask, rng)

        t = torch.from_numpy(img).permute(2, 0, 1)
        m = torch.from_numpy(mask)
        if t.shape[-1] != self.img_size:
            t = F.interpolate(t[None], size=(self.img_size, self.img_size), mode="bilinear",
                              align_corners=False, antialias=True)[0]
            m = F.interpolate(m[None, None].float(), size=(self.img_size, self.img_size),
                              mode="nearest")[0, 0].long()
        t = (t.permute(1, 2, 0).numpy() - self.mean) / self.std
        t = torch.from_numpy(np.ascontiguousarray(t)).permute(2, 0, 1).float()
        return {"image": t, "mask": m, "idx": idx}


def make_loader(ds: PatchDataset, batch_size: int, num_workers: int, shuffle: bool,
                drop_last: bool = False) -> DataLoader:
    return DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
        pin_memory=True, drop_last=drop_last, persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )


def load_splits(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
