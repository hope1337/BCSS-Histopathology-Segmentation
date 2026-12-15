"""v2 dataset: 512 tiles, random 384 crop for training, full tile for evaluation.

Differences from v1 (deliberate): ignore_index 255, per-backbone normalisation, HED/colour jitter
toggle, fully-ignored patches dropped by the split builder (not here).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .labels import IGNORE, build_train_lut, load_codes

NORM = {
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "half": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
}

# Ruifrok & Johnston H&E stain matrix (OD space)
HED_M = np.array([[0.650, 0.704, 0.286],
                  [0.268, 0.570, 0.776],
                  [0.711, 0.423, 0.561]], dtype=np.float32)
HED_IM = np.linalg.inv(HED_M)


class BCSSv2(Dataset):
    def __init__(self, root: Path, names: list[str], split: str, tsv: Path,
                 img_size: int = 512, crop: int | None = 384, train: bool = False,
                 aug: dict | None = None, norm: str = "imagenet", seed: int = 0):
        self.root = Path(root)
        self.names = names
        self._train_set = set(p.name for p in (self.root / "BCSS_512/train_512").iterdir())
        self._is_train = np.array([n in self._train_set for n in names])
        self.lut = build_train_lut(load_codes(tsv)[0])
        self.img_size = img_size
        self.crop = crop if train else None
        self.train = train
        self.aug = aug or {}
        self.mean = np.array(NORM[norm][0], dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array(NORM[norm][1], dtype=np.float32).reshape(1, 1, 3)
        self.seed = seed
        self.epoch = 0
        self.step = 0

    def _paths(self, i: int) -> tuple[Path, Path]:
        sub = "train" if self._is_train[i] else "val"
        n = self.names[i]
        return (self.root / f"BCSS_512/{sub}_512" / n, self.root / f"BCSS_512/{sub}_mask_512" / n)

    def __len__(self) -> int:
        return len(self.names)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _hed(self, img: np.ndarray, rng: np.random.RandomState, sigma: float) -> np.ndarray:
        od = -np.log(np.clip(img, 1e-3, 1.0))
        stains = od.reshape(-1, 3) @ HED_IM
        stains = stains * (1.0 + rng.normal(0, sigma, size=3).astype(np.float32))
        od2 = np.clip(stains @ HED_M.T, 0, 6)
        return np.exp(-od2).reshape(img.shape).astype(np.float32)

    def _aug(self, img: np.ndarray, mask: np.ndarray, rng: np.random.RandomState):
        if self.aug.get("hflip") and rng.rand() < self.aug["hflip"]:
            img, mask = img[:, ::-1], mask[:, ::-1]
        if self.aug.get("vflip") and rng.rand() < self.aug["vflip"]:
            img, mask = img[::-1, :], mask[::-1, :]
        if self.aug.get("rot90") and rng.rand() < self.aug["rot90"]:
            k = int(rng.randint(1, 4))
            img, mask = np.rot90(img, k), np.rot90(mask, k)
        img, mask = np.ascontiguousarray(img), np.ascontiguousarray(mask)
        if self.aug.get("hed", 0) > 0:
            img = self._hed(img, rng, float(self.aug["hed"]))
        j = float(self.aug.get("color", 0))
        if j > 0:
            img = img * rng.uniform(1 - j, 1 + j)
            m = img.mean(axis=(0, 1), keepdims=True)
            img = (img - m) * rng.uniform(1 - j, 1 + j) + m
            img = np.clip(img, 0.0, 1.0)
        if self.aug.get("crop") and img.shape[0] > self.crop:
            top = int(rng.randint(0, img.shape[0] - self.crop + 1))
            left = int(rng.randint(0, img.shape[1] - self.crop + 1))
            img = img[top:top + self.crop, left:left + self.crop]
            mask = mask[top:top + self.crop, left:left + self.crop]
        return img, mask

    def __getitem__(self, i: int):
        name = self.names[i]
        img_p, mask_p = self._paths(i)
        img = np.asarray(Image.open(img_p).convert("RGB"), dtype=np.float32) / 255.0
        mask = self.lut[np.asarray(Image.open(mask_p).convert("L"), dtype=np.int64)]
        if self.train:
            rng = np.random.RandomState((self.seed * 1_000_003 + self.epoch * 7919 + i) % (2 ** 31 - 1))
            img, mask = self._aug(img, mask, rng)
        t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)
        m = torch.from_numpy(np.ascontiguousarray(mask))
        if t.shape[-1] != self.img_size:
            t = F.interpolate(t[None], size=(self.img_size, self.img_size), mode="bilinear",
                              align_corners=False, antialias=True)[0]
            m = F.interpolate(m[None, None].float(), size=(self.img_size, self.img_size), mode="nearest")[0, 0].long()
        t = (t.permute(1, 2, 0).numpy() - self.mean) / self.std
        return {"image": torch.from_numpy(np.ascontiguousarray(t)).permute(2, 0, 1).float(),
                "mask": m, "idx": i}


def loader(ds: BCSSv2, batch_size: int, workers: int, shuffle: bool, drop_last: bool) -> DataLoader:
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      pin_memory=True, drop_last=drop_last, persistent_workers=workers > 0,
                      prefetch_factor=2 if workers > 0 else None)
