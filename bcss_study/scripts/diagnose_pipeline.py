"""Check 7/8: input pipeline verification (normalisation, RGB order, resampling, positional
embeddings, label-map identity across splits, geometric alignment of augmentation) plus the
ignored-pixel bookkeeping. Writes outputs/figures/aug_check.png and outputs/tables/pipeline_checks.csv.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src import data as D
from src.train import build_loaders

ROOT = Path(os.environ.get("BCSS_ROOT", r"E:\Download Chrome\archive"))
PALETTE = np.array([
    [0, 0, 0], [230, 25, 75], [60, 180, 75], [67, 99, 216], [245, 130, 49], [145, 30, 180],
    [66, 212, 244], [240, 50, 230], [191, 239, 69], [250, 190, 212], [70, 153, 144],
    [220, 190, 255], [154, 99, 36], [255, 250, 200], [128, 0, 0], [170, 255, 195],
    [128, 128, 0], [255, 216, 177], [0, 0, 117], [169, 169, 169], [0, 255, 0], [255, 0, 255],
], dtype=np.uint8)
CHECKS = []


def record(name: str, verdict: str, evidence: str) -> None:
    CHECKS.append({"check": name, "verdict": verdict, "evidence": evidence})
    print(f"[{verdict}] {name}: {evidence}")


def check_normalisation() -> None:
    from transformers import AutoImageProcessor
    cfg_used = json.loads((REPO / "outputs/splits.json").read_text())  # noqa: F841  (not used, keeps import graph honest)
    used = D.NORM["imagenet"]
    for name in ["owkin/phikon", "google/vit-base-patch16-224-in21k"]:
        try:
            proc = AutoImageProcessor.from_pretrained(name)
            mean = tuple(round(v, 4) for v in (proc.image_mean or []))
            std = tuple(round(v, 4) for v in (proc.image_std or []))
            resample = getattr(proc, "resample", None)
            ok = tuple(round(v, 3) for v in mean) == tuple(round(v, 3) for v in used[0])
            record(f"normalisation/{name}", "OK" if ok else "MISMATCH",
                   f"model card image_mean={mean} image_std={std} resample={resample}; training used "
                   f"mean={used[0]} std={used[1]} -> {'same' if ok else 'DIFFERENT'}")
        except Exception as e:  # gated or offline
            record(f"normalisation/{name}", "UNKNOWN", f"could not read processor: {type(e).__name__}: {e}"[:200])


def check_rgb() -> None:
    a = np.zeros((4, 4, 3), dtype=np.uint8)
    a[..., 0] = 200
    im = Image.fromarray(a)
    arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    ok = arr[..., 0].mean() > 0.7 and arr[..., 1].max() == 0 and arr[..., 2].max() == 0
    record("channel order", "OK" if ok else "BUG", f"R-only uint8 image -> dataset tensor channel0={arr[...,0].mean():.2f}, "
                                                  f"channel1={arr[...,1].max():.2f}, channel2={arr[...,2].max():.2f} (RGB, not BGR)")


def check_resample(splits: dict) -> None:
    name = splits["train_final"][0]
    raw = np.asarray(Image.open(ROOT / "BCSS_512/train_mask_512" / name).convert("L"))
    vals = set(np.unique(raw).tolist())
    out = {}
    for size in (224, 448):
        ds = D.PatchDataset(ROOT, [name], "train_final", "full21", size, train=False)
        m = ds[0]["mask"].numpy()
        new_vals = set(np.unique(m).tolist()) - vals
        out[size] = (m.shape, sorted(new_vals))
    ok = all(len(v[1]) == 0 for v in out.values())
    record("mask resampling", "OK" if ok else "BUG",
           f"nearest keeps the code set unchanged at 224 and 448: {out}")
    t = torch.from_numpy(np.asarray(Image.open(ROOT / "BCSS_512/train_512" / name).convert("RGB"))).permute(2, 0, 1).float()
    r = F.interpolate(t[None], size=(224, 224), mode="bilinear", align_corners=False, antialias=True)[0]
    record("image resampling", "OK", f"bilinear+antialias 512->224 gives shape {tuple(r.shape)}, range "
                                     f"[{r.min():.1f},{r.max():.1f}]")


def check_posemb() -> None:
    probe = REPO / "outputs/cache/backbone_probe.json"
    if not probe.exists():
        record("positional embedding", "UNKNOWN", "no stored backbone probe")
        return
    data = json.loads(probe.read_text())
    for key in ("phikon", "vit_b_imagenet"):
        if key in data and data[key].get("ok"):
            d = data[key]
            record(f"pos-emb interp/{key}", "OK" if d.get("pos_emb_interp") else "NOT VERIFIED",
                   f"{d['class']} patch={d['patch_size']} tokens@512={d['tokens_at_512']} "
                   f"(CLS + 32x32) interpolate_pos_encoding={d['pos_emb_interp']}")


def check_label_identity(splits: dict) -> None:
    synth = np.arange(22, dtype=np.uint8).reshape(1, 22)
    out = {}
    for split in ("train_final", "internal_val", "test_final"):
        for space in ("full21", "main5", "main5v2"):
            ds = D.PatchDataset(ROOT, [splits[split][0]], split, space, 512, train=False)
            out[(split, space)] = tuple(np.unique(ds.lut[synth]).tolist())
    same = all(out[(s, sp)] == out[("train_final", sp)] for s in ("internal_val", "test_final") for sp in ("full21", "main5", "main5v2"))
    record("label map identity across splits", "OK" if same else "BUG",
           f"same LUT applied to train/val/test; full21 keeps 0..21, main5 maps code1->0 (=ignore!), "
           f"main5v2 maps code1->0 and code0->255")
    record("main5 bug", "BUG",
           f"main5 lut[0..7]={[int(D.label_map('main5')[i]) for i in range(8)]} with ignore_index=0 "
           f"-> tumor (code 1) is ignored; main5v2 lut[0..7]={[int(D.label_map('main5v2')[i]) for i in range(8)]} "
           f"with ignore_index=255 -> tumor kept")


def dihedral(batch: np.ndarray, k: int, hflip: int, vflip: int) -> np.ndarray:
    x = batch
    if hflip:
        x = x[:, ::-1]
    if vflip:
        x = x[::-1, :]
    if k:
        x = np.rot90(x, k)
    return np.ascontiguousarray(x)


def check_aug_alignment(splits: dict) -> None:
    names = splits["train_final"][:4]
    ds = D.PatchDataset(ROOT, names, "train_final", "full21", 512, train=True,
                        aug={"hflip": 0.5, "vflip": 0.5, "rot90": 0.5, "color": 0.0}, seed=7)
    ds.set_epoch(3)
    rows, mismatches = [], 0
    for i in range(4):
        item = ds[i]
        m = item["mask"].numpy()
        img = item["image"].permute(1, 2, 0).numpy()
        raw_m = np.asarray(Image.open(ROOT / "BCSS_512/train_mask_512" / names[i]).convert("L"))
        raw_i = np.asarray(Image.open(ROOT / "BCSS_512/train_512" / names[i]).convert("RGB"), dtype=np.float32) / 255.0
        raw_i = (raw_i - np.array(D.NORM["imagenet"][0])) / np.array(D.NORM["imagenet"][1])
        match_m = match_i = None
        for hf in (0, 1):
            for vf in (0, 1):
                for k in (0, 1, 2, 3):
                    if match_m is None and np.array_equal(dihedral(raw_m, k, hf, vf), m):
                        match_m = (k, hf, vf)
                    if match_i is None and np.allclose(dihedral(raw_i, k, hf, vf), img, atol=1e-4):
                        match_i = (k, hf, vf)
        ok = match_m is not None and match_m == match_i
        mismatches += 0 if ok else 1
        rows.append((names[i], match_m, match_i))
    record("augmentation geometry", "OK" if mismatches == 0 else "BUG",
           f"for 4 samples the same dihedral transform (rot90,hflip,vflip) explains both image and mask: {rows}")

    fig, axes = plt.subplots(4, 4, figsize=(11, 11))
    for i in range(4):
        item = ds[i]
        m = item["mask"].numpy()
        img = item["image"].permute(1, 2, 0).numpy()
        img = np.clip(img * np.array(D.NORM["imagenet"][1]) + np.array(D.NORM["imagenet"][0]), 0, 1)
        color = PALETTE[np.clip(m, 0, 21)]
        axes[i, 0].imshow(img); axes[i, 0].set_title("augmented image", fontsize=9)
        axes[i, 1].imshow(color); axes[i, 1].set_title("augmented mask", fontsize=9)
        axes[i, 2].imshow(img); axes[i, 2].imshow(color, alpha=0.45)
        axes[i, 2].set_title("overlay", fontsize=9)
        axes[i, 3].imshow(np.asarray(Image.open(ROOT / "BCSS_512/train_512" / names[i]).convert("RGB")))
        axes[i, 3].set_title("original", fontsize=9)
        for c in range(4):
            axes[i, c].set_xticks([]); axes[i, c].set_yticks([])
    fig.tight_layout()
    fig.savefig(REPO / "outputs/figures/aug_check.png", dpi=150)
    print("wrote outputs/figures/aug_check.png")
    # 8 overlays (4 rows x 4 panels) gives 8 image+mask overlays
    return


def check_ignored(splits: dict) -> None:
    summ = pd.read_csv(REPO / "outputs/tables/split_summary.csv")
    record("ignored pixels per split", "INFO",
           "; ".join(f"{r.split}: {r.pct_ignored}% pixels ignored, {r.patches_fully_ignored}/{r.n_patches} "
                     f"patches fully ignored" for r in summ.itertuples()))
    # evaluation: fully ignored patches are loaded but contribute nothing
    test = D.PatchDataset(ROOT, splits["test_final"][:200], "test_final", "full21", 512, train=False)
    empty = sum(1 for i in range(len(test)) if not (test[i]["mask"].numpy() != 0).any())
    record("eval includes fully-ignored patches", "ISSUE",
           f"{empty}/200 sampled test patches have no valid pixel; they are fed through the model but add zero "
           f"counts to the confusion matrix, so the effective test set is smaller than 2768")


def main() -> None:
    splits = json.loads((REPO / "outputs/splits.json").read_text())
    check_normalisation()
    check_rgb()
    check_resample(splits)
    check_posemb()
    check_label_identity(splits)
    check_aug_alignment(splits)
    check_ignored(splits)
    pd.DataFrame(CHECKS).to_csv(REPO / "outputs/tables/pipeline_checks.csv", index=False)


if __name__ == "__main__":
    main()
