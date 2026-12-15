"""Qualitative panels for the best arm: 6 random + 3 worst cases (fixed seed), S2 test split."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.v2 import data as D
from src.v2.labels import IGNORE, build_train_lut, load_codes
from src.v2.metrics import CLASSES20, all_metrics
from src.v2.models import build

ROOT = Path(r"E:\Download Chrome\archive")
OUT = REPO / "outputs/v2"
RUN = OUT / "runs/T0.2_segformer_b2_S2f0_s0"

PALETTE = np.array([
    [0, 0, 0], [230, 25, 75], [60, 180, 75], [67, 99, 216], [245, 130, 49], [145, 30, 180],
    [66, 212, 244], [240, 50, 230], [191, 239, 69], [250, 190, 212], [70, 153, 144],
    [220, 190, 255], [154, 99, 36], [255, 250, 200], [128, 0, 0], [170, 255, 195],
    [128, 128, 0], [255, 216, 177], [0, 0, 117], [169, 169, 169]], dtype=np.uint8)


def main() -> None:
    meta = json.loads((RUN / "metrics.json").read_text())
    cfg = meta["config"]
    code2name, _ = load_codes(ROOT / "gtruth_codes_512.tsv")
    lut = build_train_lut(code2name)
    s2 = json.loads((REPO / "splits/S2.json").read_text())
    names = s2["test"]
    device = "cuda"
    model = build(cfg["arm"], 20, {}).to(device)
    ck = torch.load(RUN / "final.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()
    ds = D.BCSSv2(ROOT, names, "test_final", ROOT / "gtruth_codes_512.tsv", img_size=512, crop=None,
                  train=False, norm=cfg["norm"])
    loader = D.loader(ds, 8, 3, shuffle=False, drop_last=False)
    per_image, preds = [], {}
    idx = 0
    with torch.inference_mode():
        for batch in loader:
            x = batch["image"].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            pred = logits.float().argmax(1).cpu().numpy().astype(np.uint8)
            y = batch["mask"].numpy()
            for i in range(pred.shape[0]):
                m = np.zeros((20, 20), dtype=np.int64)
                g = y[i].ravel(); p = pred[i].ravel()
                keep = (g != IGNORE) & (g >= 0) & (g < 20)
                if keep.any():
                    m += np.bincount(g[keep] * 20 + p[keep], minlength=400).reshape(20, 20)
                per_image.append(m)
                preds[names[idx]] = pred[i]
                idx += 1
    pm = pd.DataFrame({"name": names}).merge(pd.read_csv(OUT / "patch_meta.csv")[["name", "case", "site"]], on="name")
    mats = np.stack(per_image)
    case_rows = []
    for case in sorted(pm.case.unique()):
        sel = pm.case.values == case
        r = all_metrics(mats[sel].sum(0))
        case_rows.append({"case": case, "miou_core": r["core_miou"], "n": int(sel.sum())})
    cd = pd.DataFrame(case_rows).sort_values("miou_core")
    worst_case = cd.iloc[0]["case"]
    print("best-arm S2 CORE mIoU:", round(all_metrics(mats.sum(0))["core_miou"], 4))
    print("3 worst cases:\n", cd.head(3).to_string(index=False))

    rng = np.random.RandomState(0)
    valid_names = [n for n in names if mats[names.index(n)].sum() > 0]
    rand6 = list(rng.choice(valid_names, size=6, replace=False))
    worst_names = list(pm[pm.case == worst_case].name)
    worst3 = [n for n in worst_names if mats[names.index(n)].sum() > 0][:3]
    picks = rand6 + worst3
    tags = ["random"] * 6 + [f"worst case {worst_case}"] * 3

    fig, axes = plt.subplots(9, 3, figsize=(10.5, 27))
    for r, nm in enumerate(picks):
        img = np.asarray(Image.open(ROOT / "BCSS_512/val_512" / nm).convert("RGB"))
        gt = lut[np.asarray(Image.open(ROOT / "BCSS_512/val_mask_512" / nm).convert("L"), dtype=np.int64)]
        pr = preds[nm].astype(np.int64)
        gt_vis = np.where(gt == IGNORE, 0, gt + 1)
        pr_vis = pr + 1
        axes[r, 0].imshow(img); axes[r, 0].set_title(f"{tags[r]}  {nm.split('_xmin')[0]}", fontsize=7)
        axes[r, 1].imshow(PALETTE[gt_vis % 20]); axes[r, 1].set_title("ground truth", fontsize=7)
        axes[r, 2].imshow(PALETTE[pr_vis % 20]); axes[r, 2].set_title("prediction (SegFormer-B2 S2 s0)", fontsize=7)
        for c in range(3):
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
    fig.tight_layout()
    fig.savefig(OUT / "figures/qualitative_best_arm.png", dpi=110, bbox_inches="tight")
    print("wrote", OUT / "figures/qualitative_best_arm.png")


if __name__ == "__main__":
    main()
