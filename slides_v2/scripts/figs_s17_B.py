"""Rebuild slides_v2/s17/s17_qualitative_B.{png,svg} with the real B checkpoints.

3 test cases (one tile from each of the first three test hospitals in B's order: E2, EW, GM;
tile selection = B's scripts/make_qualitative_comparison.py rule) x
(Image | GT 5-class | U-Net Exp1 | SegFormer Exp9 | Ensemble C [weights 0.30/0.25/0.20/0.125/0.125, TTA=1]).
Tiles are reconstructed from BCSS_512/val_512 (+ val_mask_512) with B's exact 2x2 crop, LUT_5CLS
and <valid>=0 test filter, so data/BCSS_256 is not needed.

Run:  python slides_v2/scripts/figs_s17_B.py
Writes: slides_v2/s17/s17_qualitative_B.{png,svg}, updates slides_v2/tables/figure_data_results.json
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.colors import to_rgb
from PIL import Image
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sv2_style as V  # noqa: E402  (A-style rcParams; writes under slides_v2)

B = V.B
ARC = V.ARCHIVE
sys.path.insert(0, str(B))
from src.constants import IGNORE_INDEX, IMAGENET_MEAN, IMAGENET_STD, LUT_5CLS, TEST_INSTITUTES  # noqa: E402
from src.engine import forward_with_tta  # noqa: E402
from src.models import build_model  # noqa: E402

FILENAME_RE = re.compile(r"^(TCGA-([A-Z0-9]{2})-([A-Z0-9]{4})-[^_]+_xmin\d+_ymin\d+_MPP-[^_]+)_(\d+)_(\d+)_size512\.png$")

ENS_C = [("exp10_ctx512_segformer_b4", 0.30), ("exp9_ctx512_segformer_b3_lovasz", 0.25),
         ("exp11_ctx512_upernet_convnext_b_lovasz", 0.20), ("exp6_segformer_mit_b3", 0.125),
         ("exp5_unetpp_convnext_s", 0.125)]
EXP1 = "exp1_baseline_unet_r34_ce"
EXP9 = "exp9_ctx512_segformer_b3_lovasz"

L5_COL = [V.COL["tumor"], V.COL["stroma"], V.COL["inflammatory"], V.COL["necrosis"], V.COL["other"]]
L5_RGB = np.array([to_rgb(c) for c in L5_COL], dtype=np.float32)
IGN_RGB = to_rgb("#000000")


def colour_l5(mask: np.ndarray) -> np.ndarray:
    rgb = np.zeros(mask.shape + (3,), dtype=np.float32)
    rgb[:] = IGN_RGB
    for k in range(5):
        rgb[mask == k] = L5_RGB[k]
    return rgb


def norm_tensor(rgb_uint8: np.ndarray) -> torch.Tensor:
    arr = rgb_uint8.astype(np.float32) / 255.0
    arr = (arr - np.array(IMAGENET_MEAN, np.float32)) / np.array(IMAGENET_STD, np.float32)
    return torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)


def select_cases():
    """Mirror B/scripts/make_qualitative_comparison.py selection and return the first 3 hospitals."""
    val_img = ARC / "BCSS_512/val_512"
    val_msk = ARC / "BCSS_512/val_mask_512"
    by_hosp = {}
    for fn in sorted(p.name for p in val_img.iterdir() if p.suffix.lower() == ".png"):
        m = FILENAME_RE.match(fn)
        if not m:
            continue
        slide_roi, inst, pat_code, h_str, w_str = m.groups()
        if inst not in TEST_INSTITUTES:
            continue
        h0, w0 = int(h_str), int(w_str)
        raw = np.asarray(Image.open(val_msk / fn).convert("L"), dtype=np.uint8)
        mapped = LUT_5CLS[raw]
        for dy in (0, 256):
            for dx in (0, 256):
                sub = mapped[dy:dy + 256, dx:dx + 256]
                valid = sub != IGNORE_INDEX
                vpx = int(valid.sum())
                if vpx == 0:
                    continue
                vr = vpx / (256 * 256)
                if vr < 0.85:
                    continue
                pcts = np.bincount(sub[valid], minlength=5)[:5] / vpx
                n_rich = int(sum(p >= 0.08 for p in pcts))
                score = n_rich * 10 + (1.0 if pcts[3] >= 0.10 else 0.0) + (1.0 if pcts[4] >= 0.08 else 0.0) - float(max(pcts))
                cand = {"filename": f"{slide_roi}_{h0 + dy}_{w0 + dx}_size256.png", "institute": inst,
                        "patient_id": f"TCGA-{inst}-{pat_code}", "parent_512": fn, "dy": dy, "dx": dx,
                        "h": h0 + dy, "w": w0 + dx, "valid_ratio": vr,
                        "pcts": [float(x) for x in pcts], "score": float(score)}
                if inst not in by_hosp or score > by_hosp[inst]["score"]:
                    by_hosp[inst] = cand
    hosp_sorted = sorted(by_hosp.keys())
    return [by_hosp[h] for h in hosp_sorted[:3]], hosp_sorted


@torch.no_grad()
def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    cases, hosp_order = select_cases()
    print("hospitals available:", hosp_order, "| chosen:", [c["institute"] for c in cases])

    # ---- load models (B's build_model + checkpoint['model_state_dict'])
    loaded = {}

    def load(exp: str):
        if exp in loaded:
            return loaded[exp]
        ck = torch.load(B / "runs" / exp / "best.pt", map_location=device, weights_only=False)
        cfg = ck["config"]
        m = build_model(cfg["arch"], cfg["encoder"], encoder_weights=None).to(device)
        m.load_state_dict(ck["model_state_dict"])
        m.eval()
        loaded[exp] = (m, cfg["dataset"])
        return loaded[exp]

    needed = list(dict.fromkeys([EXP1, EXP9] + [e for e, _ in ENS_C]))
    for e in needed:
        m, ds = load(e)
        print(f"loaded {e}: arch={type(m).__name__} dataset={ds}")

    val_img = ARC / "BCSS_512/val_512"
    wsum = sum(w for _, w in ENS_C)
    ens_w = [w / wsum for _, w in ENS_C]

    fig, axes = plt.subplots(3, 5, figsize=(12.1, 5.2))
    headers = ["Image", "Ground truth (5-class)", "U-Net Exp1", "SegFormer Exp9", "Ensemble C"]
    info_cases = []
    for r, c in enumerate(cases):
        p_fn = c["parent_512"]
        rgb512 = np.asarray(Image.open(val_img / p_fn).convert("RGB"), dtype=np.uint8)
        dy, dx = c["dy"], c["dx"]
        rgb256 = rgb512[dy:dy + 256, dx:dx + 256].copy()
        raw = np.asarray(Image.open(ARC / "BCSS_512/val_mask_512" / p_fn).convert("L"), dtype=np.uint8)
        gt256 = LUT_5CLS[raw][dy:dy + 256, dx:dx + 256].astype(np.int64)

        x256 = norm_tensor(rgb256).to(device)
        x512 = norm_tensor(rgb512).to(device)

        def prob_of(exp: str) -> torch.Tensor:
            m, ds = load(exp)
            if ds == "256":
                return forward_with_tta(m, x256, tta_views=1, amp_dtype=amp_dtype).float()[0]
            p = forward_with_tta(m, x512, tta_views=1, amp_dtype=amp_dtype).float()[0]
            return p[:, dy:dy + 256, dx:dx + 256]

        prob_base = prob_of(EXP1)
        prob_seg = prob_of(EXP9)
        prob_ens = None
        for (e, _), w in zip(ENS_C, ens_w):
            pe = prob_of(e) * w
            prob_ens = pe if prob_ens is None else prob_ens + pe
        pred_base = prob_base.argmax(0).cpu().numpy()
        pred_seg = prob_seg.argmax(0).cpu().numpy()
        pred_ens = prob_ens.argmax(0).cpu().numpy()

        valid = gt256 != IGNORE_INDEX
        acc = lambda pr: float((pr[valid] == gt256[valid]).mean())
        info_cases.append({"filename": c["filename"], "parent_512": p_fn, "institute": c["institute"],
                           "patient_id": c["patient_id"], "dy": dy, "dx": dx,
                           "valid_ratio": round(c["valid_ratio"], 4),
                           "acc_unet_exp1": round(100 * acc(pred_base), 2),
                           "acc_segformer_exp9": round(100 * acc(pred_seg), 2),
                           "acc_ensemble_C": round(100 * acc(pred_ens), 2)})
        print(c["institute"], c["patient_id"], "acc:", round(100 * acc(pred_base), 1),
              round(100 * acc(pred_seg), 1), round(100 * acc(pred_ens), 1))

        panels = [rgb256.astype(np.float32) / 255.0, colour_l5(gt256),
                  colour_l5(pred_base), colour_l5(pred_seg), colour_l5(pred_ens)]
        for k, ax in enumerate(axes[r]):
            ax.imshow(panels[k], aspect="equal")
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_xlabel(headers[k], fontsize=14)
            if k == 0:
                ax.set_ylabel(f"Hosp {c['institute']}\n{c['patient_id']}", fontsize=14)
    fig.subplots_adjust(left=0.13, right=0.995, top=0.94, bottom=0.06, wspace=0.05, hspace=0.30)
    files = V.save(fig, "s17/s17_qualitative_B")

    out = V.TAB / "figure_data_results.json"
    data = json.loads(out.read_text())
    data["s17_qualitative_B"] = {
        "files": files, "status": "OK (rendered from B checkpoints)",
        "source": "B runs/{exp1,exp9,exp10,exp11,exp6,exp5}/best.pt + BCSS_512/val_512 (+ val_mask_512) via B's 2x2 crop / LUT_5CLS / <valid>=0 test filter",
        "selection": "B's make_qualitative_comparison.py rule (per hospital, valid_ratio>=0.85, richest-class tile); first 3 hospitals in B's sorted order (E2, EW, GM)",
        "ensemble": {"members": [e for e, _ in ENS_C], "weights": [w for _, w in ENS_C], "tta": 1},
        "cases": info_cases,
        "headers": headers,
        "palette": "slides_v2 palette (tumor #D62728, stroma #2CA02C, inflammatory #1F77B4, necrosis #FFBF00, other #8C8C8C, ignored black)",
    }
    out.write_text(json.dumps(data, indent=1, default=str))
    print("wrote", files, "and updated", out)


if __name__ == "__main__":
    main()
