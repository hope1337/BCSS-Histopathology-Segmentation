"""Generate publication-grade side-by-side qualitative comparison on Test images.

Compares: Input RGB | Ground Truth | Baseline U-Net (256) | Best 256 (SegFormer-B3) |
Best Single 512 (SegFormer-B4) | Final Multi-Arch Multi-Scale Ensemble.
"""

import argparse
import csv
import os
import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from src.constants import CLASS_LABELS_DISPLAY, IGNORE_INDEX, IMAGENET_MEAN, IMAGENET_STD, PALETTE_RGB, colorize_mask
from src.engine import forward_with_tta
from src.models import build_model


def norm_t(rgb):
    arr = (rgb.astype(np.float32) / 255.0 - np.array(IMAGENET_MEAN, np.float32)) / np.array(IMAGENET_STD, np.float32)
    return torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)


def load_ckpt_model(exp_dir, device):
    ckpt = torch.load(os.path.join(exp_dir, "best.pt"), map_location=device, weights_only=False)
    cfg = ckpt["config"]
    m = build_model(cfg["arch"], cfg["encoder"], encoder_weights=None).to(device)
    m.load_state_dict(ckpt["model_state_dict"])
    m.eval()
    return m, cfg["dataset"]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-exp", required=True)
    parser.add_argument("--best256-exp", required=True)
    parser.add_argument("--best512-exp", required=True)
    parser.add_argument("--ens-exps", nargs="+", required=True)
    parser.add_argument("--ens-weights", nargs="+", type=float, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--out-path", required=True)
    parser.add_argument("--data-256", default="data/BCSS_256")
    parser.add_argument("--data-512", default="data/BCSS_512")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    # Pick 6 diverse test patches (one from each of the 6 hold-out test hospitals, rich multi-class!)
    by_hosp = {}
    with open(os.path.join(args.data_256, "metadata.csv"), "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] != args.split:
                continue
            if float(row["valid_ratio"]) < 0.85:
                continue
            # Score diversity: number of classes >= 8%
            pcts = [float(row[k]) for k in ("pct_tumor", "pct_stroma", "pct_inflammatory", "pct_necrosis", "pct_other")]
            n_rich = sum(p >= 0.08 for p in pcts)
            score = n_rich * 10 + (1.0 if pcts[3] >= 0.10 else 0.0) + (1.0 if pcts[4] >= 0.08 else 0.0) - max(pcts)
            h = row["institute"]
            if h not in by_hosp or score > by_hosp[h][0]:
                by_hosp[h] = (score, row)

    chosen_rows = [by_hosp[h][1] for h in sorted(by_hosp.keys())][:6]

    # Load all required unique models once
    all_dirs = list(dict.fromkeys([args.baseline_exp, args.best256_exp, args.best512_exp] + args.ens_exps))
    loaded = {d: load_ckpt_model(d, device) for d in all_dirs}

    w_sum = sum(args.ens_weights)
    ens_w = [w / w_sum for w in args.ens_weights]

    src512_dir = os.path.join(args.data_512, "train_512" if args.split in ("train", "val") else "val_512")
    img256_dir = os.path.join(args.data_256, args.split, "images")
    msk256_dir = os.path.join(args.data_256, args.split, "masks")

    fig, axes = plt.subplots(len(chosen_rows), 6, figsize=(18.5, 3.1 * len(chosen_rows)), dpi=150, facecolor="white")
    col_titles = [
        "Input RGB (H&E)",
        "Ground Truth",
        "Exp 1: Baseline\nU-Net (ResNet34)",
        "Exp 6: Best 256\nSegFormer (MiT-B3)",
        "Exp 10: Best 512\nSegFormer (MiT-B4)",
        "Final Multi-Scale\nEnsemble + TTA",
    ]

    for r_idx, row in enumerate(chosen_rows):
        fn = row["filename"]
        p_fn = row["parent_512"]
        pts = p_fn.replace(".png", "").split("_")
        dy, dx = int(row["h"]) - int(pts[-3]), int(row["w"]) - int(pts[-2])

        rgb256 = cv2.cvtColor(cv2.imread(os.path.join(img256_dir, fn), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        gt256 = cv2.imread(os.path.join(msk256_dir, fn), cv2.IMREAD_GRAYSCALE)
        rgb512 = cv2.cvtColor(cv2.imread(os.path.join(src512_dir, p_fn), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

        x256 = norm_t(rgb256).to(device)
        x512 = norm_t(rgb512).to(device)

        def get_prob(exp_dir, tta=1):
            m, ds_t = loaded[exp_dir]
            if ds_t == "256":
                return forward_with_tta(m, x256, tta_views=tta, amp_dtype=amp_dtype).float()[0]
            p5 = forward_with_tta(m, x512, tta_views=tta, amp_dtype=amp_dtype).float()[0]
            return p5[:, dy : dy + 256, dx : dx + 256]

        pr_base = get_prob(args.baseline_exp, tta=1).argmax(0).cpu().numpy()
        pr_b256 = get_prob(args.best256_exp, tta=1).argmax(0).cpu().numpy()
        pr_b512 = get_prob(args.best512_exp, tta=1).argmax(0).cpu().numpy()

        p_ens = None
        for d, w in zip(args.ens_exps, ens_w):
            p = get_prob(d, tta=4) * w
            p_ens = p if p_ens is None else p_ens + p
        pr_ens = p_ens.argmax(0).cpu().numpy()

        def acc_str(pr):
            v = gt256 != IGNORE_INDEX
            return f"Acc: {(pr[v] == gt256[v]).mean()*100:.1f}%"

        panels = [
            (rgb256, None),
            (colorize_mask(gt256), None),
            (colorize_mask(pr_base), acc_str(pr_base)),
            (colorize_mask(pr_b256), acc_str(pr_b256)),
            (colorize_mask(pr_b512), acc_str(pr_b512)),
            (colorize_mask(pr_ens), acc_str(pr_ens)),
        ]

        for c_idx, (img_show, sub_txt) in enumerate(panels):
            ax = axes[r_idx, c_idx]
            ax.imshow(img_show)
            ax.set_xticks([]); ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=10, fontweight="bold", pad=6)
            if sub_txt:
                ax.set_xlabel(sub_txt, fontsize=8.8, fontweight="bold", color="#1e293b")
            if c_idx == 0:
                ax.set_ylabel(f"Hosp {row['institute']}\n({row['patient_id']})", fontsize=9.2, fontweight="bold")

    handles = [
        mpatches.Patch(color=np.array(col) / 255.0, label=f"{k}: {CLASS_LABELS_DISPLAY[k] if k < 5 else 'Ignore'}")
        for k, col in PALETTE_RGB.items()
    ]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=9.5, frameon=True, facecolor="#f8fafc", bbox_to_anchor=(0.5, 0.008))
    fig.suptitle("Qualitative Comparison across all 6 Unseen Hold-Out Test Hospitals (BCSS)", fontsize=14, fontweight="bold", y=0.992)
    plt.tight_layout(rect=[0, 0.032, 1, 0.978])
    os.makedirs(os.path.dirname(args.out_path), exist_ok=True)
    plt.savefig(args.out_path, dpi=150)
    plt.close(fig)
    print("Saved qualitative comparison:", args.out_path)


if __name__ == "__main__":
    main()
