"""Check 5: underfitting evidence from the stored training histories."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

EXPS = ["e0a_unet_r34", "e0b_segformer_b2", "e1_phikon_dec", "e2_phikon_cnn",
        "e3_phikon_lora16", "e4_vitb_imagenet_cnn"]


def main() -> None:
    rows, curves = [], {}
    for exp in EXPS:
        run = REPO / "outputs/runs" / f"{exp}_s0"
        m = json.loads((run / "metrics.json").read_text())
        h = m["history"]
        cfg = yaml.safe_load((run / "config.yaml").read_text())
        max_epochs = cfg["train"]["epochs"]
        val = [x["val_miou"] for x in h]
        rows.append({
            "exp": exp, "max_epochs_config": max_epochs, "epochs_run": m["epochs_run"],
            "epochs_completed": len(h), "best_epoch": m["best_epoch"], "best_val_miou": m["best_val_miou"],
            "val_at_last_epoch": val[-1], "val_delta_last_minus_best": val[-1] - m["best_val_miou"],
            "stopped_early": len(h) < max_epochs, "best_at_last_epoch": m["best_epoch"] == len(h) - 1,
            "train_loss_first": h[0]["train_loss"], "train_loss_last": h[-1]["train_loss"],
        })
        curves[exp] = h
    df = pd.DataFrame(rows)
    df.to_csv(REPO / "outputs/tables/underfit_summary.csv", index=False)
    print(df.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for exp, h in curves.items():
        axes[0].plot([x["epoch"] for x in h], [x["train_loss"] for x in h], marker="o", ms=2.5, label=exp)
        axes[1].plot([x["epoch"] for x in h], [x["val_miou"] for x in h], marker="o", ms=2.5, label=exp)
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("train loss (CE+Dice)"); axes[0].set_yscale("log")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("internal-val mIoU (21 classes)")
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(REPO / "outputs/figures/underfit_curves.png", dpi=160)
    print("\nwrote outputs/tables/underfit_summary.csv, outputs/figures/underfit_curves.png")


if __name__ == "__main__":
    main()
