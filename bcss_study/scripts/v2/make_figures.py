"""Figures for the v2 report (reads only outputs/v2 artefacts)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.v2.metrics import CLASSES20, CORE_NAMES, all_metrics, l5_groups, merge

OUT = REPO / "outputs/v2"
FIG = OUT / "figures"


def fig_pooled_bar():
    ci = pd.read_csv(OUT / "stats/arm_ci.csv")
    ci = ci[ci.key.str.startswith(("T0.1", "T1.2", "T1.3"))].copy()
    ci["label"] = ci.key.str.replace("|aug=on|", " · ").str.replace("|aug=off|", " (aug off) · "
                                                                      ).str.replace("|loss=", " · ")
    ci = ci.sort_values("core_miou")
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(ci) + 1.6))
    y = np.arange(len(ci))
    ax.barh(y, ci.core_miou, xerr=[ci.core_miou - ci.core_miou_lo, ci.core_miou_hi - ci.core_miou],
            color="#3c78d8", height=0.62, capsize=3)
    ax.set_yticks(y); ax.set_yticklabels(ci.label, fontsize=8)
    ax.set_xlabel("CORE mIoU (pooled cross-site CV, 95% case-bootstrap CI)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "pooled_arm_ci.png", dpi=170)
    plt.close(fig)


def fig_site_bars():
    s = pd.read_csv(OUT / "tables/site_stats.csv")
    s = s[(s.tier == "T0.1") & (~s.excluded_small)]
    piv = s.pivot_table(index="site", columns="arm", values="core_miou")
    piv = piv[sorted(piv.columns)]
    ax = piv.plot(kind="bar", figsize=(9, 4.2), width=0.8)
    ax.set_ylabel("CORE mIoU"); ax.set_xlabel("held-out site (S1 folds)")
    ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(FIG / "per_site_miou.png", dpi=170)
    plt.close("all")


def fig_learning_curves():
    plt.figure(figsize=(7.5, 4.2))
    for d in sorted((OUT / "runs").glob("T0.1_*f0_s0")):
        m = d / "metrics.json"
        if not m.exists():
            continue
        data = json.loads(m.read_text())
        mon = data.get("monitor", [])
        if not mon:
            continue
        plt.plot([h["step"] for h in mon], [h["mon_miou"] for h in mon], marker="o", ms=3,
                 label=d.name.split("_S1")[0].replace("T0.1_", ""))
    plt.xlabel("step"); plt.ylabel("monitor mIoU (128 training patches, 20 classes)")
    plt.grid(alpha=0.3); plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG / "learning_curves_t01.png", dpi=170)
    plt.close("all")


def fig_confusion_l5():
    """Normalised L5 confusion for the best T0.1 arm on pooled S1 predictions."""
    pooled = pd.read_csv(OUT / "tables/pooled_s1.csv")
    best = pooled[pooled.tier == "T0.1"].sort_values("core_miou", ascending=False).iloc[0]
    runs = []
    for d in sorted((OUT / "runs").glob(f"T0.1_{best.arm}_S1f*_s0")):
        z = np.load(d / "test_confusions.npz", allow_pickle=True)
        runs.append(z["mats"].sum(0))
    mat = np.sum(runs, 0)
    m5 = merge(mat, l5_groups()).astype(float)
    rows = m5 / np.maximum(m5.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(rows, cmap="Blues", vmin=0, vmax=1)
    names = ["tumor", "stroma", "lymph", "necrosis", "other"]
    ax.set_xticks(range(5)); ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(5)); ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("predicted"); ax.set_ylabel("ground truth")
    ax.set_title(f"{best.arm}: L5 confusion (row-normalised), pooled S1", fontsize=9)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{rows[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if rows[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(FIG / "confusion_l5_best.png", dpi=170)
    plt.close(fig)


def fig_ablations():
    """T1.2 / T1.3 vs T0.1 for the same arm."""
    pw = OUT / "stats/pairwise_holm.csv"
    if not pw.exists():
        return
    d = pd.read_csv(pw)
    d = d[d.comparison.str.startswith(("C6", "C7"))]
    if not len(d):
        return
    fig, ax = plt.subplots(figsize=(6.2, 2.4 + 0.5 * len(d)))
    y = np.arange(len(d))
    ax.errorbar(d.delta_a_minus_b, y, xerr=[d.delta_a_minus_b - d.ci_lo, d.ci_hi - d.delta_a_minus_b],
                fmt="o", capsize=3)
    ax.axvline(0, color="grey", lw=1)
    ax.set_yticks(y); ax.set_yticklabels(d.comparison, fontsize=8)
    ax.set_xlabel("Δ CORE mIoU (a − b), 95% paired case-bootstrap CI")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "ablations_delta.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    if (OUT / "stats/arm_ci.csv").exists():
        fig_pooled_bar()
    if (OUT / "tables/site_stats.csv").exists():
        fig_site_bars()
    fig_learning_curves()
    if (OUT / "tables/pooled_s1.csv").exists():
        fig_confusion_l5()
    fig_ablations()
    print("figures written to", FIG)
