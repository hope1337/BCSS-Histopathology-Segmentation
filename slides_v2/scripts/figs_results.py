"""Result figures for slides_v2 (reads A/B artefacts and slides_v2/tables; CPU only, single process).

Run:  python slides_v2/scripts/figs_results.py
Writes: slides_v2/s13, s14, s15, s16, s17, s18 + appendix/* and tables/figure_data_results.json
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sv2_style as V  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

A, B, ARC, TAB, V2 = V.A, V.B, V.ARCHIVE, V.TAB, V.V2
sys.path.insert(0, str(A))
from src.v2.labels import l5_groups, load_codes, valid_codes  # noqa: E402

INFO: dict = {}

B_DIR = {
    "Exp 1": "exp1_baseline_unet_r34_ce", "Exp 2": "exp2_unet_r34_wce_dice",
    "Exp 3": "exp3_unet_r34_histopath_aug", "Exp 3b": "exp3b_unet_r34_class_sampler",
    "Exp 4": "exp4_deeplabv3p_r50d", "Exp 5": "exp5_unetpp_convnext_s", "Exp 6": "exp6_segformer_mit_b3",
    "Exp 7": "exp7_upernet_convnext_b", "Exp 8": "exp8_ctx512_segformer_b3",
    "Exp 8b": "exp8b_ctx512_unetpp_convnext_s", "Exp 9": "exp9_ctx512_segformer_b3_lovasz",
    "Exp 10": "exp10_ctx512_segformer_b4", "Exp 11": "exp11_ctx512_upernet_convnext_b_lovasz",
}
CONTEXT = {"Exp 1": 256, "Exp 2": 256, "Exp 3": 256, "Exp 3b": 256, "Exp 4": 256, "Exp 5": 256, "Exp 6": 256,
           "Exp 7": 256, "Exp 8": 512, "Exp 8b": 512, "Exp 9": 512, "Exp 10": 512, "Exp 11": 512}
ENS = {"Ens A": "ensA_256_multiarch/test_tta1_metrics.json", "Ens B": "ensB_512_multiarch/test_tta1_metrics.json",
       "Ens C": "ensC_multiscale_5models/test_tta1_metrics.json"}


def b_metrics() -> dict:
    out = {}
    for lab, d in B_DIR.items():
        m = json.loads((B / "runs" / d / "test_metrics.json").read_text())
        out[lab] = {"test": m["mIoU"], "test_dice": m["mDice"], "context": CONTEXT[lab],
                    "val": json.loads((B / "runs" / d / "val_metrics.json").read_text())["mIoU"], "dir": d}
    for lab, f in ENS.items():
        m = json.loads((B / "runs" / f).read_text())
        out[lab] = {"test": m["mIoU"], "test_dice": m["mDice"], "context": "ens", "dir": f.split("/")[0]}
    return out


BM = b_metrics()


# ================================================================ s13_B_models_bar
def s13_bar() -> None:
    labels = list(B_DIR) + list(ENS)
    vals = [BM[l]["test"] * 100 for l in labels]
    ctx = [BM[l]["context"] for l in labels]
    colmap = {256: "#55A868", 512: "#4C72B0", "ens": "#8172B3"}
    order = np.argsort(vals)
    fig, ax = plt.subplots(figsize=(7.6, 4.9))
    y = np.arange(len(order))
    for i, oi in enumerate(order):
        ax.barh(i, vals[oi], color=colmap[ctx[oi]], height=0.72)
        ax.text(vals[oi] + 0.25, i, f"{vals[oi]:.2f}", va="center", ha="left", fontsize=14)
    ax.set_yticks(y); ax.set_yticklabels([labels[i] for i in order], fontsize=14)
    ax.set_xlim(0, 86)
    ax.set_xlabel("Test mIoU (%) — official 6-hospital hold-out (single seed)", fontsize=14)
    handles = [Patch(facecolor=colmap[256], label="256 px"), Patch(facecolor=colmap[512], label="512 px"),
               Patch(facecolor=colmap["ens"], label="ensemble")]
    ax.legend(handles=handles, fontsize=14, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
    ax.grid(axis="x", alpha=0.3)
    fig.subplots_adjust(left=0.14, right=0.99, top=0.98, bottom=0.22)
    files = V.save(fig, "s13/s13_B_models_bar")
    INFO["s13_B_models_bar"] = {"files": files, "values_percent": {labels[i]: round(vals[i], 2) for i in range(len(labels))}}
    print("s13_B_models_bar ok")


# ================================================================ s13_B_context
def s13_context() -> None:
    pairs = [("SegFormer B3", "Exp 6", "Exp 8", False),
             ("U-Net++ CX-S", "Exp 5", "Exp 8b", False),
             ("UPerNet CX-B", "Exp 7", "Exp 11", True)]
    fig, ax = plt.subplots(figsize=(4.3, 4.9))
    for i, (name, e256, e512, conf) in enumerate(pairs):
        y = len(pairs) - 1 - i
        a, b = BM[e256]["test"] * 100, BM[e512]["test"] * 100
        if conf:
            ax.add_patch(plt.Rectangle((65.8, y - 0.34), 4.6, 0.68, facecolor="#E76F51", alpha=0.18,
                                       hatch="////", edgecolor="#B23A1E", lw=0))
        ax.plot([a, b], [y, y], color="#555555", lw=2.2, zorder=1)
        ax.scatter([a], [y], s=110, facecolor="white", edgecolor="#333333", zorder=2, linewidth=1.8)
        ax.scatter([b], [y], s=110, color="#333333", zorder=2)
        ax.text((a + b) / 2, y + 0.22, f"+{b-a:.2f}", ha="center", va="bottom", fontsize=14)
    ax.set_yticks([2, 1, 0]); ax.set_yticklabels([p[0] for p in pairs], fontsize=14)
    ax.set_xlim(66, 70.4)
    ax.set_xlabel("Test mIoU (%)", fontsize=14)
    ax.tick_params(axis="x", labelsize=14)
    h = [plt.Line2D([], [], marker="o", ls="", mfc="white", mec="#333333", ms=10, label="256 px"),
         plt.Line2D([], [], marker="o", ls="", color="#333333", ms=10, label="512 px")]
    ax.legend(handles=h, fontsize=14, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, columnspacing=0.6, handletextpad=0.3)
    fig.text(0.04, 0.02, "*UPerNet 256→512 also changes\nloss (Lovász) + sampler → CONFOUNDED",
             fontsize=14, va="bottom", ha="left", color="#B23A1E")
    ax.set_ylim(-0.55, 2.5)
    ax.grid(axis="x", alpha=0.3)
    fig.subplots_adjust(left=0.42, right=0.99, top=0.86, bottom=0.42)
    files = V.save(fig, "s13/s13_B_context")
    INFO["s13_B_context"] = {"files": files, "pairs": {p[0]: {"256": round(BM[p[1]]["test"] * 100, 2),
                                                             "512": round(BM[p[2]]["test"] * 100, 2),
                                                             "confounded": p[3]} for p in pairs}}
    print("s13_B_context ok")


# ================================================================ s14_A_cv_bars
def s14_bars() -> None:
    pooled = pd.read_csv(A / "outputs/v2/tables/pooled_s1.csv")
    ci = pd.read_csv(A / "outputs/v2/stats/arm_ci.csv").set_index("key")
    rows = [("T1.2", "pfm_adapter", "off", "ce_dice", "PFM-Ad (aug OFF)", "frozen", True),
            ("T0.1", "segformer_b2", "on", "ce_dice", "SegFormer-B2", "full FT", False),
            ("T0.1", "pfm_dec", "on", "ce_dice", "PFM-Dec", "frozen", False),
            ("T0.1", "pfm_adapter", "on", "ce_dice", "PFM-Adapter", "frozen", False),
            ("T1.3", "pfm_adapter", "on", "wce_dice", "PFM-Ad (weighted)", "frozen", True),
            ("T0.1", "vitin_adapter", "on", "ce_dice", "ViT-IN-Adapter", "frozen", False),
            ("T0.1", "unet_r34", "on", "wce_dice", "UNet-R34", "full FT", False)]
    data = []
    for tier, arm, aug, loss, lab, grp, abl in rows:
        key = f"{tier}|{arm}|aug={aug}|loss={loss}"
        r = pooled[(pooled.tier == tier) & (pooled.arm == arm) & (pooled.aug == aug) & (pooled.loss == loss)].iloc[0]
        c = ci.loc[key]
        data.append((lab, grp, abl, r.core_miou, c.core_miou_lo, c.core_miou_hi))
    data.sort(key=lambda d: -d[3])
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    colours = {"full FT": "#E69F00", "frozen": "#0072B2"}
    for i, (lab, grp, abl, v, lo, hi) in enumerate(data):
        y = len(data) - 1 - i
        ax.barh(y, v, color=colours[grp], height=0.68, hatch="//" if abl else None,
                edgecolor="white" if abl else None, alpha=0.92 if not abl else 0.75)
        ax.errorbar(v, y, xerr=[[v - lo], [hi - v]], fmt="none", ecolor="black", capsize=4, lw=1.8)
        ax.text(hi + 0.006, y, f"{v:.3f}", va="center", ha="left", fontsize=14)
    ax.set_yticks(range(len(data))); ax.set_yticklabels([d[0] for d in reversed(data)], fontsize=14)
    ax.set_xlim(0, 0.36)
    ax.set_xlabel("CORE mIoU (S1 cross-site CV, 95% case-bootstrap CI)", fontsize=14)
    handles = [Patch(facecolor=colours["full FT"], label="full fine-tune"),
               Patch(facecolor=colours["frozen"], label="frozen encoder"),
               Patch(facecolor="white", edgecolor="#555555", hatch="//", label="ablation")]
    ax.legend(handles=handles, fontsize=14, frameon=False, loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    fig.subplots_adjust(left=0.32, right=0.99, top=0.98, bottom=0.17)
    files = V.save(fig, "s14/s14_A_cv_bars")
    INFO["s14_A_cv_bars"] = {"files": files, "bars": [{"label": d[0], "group": d[1], "ablation": d[2], "core_miou": round(float(d[3]), 4),
                                                        "lo": round(float(d[4]), 4), "hi": round(float(d[5]), 4)} for d in data]}
    print("s14_A_cv_bars ok")


# ================================================================ s14_A_forest
def s14_forest() -> None:
    pw = pd.read_csv(A / "outputs/v2/stats/pairwise_holm.csv")
    v1 = pd.read_csv(TAB / "v1_paired_bootstrap.csv")
    c8 = v1[(v1.label.str.startswith("C8")) & (v1.metric == "CORE mIoU")].iloc[0]
    short = {"C1": "C1 Ad−UNet", "C2": "C2 Ad−SegForm", "C3": "C3 Ad−Dec",
             "C4": "C4 Ad−ViT-IN", "C5": "C5 SegF−UNet", "C6": "C6 aug ON−OFF",
             "C7": "C7 def−weighted"}
    rows = []
    for _, r in pw.iterrows():
        key = r.comparison[:2]
        rows.append((short[key], float(r.delta_a_minus_b), float(r.ci_lo), float(r.ci_hi), bool(r.significant_holm), "confirm"))
    rows.append(("C8* T1.2−SegF", float(c8.point), float(c8.ci_lo), float(c8.ci_hi), False, "exploratory"))
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for i, (lab, d, lo, hi, sig, kind) in enumerate(rows):
        y = len(rows) - 1 - i
        col = ("#D62728" if sig else "#7F7F7F") if kind == "confirm" else "#FFBF00"
        ax.errorbar(d, y, xerr=[[d - lo], [hi - d]], fmt="D" if kind == "exploratory" else "o",
                    color=col, ecolor=col, markersize=8 if kind == "exploratory" else 7, capsize=4, lw=2.0)
    ax.axvline(0, color="#333333", lw=1.2)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in reversed(rows)], fontsize=14)
    ax.set_xlim(-0.145, 0.22)
    ax.set_xlabel("Δ CORE mIoU (A − B), 95% CI", fontsize=14)
    ax.tick_params(axis="x", labelsize=14)
    h = [plt.Line2D([], [], marker="o", ls="-", color="#D62728", label="Holm-sig."),
         plt.Line2D([], [], marker="o", ls="-", color="#7F7F7F", label="not sig."),
         plt.Line2D([], [], marker="D", ls="-", color="#FFBF00", label="C8 explor.*")]
    ax.legend(handles=h, fontsize=14, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=1, handlelength=1.0)
    ax.grid(axis="x", alpha=0.3)
    fig.subplots_adjust(left=0.40, right=0.985, top=0.98, bottom=0.36)
    files = V.save(fig, "s14/s14_A_forest")
    INFO["s14_A_forest"] = {"files": files, "pairs": [{"label": r[0], "delta": round(r[1], 4), "lo": round(r[2], 4),
                                                       "hi": round(r[3], 4), "significant_holm": r[4], "kind": r[5]} for r in rows],
                            "note": "*C8 exploratory, not in the Holm family C1–C7; intervals are unadjusted 95% percentile CIs"}
    print("s14_A_forest ok")


# ================================================================ s15_harmonised (S2 only)
def s15_harmonised() -> None:
    h2 = pd.read_csv(TAB / "harmonised_S2.csv")
    a = h2.groupby("arm").agg(m=("mIoU", "mean"), sd=("mIoU", "std"))
    arm_lab = {"segformer_b2": "SegFormer-B2", "pfm_dec": "PFM-Dec", "pfm_adapter": "PFM-Adapter", "unet_r34": "UNet-R34"}
    arm_col = {"segformer_b2": "#E69F00", "pfm_dec": "#009E73", "pfm_adapter": "#0072B2", "unet_r34": "#7F7F7F"}
    b_rows = [("Ens C", BM["Ens C"]["test"]), ("Exp 9", BM["Exp 9"]["test"]), ("Exp 11", BM["Exp 11"]["test"]),
              ("Exp 8", BM["Exp 8"]["test"]), ("Exp 6", BM["Exp 6"]["test"]), ("Exp 1", BM["Exp 1"]["test"])]
    a_rows = [(arm_lab[k], float(a.loc[k, "m"]), float(a.loc[k, "sd"]), k) for k in ["segformer_b2", "pfm_dec", "pfm_adapter", "unet_r34"]]

    fig, ax = plt.subplots(figsize=(12.1, 4.4))
    ypos, labels = [], []
    y = len(b_rows) + len(a_rows) + 0.6
    for lab, v in b_rows:
        ax.barh(y, v, color="#2A9D8F", height=0.72)
        ax.text(v + 0.012, y, f"{v*100:.2f}", va="center", ha="left", fontsize=14)
        labels.append(lab); ypos.append(y); y -= 1
    y -= 0.6
    sep_y = y + 0.5
    for lab, m, sd, k in a_rows:
        ax.barh(y, m, color=arm_col[k], height=0.72)
        ax.errorbar(m, y, xerr=sd, fmt="none", ecolor="black", capsize=4, lw=1.8)
        ax.text(m + sd + 0.012, y, f"{m*100:.2f}±{sd*100:.2f}", va="center", ha="left", fontsize=14)
        labels.append(lab); ypos.append(y); y -= 1
    ax.axhline(sep_y, color="#555555", lw=1.2, ls="--")
    ax.set_yticks(ypos); ax.set_yticklabels(labels, fontsize=14)
    ax.set_xlim(0, 0.95)
    ax.set_xlabel("mIoU on the official test in B's 5-class map", fontsize=14)
    ax.text(0.30, max(ypos) + 0.55, "B — BCSS_256/512, 28 epochs, single seed", fontsize=14, va="bottom")
    ax.text(0.94, 2.90, "A — BCSS_512 v2\n1–2.5k steps, 3 seeds", fontsize=14, va="top", ha="right")
    ax.text(0.98, 0.03, "not a controlled comparison:\n1–2.5k steps vs 28 epochs", transform=ax.transAxes, ha="right",
            va="bottom", fontsize=14)
    ax.set_ylim(sep_y - len(a_rows) - 0.6, max(ypos) + 1.2)
    ax.grid(axis="x", alpha=0.3)
    fig.subplots_adjust(left=0.12, right=0.99, top=0.98, bottom=0.16)
    files = V.save(fig, "s15/s15_harmonised")
    INFO["s15_harmonised"] = {"files": files, "B": {l: round(v * 100, 2) for l, v in b_rows},
                              "A": {arm_lab[k]: [round(float(a.loc[k, "m"]) * 100, 2), round(float(a.loc[k, "sd"]) * 100, 2)]
                                    for k in a.index},
                              "note": "S2 rows only (official test, 45 cases); not a controlled comparison"}
    print("s15_harmonised ok")


# ================================================================ s16_per_hospital
def s16_hosp() -> None:
    e1 = json.loads((B / "runs/exp1_baseline_unet_r34_ce/test_metrics.json").read_text())["per_hospital"]
    ec = json.loads((B / "runs/ensC_multiscale_5models/test_tta1_metrics.json").read_text())["per_hospital"]
    hosp = sorted(e1.keys(), key=lambda h: e1[h]["mIoU"])
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    for i, h in enumerate(hosp):
        a, b = e1[h]["mIoU"] * 100, ec[h]["mIoU"] * 100
        ax.plot([a, b], [i, i], color="#9E9E9E", lw=2.2, zorder=1)
        ax.scatter([a], [i], s=100, color="#7F7F7F", zorder=2)
        ax.scatter([b], [i], s=110, color="#E76F51", zorder=2)
        ax.text(b + 1.0, i, f"+{b-a:.1f}", va="center", ha="left", fontsize=14)
    ax.set_yticks(range(len(hosp))); ax.set_yticklabels([f"Hosp {h}" for h in hosp], fontsize=14)
    ax.set_xlim(40, 85)
    ax.set_xlabel("Test mIoU (%)", fontsize=14)
    ax.tick_params(axis="x", labelsize=14)
    h = [plt.Line2D([], [], marker="o", ls="", color="#7F7F7F", ms=10, label="U-Net Exp 1"),
         plt.Line2D([], [], marker="o", ls="", color="#E76F51", ms=10, label="Ensemble C")]
    ax.legend(handles=h, fontsize=14, frameon=False, loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    fig.subplots_adjust(left=0.16, right=0.99, top=0.98, bottom=0.16)
    files = V.save(fig, "s16/s16_per_hospital")
    INFO["s16_per_hospital"] = {"files": files, "hospitals": {h: {"exp1": round(e1[h]["mIoU"] * 100, 2),
                                                                  "ensC": round(ec[h]["mIoU"] * 100, 2)} for h in hosp}}
    print("s16_per_hospital ok")


# ================================================================ s16_confusion_EnsC
def s16_confusion() -> None:
    m = json.loads((B / "runs/ensC_multiscale_5models/test_tta1_metrics.json").read_text())
    cm = np.array(m["confusion_matrix"], dtype=float)
    rows = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.0, 4.6))
    im = ax.imshow(rows, cmap="Blues", vmin=0, vmax=1)
    names = ["tumor", "stroma", "inflam", "necrosis", "other"]
    ax.set_xticks(range(5)); ax.set_xticklabels(names, rotation=30, ha="right", fontsize=14)
    ax.set_yticks(range(5)); ax.set_yticklabels(names, fontsize=14)
    ax.set_xlabel("predicted", fontsize=14); ax.set_ylabel("ground truth", fontsize=14)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{rows[i, j]*100:.1f}", ha="center", va="center", fontsize=14,
                    color="white" if rows[i, j] > 0.5 else "black")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.subplots_adjust(left=0.22, right=0.98, top=0.98, bottom=0.24)
    files = V.save(fig, "s16/s16_confusion_EnsC")
    INFO["s16_confusion_EnsC"] = {"files": files, "row_normalised_percent": (rows * 100).round(1).tolist(),
                                  "classes": ["tumor", "stroma", "inflammatory", "necrosis", "other_tissue"]}
    print("s16_confusion_EnsC ok")


# ================================================================ s17_qualitative_B (TODO placeholder)
def s17_b() -> None:
    fig, axes = plt.subplots(3, 5, figsize=(12.1, 5.2))
    headers = ["Image", "GT", "U-Net Exp1", "SegFormer Exp9", "Ensemble C"]
    for r in range(3):
        for c in range(5):
            ax = axes[r, c]
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_facecolor("#F2F2F2")
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_xlabel(headers[c], fontsize=14)
    axes[1, 2].text(0.5, 0.72, "TODO — predictions not stored", ha="center", va="center", fontsize=14,
                    transform=axes[1, 2].transAxes, color="#B23A1E")
    fig.text(0.5, 0.50, "Needs: 3 test cases x (Image | GT | U-Net Exp1 | SegFormer Exp9 | Ensemble C)\n"
                        "= best.pt checkpoints (gitignored) + data/BCSS_256 test tiles + ensemble_eval.py\n"
                        "with prediction export; nothing of this is stored in BCSS-Histopathology-Segmentation",
             ha="center", va="center", fontsize=14)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.97, bottom=0.10, wspace=0.06, hspace=0.10)
    files = V.save(fig, "s17/s17_qualitative_B")
    INFO["s17_qualitative_B"] = {"files": files, "status": "TODO — predictions not stored",
                                 "requires": "best.pt checkpoints (runs/*/best.pt, gitignored), data/BCSS_256 test tiles, ensemble_eval.py prediction export for Exp1, Exp9, Ensemble C"}
    print("s17_qualitative_B TODO placeholder written")


# ================================================================ s17_qualitative_A_worst (re-rendered from A preds, headers with *)
def s17_a() -> None:
    pred_dir = A / "outputs/slides/preds"
    sel = json.loads((pred_dir / "selection.json").read_text())
    cases = [c for c in sel["cases"] if c["kind"] == "worst"]
    assert len(cases) == 3

    code2name, _ = load_codes(ARC / "gtruth_codes_512.tsv")
    codes = valid_codes(code2name)
    groups = l5_groups(code2name)
    idx20_to_l5 = np.zeros(20, dtype=np.int64)
    for gi, g in enumerate(groups):
        for i in g:
            idx20_to_l5[i] = gi
    code_to_l5 = np.full(256, -1, dtype=np.int64)
    for i, c in enumerate(codes):
        code_to_l5[c] = idx20_to_l5[i]
    L5_RGB = np.array([to_rgb(c) for c in
                       (V.COL["tumor"], V.COL["stroma"], V.COL["inflammatory"], V.COL["necrosis"], V.COL["other"])])

    def colour_l5(l5):
        rgb = np.zeros(l5.shape + (3,), dtype=np.float32)
        for k in range(5):
            rgb[l5 == k] = L5_RGB[k]
        return rgb

    cols = ["unet_r34", "segformer_b2", "pfm_dec"]
    headers = ["Image", "Ground truth (L5)", "U-Net R34*", "SegFormer-B2", "Phikon-Dec"]
    fig, axes = plt.subplots(3, 5, figsize=(12.1, 5.2))
    for r, c in enumerate(cases):
        patch = c["patch"]
        img_p = None
        for idir, mdir in (("train_512", "train_mask_512"), ("val_512", "val_mask_512")):
            if (ARC / "BCSS_512" / idir / patch).exists():
                img_p, msk_p = ARC / "BCSS_512" / idir / patch, ARC / "BCSS_512" / mdir / patch
                break
        assert img_p is not None, patch
        img = np.asarray(Image.open(img_p).convert("RGB"), dtype=np.float32) / 255.0
        gt = code_to_l5[np.asarray(Image.open(msk_p).convert("L"))]
        panels = [img, colour_l5(gt)]
        for arm in cols:
            pm = np.asarray(Image.open(pred_dir / c["case"] / Path(patch).stem / f"{arm}.png").convert("L"), dtype=np.int64)
            panels.append(colour_l5(idx20_to_l5[np.clip(pm, 0, 19)]))
        for k, ax in enumerate(axes[r]):
            ax.imshow(panels[k], aspect="equal")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_xlabel(headers[k], fontsize=14)
            if k == 0:
                ax.set_ylabel(f"{c['case']}\nCORE mIoU {c['case_core_miou']:.2f}", fontsize=14)
    fig.subplots_adjust(left=0.13, right=0.995, top=0.94, bottom=0.06, wspace=0.05, hspace=0.30)
    files = V.save(fig, "s17/s17_qualitative_A_worst")
    INFO["s17_qualitative_A_worst"] = {"files": files, "cases": [{"case": c["case"], "patch": c["patch"],
                                                                  "case_core_miou": round(c["case_core_miou"], 3)} for c in cases],
                                       "headers": headers, "note": "*U-Net R34 trained with pilot-selected weighted CE + Dice (tumour IoU 0.208)"}
    print("s17_qualitative_A_worst ok")


# ================================================================ s18 copy A R9
def s18() -> None:
    src = A / "outputs/slides/figures"
    dst = V2 / "s18"; dst.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src / "R9_label_space_lesson.png", dst / "s18_label_lesson.png")
    shutil.copyfile(src / "R9_label_space_lesson.svg", dst / "s18_label_lesson.svg")
    INFO["s18_label_lesson"] = {"files": ["slides_v2/s18/s18_label_lesson.png", "slides_v2/s18/s18_label_lesson.svg"],
                                "copied_from": "bcss_study/outputs/slides/figures/R9_label_space_lesson.{png,svg}"}
    print("s18 copied")


# ================================================================ appendix
def ap_site_heatmap() -> None:
    src = A / "outputs/slides/figures"
    dst = V2 / "appendix"; dst.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src / "R4_site_heatmap.png", dst / "A_site_heatmap.png")
    shutil.copyfile(src / "R4_site_heatmap.svg", dst / "A_site_heatmap.svg")
    INFO["A_site_heatmap"] = {"files": ["slides_v2/appendix/A_site_heatmap.png", "slides_v2/appendix/A_site_heatmap.svg"],
                              "copied_from": "bcss_study/outputs/slides/figures/R4_site_heatmap.{png,svg}"}
    print("A_site_heatmap copied")


def ap_pilot() -> None:
    src = A / "outputs/slides/figures"
    dst = V2 / "appendix"; dst.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src / "R10_pilot_curves.png", dst / "A_pilot.png")
    shutil.copyfile(src / "R10_pilot_curves.svg", dst / "A_pilot.svg")
    INFO["A_pilot"] = {"files": ["slides_v2/appendix/A_pilot.png", "slides_v2/appendix/A_pilot.svg"],
                       "copied_from": "bcss_study/outputs/slides/figures/R10_pilot_curves.{png,svg}"}
    print("A_pilot copied")


def ap_official_s2() -> None:
    rm = pd.read_csv(A / "outputs/v2/tables/runs_metrics.csv")
    t = rm[rm.tier == "T0.2"]
    arms = ["segformer_b2", "pfm_dec", "pfm_adapter", "unet_r34"]
    lab = {"segformer_b2": "SegFormer-B2", "pfm_dec": "PFM-Dec", "pfm_adapter": "PFM-Adapter", "unet_r34": "UNet-R34"}
    col = {"segformer_b2": "#E69F00", "pfm_dec": "#009E73", "pfm_adapter": "#0072B2", "unet_r34": "#7F7F7F"}
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    for i, arm in enumerate(arms):
        v = t[t.arm == arm].sort_values("seed").core_miou.values * 100
        ax.errorbar([i], [v.mean()], yerr=[v.std(ddof=1)], fmt="none", ecolor=col[arm], capsize=8, lw=2)
        ax.scatter(np.full(len(v), i) + np.linspace(-0.08, 0.08, len(v)), v, s=70, color=col[arm], zorder=3)
        ax.text(i + 0.12, v.mean(), f"{v.mean():.1f}", va="center", ha="left", fontsize=14)
    ax.set_xticks(range(len(arms))); ax.set_xticklabels([lab[a] for a in arms], fontsize=14, rotation=12, ha="right")
    ax.set_ylabel("CORE mIoU (%)", fontsize=14)
    ax.set_ylim(0, 36)
    ax.grid(axis="y", alpha=0.3)
    ax.text(0.02, 0.97, "official split S2, per seed (dots) + mean±std", transform=ax.transAxes, fontsize=14, va="top")
    fig.subplots_adjust(left=0.14, right=0.99, top=0.97, bottom=0.24)
    files = V.save(fig, "appendix/A_official_S2")
    INFO["A_official_S2"] = {"files": files, "per_seed_percent": {a: (t[t.arm == a].sort_values("seed").core_miou.values * 100).round(2).tolist() for a in arms}}
    print("A_official_S2 ok")


def ap_b_ablation() -> None:
    exps = [("Exp 1", "exp1_baseline_unet_r34_ce"), ("Exp 2", "exp2_unet_r34_wce_dice"),
            ("Exp 3", "exp3_unet_r34_histopath_aug"), ("Exp 3b", "exp3b_unet_r34_class_sampler")]
    val, test = [], []
    for lab, d in exps:
        val.append(json.loads((B / "runs" / d / "val_metrics.json").read_text())["mIoU"] * 100)
        test.append(json.loads((B / "runs" / d / "test_metrics.json").read_text())["mIoU"] * 100)
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    x = np.arange(len(exps))
    ax.bar(x - 0.18, val, width=0.36, color="#2A9D8F", label="Val mIoU")
    ax.bar(x + 0.18, test, width=0.36, color="#E76F51", label="Test mIoU")
    for i in range(len(exps)):
        ax.text(x[i] - 0.18, val[i] + 0.4, f"{val[i]:.1f}", ha="center", va="bottom", fontsize=14)
        ax.text(x[i] + 0.18, test[i] + 0.4, f"{test[i]:.1f}", ha="center", va="bottom", fontsize=14)
    ax.set_xticks(x); ax.set_xticklabels([e[0] for e in exps], fontsize=14)
    ax.set_ylim(0, 72)
    ax.set_ylabel("mIoU (%)", fontsize=14)
    ax.legend(fontsize=14, frameon=False, loc="upper right", ncol=2)
    ax.grid(axis="y", alpha=0.3)
    fig.subplots_adjust(left=0.11, right=0.99, top=0.98, bottom=0.14)
    files = V.save(fig, "appendix/B_ablation")
    INFO["B_ablation"] = {"files": files, "val_percent": dict(zip([e[0] for e in exps], np.round(val, 2).tolist())),
                          "test_percent": dict(zip([e[0] for e in exps], np.round(test, 2).tolist()))}
    print("B_ablation ok")


def ap_size_vs_miou() -> None:
    # A S2: params from A's numbers_for_slides §7; y = harmonised 5-class S2 mean
    h2 = pd.read_csv(TAB / "harmonised_S2.csv")
    a = h2.groupby("arm").agg(m=("mIoU", "mean"), sd=("mIoU", "std"))
    a_params = {"segformer_b2": 27.362, "pfm_dec": 91.916, "pfm_adapter": 92.843, "unet_r34": 24.439}
    a_lab = {"segformer_b2": "A SegFormer-B2", "pfm_dec": "A PFM-Dec", "pfm_adapter": "A PFM-Adapter", "unet_r34": "A UNet-R34"}
    a_off = {"segformer_b2": (0, -30), "pfm_dec": (-6, 8), "pfm_adapter": (-6, -20), "unet_r34": (6, -4)}
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    for arm, p in a_params.items():
        ax.errorbar(p, a.loc[arm, "m"] * 100, yerr=a.loc[arm, "sd"] * 100, fmt="s", ms=9, color="#D62728",
                    ecolor="#D62728", capsize=3)
        dx, dy = a_off[arm]
        ax.annotate(a_lab[arm], (p, a.loc[arm, "m"] * 100), xytext=(dx, dy), textcoords="offset points",
                    fontsize=14, ha="right" if dx < 0 else ("center" if dx == 0 else "left"))
    for lab, d in B_DIR.items():
        cfg = json.loads((B / "runs" / d / "config.json").read_text())
        p = cfg["total_params"] / 1e6
        y = BM[lab]["test"] * 100
        col = "#55A868" if BM[lab]["context"] == 256 else "#4C72B0"
        ax.scatter(p, y, s=60, color=col, marker="o", zorder=3)
    for lab, off, ha in [("Exp 1", (-6, 12), "right"), ("Exp 9", (4, 6), "left"), ("Exp 11", (-4, 8), "right")]:
        d = B_DIR[lab]; cfg = json.loads((B / "runs" / d / "config.json").read_text())
        ax.annotate(f"B {lab}", (cfg["total_params"] / 1e6, BM[lab]["test"] * 100), xytext=off,
                    textcoords="offset points", fontsize=14, ha=ha)
    ax.set_xlabel("total parameters (M)", fontsize=14)
    ax.set_ylabel("5-class mIoU (%)", fontsize=14)
    ax.set_xlim(0, 118)
    ax.set_ylim(4, 80)
    ax.tick_params(labelsize=14)
    ax.grid(alpha=0.3)
    h = [Patch(facecolor="#55A868", label="B 256"), Patch(facecolor="#4C72B0", label="B 512"),
         Patch(facecolor="#D62728", label="A S2")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, fontsize=14)
    fig.subplots_adjust(left=0.15, right=0.99, top=0.98, bottom=0.24)
    files = V.save(fig, "appendix/size_vs_miou")
    INFO["size_vs_miou"] = {"files": files, "A": {a_lab[k]: {"params_M": a_params[k], "m": round(float(a.loc[k, "m"]) * 100, 2)} for k in a_params},
                            "B": {l: {"params_M": round(json.loads((B / "runs" / d / "config.json").read_text())["total_params"] / 1e6, 2),
                                      "test_miou": round(BM[l]["test"] * 100, 2)} for l, d in B_DIR.items()}}
    print("size_vs_miou ok")


def ap_s15_s1() -> None:
    h1 = pd.read_csv(TAB / "harmonised_S1.csv")
    arm_col = {"segformer_b2": "#E69F00", "pfm_dec": "#009E73", "pfm_adapter": "#0072B2",
               "vitin_adapter": "#CC79A7", "unet_r34": "#7F7F7F"}
    lab = []
    for _, r in h1.iterrows():
        base = {"segformer_b2": "SegFormer-B2", "pfm_dec": "PFM-Dec", "pfm_adapter": "PFM-Adapter",
                "vitin_adapter": "ViT-IN-Adapter", "unet_r34": "UNet-R34"}[r.arm]
        if r.tier == "T1.2":
            base = "PFM-Ad (aug OFF)"
        if r.tier == "T1.3":
            base = "PFM-Ad (weighted)"
        lab.append(base)
    fig, ax = plt.subplots(figsize=(12.1, 4.0))
    y = np.arange(len(h1))[::-1]
    bars = ax.barh(y, h1.mIoU.values, color=[arm_col[a] for a in h1.arm])
    for yi, v in zip(y, h1.mIoU.values):
        ax.text(v + 0.012, yi, f"{v*100:.2f}", va="center", ha="left", fontsize=14)
    ax.set_yticks(y); ax.set_yticklabels(lab, fontsize=14)
    ax.set_xlim(0, 0.82)
    ax.set_xlabel("mIoU in B's 5-class map (S1 pooled out-of-fold)", fontsize=14)
    ax.text(0.98, 0.06, "cross-site CV, 151 cases, NOT the official test", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=14, color="#B23A1E")
    ax.grid(axis="x", alpha=0.3)
    fig.subplots_adjust(left=0.16, right=0.99, top=0.98, bottom=0.16)
    files = V.save(fig, "appendix/s15_harmonised_S1")
    INFO["s15_harmonised_S1"] = {"files": files, "rows": [{"label": l, "mIoU": round(float(v), 4)} for l, v in zip(lab, h1.mIoU.values)],
                                 "note": "S1 cross-site CV 151 cases, NOT the official test"}
    print("s15_harmonised_S1 ok")


if __name__ == "__main__":
    s13_bar(); s13_context(); s14_bars(); s14_forest(); s15_harmonised(); s16_hosp(); s16_confusion()
    s17_b(); s17_a(); s18()
    ap_site_heatmap(); ap_official_s2(); ap_b_ablation(); ap_size_vs_miou(); ap_s15_s1(); ap_pilot()
    out = TAB / "figure_data_results.json"
    out.write_text(json.dumps(INFO, indent=1, default=str))
    print("wrote", out)
