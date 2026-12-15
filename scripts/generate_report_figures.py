"""Generate publication-grade summary figures from experiment runs/ for the Final Project Report."""

import csv
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS_DIR = "runs"
OUT_DIR = "report/figures"
os.makedirs(OUT_DIR, exist_ok=True)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_history(exp):
    rows = []
    with open(os.path.join(RUNS_DIR, exp, "history.csv"), "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({k: (float(v) if v != "" else np.nan) for k, v in r.items()})
    return rows


def fig1_ablation():
    exps = [
        ("exp1_baseline_unet_r34_ce", "Exp 1\nBaseline (CE)"),
        ("exp2_unet_r34_wce_dice", "Exp 2\n+ WCE & Dice"),
        ("exp3_unet_r34_histopath_aug", "Exp 3\n+ HED Stain Aug"),
        ("exp3b_unet_r34_class_sampler", "Exp 3b\n+ Class Sampler"),
    ]
    val_miou, test_miou = [], []
    cls_val = {c: [] for c in ["tumor", "stroma", "inflammatory", "necrosis", "other_tissue"]}
    for e, _ in exps:
        vm = load_json(os.path.join(RUNS_DIR, e, "val_metrics.json"))
        tm = load_json(os.path.join(RUNS_DIR, e, "test_metrics.json"))
        val_miou.append(vm["mIoU"] * 100)
        test_miou.append(tm["mIoU"] * 100)
        for c in cls_val:
            cls_val[c].append(vm["per_class_iou"][c] * 100)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.4), dpi=150, facecolor="white")
    x = np.arange(len(exps))
    w = 0.34
    b1 = ax1.bar(x - w / 2, val_miou, width=w, color="#2563eb", label="Val mIoU (4 unseen hospitals)")
    b2 = ax1.bar(x + w / 2, test_miou, width=w, color="#10b981", label="Test mIoU (6 unseen hospitals)")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.35, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in exps], fontsize=9.2)
    ax1.set_ylim(50, max(max(val_miou), max(test_miou)) + 5.5)
    ax1.set_ylabel("Macro mIoU (%)", fontsize=10)
    ax1.set_title("A. Controlled Ablation Study (Same U-Net ResNet34)", fontsize=11.5, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="lower right", fontsize=9)

    colors = {"tumor": "#dc2626", "stroma": "#10b981", "inflammatory": "#2563eb", "necrosis": "#f59e0b", "other_tissue": "#ec4899"}
    labels = {"tumor": "Tumor", "stroma": "Stroma", "inflammatory": "Inflammatory", "necrosis": "Necrosis", "other_tissue": "Other tissue"}
    for c in cls_val:
        ax2.plot(x, cls_val[c], marker="o", linewidth=2.3, markersize=7, color=colors[c], label=labels[c])
        for xi, yi in zip(x, cls_val[c]):
            ax2.text(xi, yi + 0.8, f"{yi:.1f}", ha="center", va="bottom", fontsize=7.8, color=colors[c], fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in exps], fontsize=9.2)
    ax2.set_ylim(44, 79)
    ax2.set_ylabel("Per-Class Val IoU (%)", fontsize=10)
    ax2.set_title("B. Per-Class IoU Gain Across Ablation Steps (Val)", fontsize=11.5, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="lower right", ncol=2, fontsize=8.8)

    fig.suptitle("Ablation Study on BCSS_256: Impact of Hybrid Loss, HED Stain Jitter & Class-Aware Sampling", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig1_ablation_progression.png"), bbox_inches="tight", dpi=150)
    plt.close(fig)


def fig2_full_benchmark():
    entries = [
        ("exp1_baseline_unet_r34_ce", "val_metrics.json", "test_metrics.json", "Exp 1: U-Net (R34) Baseline [256]", "#94a3b8"),
        ("exp3b_unet_r34_class_sampler", "val_metrics.json", "test_metrics.json", "Exp 3b: U-Net (R34) Full Recipe [256]", "#64748b"),
        ("exp4_deeplabv3p_r50d", "val_metrics.json", "test_metrics.json", "Exp 4: DeepLabV3+ (R50d) [256]", "#3b82f6"),
        ("exp7_upernet_convnext_b", "val_metrics.json", "test_metrics.json", "Exp 7: UPerNet (ConvNeXt-B) [256]", "#3b82f6"),
        ("exp5_unetpp_convnext_s", "val_metrics.json", "test_metrics.json", "Exp 5: U-Net++ (ConvNeXt-S) [256]", "#3b82f6"),
        ("exp6_segformer_mit_b3", "val_metrics.json", "test_metrics.json", "Exp 6: SegFormer (MiT-B3) [256]", "#2563eb"),
        ("exp8b_ctx512_unetpp_convnext_s", "val_metrics.json", "test_metrics.json", "Exp 8b: U-Net++ (ConvNeXt-S) [512]", "#8b5cf6"),
        ("exp8_ctx512_segformer_b3", "val_metrics.json", "test_metrics.json", "Exp 8: SegFormer (MiT-B3) [512]", "#8b5cf6"),
        ("exp11_ctx512_upernet_convnext_b_lovasz", "val_metrics.json", "test_metrics.json", "Exp 11: UPerNet (ConvNeXt-B)+Lovász [512]", "#7c3aed"),
        ("exp9_ctx512_segformer_b3_lovasz", "val_metrics.json", "test_metrics.json", "Exp 9: SegFormer (MiT-B3)+Lovász [512]", "#7c3aed"),
        ("exp10_ctx512_segformer_b4", "val_metrics.json", "test_metrics.json", "Exp 10: SegFormer (MiT-B4) [512]", "#6d28d9"),
        ("ensA_256_multiarch", "val_tta4_metrics.json", "test_tta1_metrics.json", "Ensemble A: 3-Arch Pure 256", "#059669"),
        ("ensB_512_multiarch", "val_tta4_metrics.json", "test_tta1_metrics.json", "Ensemble B: 3-Arch Pure 512", "#059669"),
        ("ensC_multiscale_5models", "val_tta1_metrics.json", "test_tta1_metrics.json", "Ensemble C: 5-Model Multi-Scale (256+512)", "#047857"),
    ]

    labels, val_s, test_s, cols = [], [], [], []
    for d, vf, tf, lbl, col in entries:
        vm = load_json(os.path.join(RUNS_DIR, d, vf))
        tm = load_json(os.path.join(RUNS_DIR, d, tf))
        labels.append(lbl)
        val_s.append(vm["mIoU"] * 100)
        test_s.append(tm["mIoU"] * 100)
        cols.append(col)

    y = np.arange(len(labels))
    h = 0.37
    fig, ax = plt.subplots(figsize=(13.5, 8.2), dpi=150, facecolor="white")
    ax.barh(y + h / 2, val_s, height=h, color="#60a5fa", edgecolor="white", label="Val mIoU (4 unseen hospitals)")
    ax.barh(y - h / 2, test_s, height=h, color=cols, edgecolor="white", label="Test mIoU (6 official hold-out hospitals)")

    for yi, vs, ts in zip(y, val_s, test_s):
        ax.text(vs + 0.25, yi + h / 2, f"{vs:.2f}%", va="center", fontsize=8.0, color="#1d4ed8")
        ax.text(ts + 0.25, yi - h / 2, f"{ts:.2f}%", va="center", fontsize=8.2, fontweight="bold", color="#0f172a")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.2)
    ax.set_xlim(50, max(max(val_s), max(test_s)) + 5.5)
    ax.set_xlabel("Macro mIoU (%)", fontsize=10.5, fontweight="bold")
    ax.set_title("Full Experimental Benchmark: Ablations, Architectures (256 vs 512), Self-Improvements & Ensembles", fontsize=12.5, fontweight="bold", pad=12)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=9.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig2_model_benchmark_all.png"), bbox_inches="tight", dpi=150)
    plt.close(fig)


def fig3_learning_curves():
    runs_plot = [
        ("exp1_baseline_unet_r34_ce", "Exp 1: U-Net R34 Baseline (256)", "#94a3b8", "--"),
        ("exp3b_unet_r34_class_sampler", "Exp 3b: U-Net R34 Full Recipe (256)", "#475569", "-"),
        ("exp5_unetpp_convnext_s", "Exp 5: U-Net++ ConvNeXt-S (256)", "#10b981", "-"),
        ("exp6_segformer_mit_b3", "Exp 6: SegFormer MiT-B3 (256)", "#2563eb", "--"),
        ("exp9_ctx512_segformer_b3_lovasz", "Exp 9: SegFormer MiT-B3 + Lovász (512)", "#7c3aed", "-"),
        ("exp10_ctx512_segformer_b4", "Exp 10: SegFormer MiT-B4 (512)", "#dc2626", "-"),
        ("exp11_ctx512_upernet_convnext_b_lovasz", "Exp 11: UPerNet ConvNeXt-B + Lovász (512)", "#f59e0b", "-"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.4), dpi=150, facecolor="white")
    for exp, lbl, col, ls in runs_plot:
        rows = load_history(exp)
        eps = [r["epoch"] for r in rows]
        va_miou = [r["val_mIoU"] * 100 for r in rows]
        tr_miou = [r["train_mIoU"] * 100 for r in rows]
        ax1.plot(eps, va_miou, color=col, linestyle=ls, linewidth=2.1, label=lbl)
        ax2.plot(eps, tr_miou, color=col, linestyle=ls, linewidth=2.0, label=lbl)

    ax1.set_title("A. Validation Macro mIoU Progression (4 Unseen Hospitals)", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=10); ax1.set_ylabel("Val mIoU (%)", fontsize=10)
    ax1.set_ylim(45, 67); ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="lower right", fontsize=8.0)

    ax2.set_title("B. Training Macro mIoU (Showing Cross-Hospital Generalization Gap)", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=10); ax2.set_ylabel("Train mIoU (%)", fontsize=10)
    ax2.set_ylim(35, 92); ax2.grid(True, linestyle="--", alpha=0.4)

    fig.suptitle("Training & Cross-Hospital Validation Dynamics Across Key Models", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig3_training_curves.png"), bbox_inches="tight", dpi=150)
    plt.close(fig)


def fig4_test_diagnostics():
    base_t = load_json(os.path.join(RUNS_DIR, "exp1_baseline_unet_r34_ce", "test_metrics.json"))
    b256_t = load_json(os.path.join(RUNS_DIR, "exp6_segformer_mit_b3", "test_metrics.json"))
    b512_t = load_json(os.path.join(RUNS_DIR, "exp10_ctx512_segformer_b4", "test_metrics.json"))
    ens_t = load_json(os.path.join(RUNS_DIR, "ensC_multiscale_5models", "test_tta1_metrics.json"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.0), dpi=150, facecolor="white", gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Left: Normalized Test Confusion Matrix of Ensemble C
    cm = np.array(ens_t["confusion_matrix"], dtype=np.float64)
    cm_n = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0) * 100.0
    names = ["Tumor", "Stroma", "Inflam", "Necrosis", "Other"]
    im = ax1.imshow(cm_n, cmap="Blues", vmin=0, vmax=100)
    ax1.set_xticks(range(5)); ax1.set_yticks(range(5))
    ax1.set_xticklabels(names, fontsize=9.5, rotation=20, ha="right")
    ax1.set_yticklabels(names, fontsize=9.5)
    ax1.set_xlabel("Predicted Class", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Ground Truth Class", fontsize=10, fontweight="bold")
    ax1.set_title(f"A. Final Ensemble Confusion Matrix on Test\n(8,455 patches, mIoU={ens_t['mIoU']*100:.2f}%, mDice={ens_t['mDice']*100:.2f}%)", fontsize=11, fontweight="bold")
    for i in range(5):
        for j in range(5):
            v = cm_n[i, j]
            ax1.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=9.5,
                     color="white" if v > 50 else "black", fontweight="bold" if i == j else "normal")
    plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, label="Row-normalized %")

    # Right: Per-Hospital mIoU across all 6 official Hold-Out Test Hospitals
    hosps = sorted(ens_t["per_hospital"].keys())
    x = np.arange(len(hosps))
    w = 0.20
    s_base = [base_t["per_hospital"][h]["mIoU"] * 100 for h in hosps]
    s_256 = [b256_t["per_hospital"][h]["mIoU"] * 100 for h in hosps]
    s_512 = [b512_t["per_hospital"][h]["mIoU"] * 100 for h in hosps]
    s_ens = [ens_t["per_hospital"][h]["mIoU"] * 100 for h in hosps]

    ax2.bar(x - 1.5 * w, s_base, width=w, color="#94a3b8", label="Exp 1: Baseline U-Net R34 (256)")
    ax2.bar(x - 0.5 * w, s_256, width=w, color="#3b82f6", label="Exp 6: SegFormer MiT-B3 (256)")
    ax2.bar(x + 0.5 * w, s_512, width=w, color="#7c3aed", label="Exp 10: SegFormer MiT-B4 (512)")
    b_ens = ax2.bar(x + 1.5 * w, s_ens, width=w, color="#059669", label="Ensemble C: Multi-Scale 5-Model")
    for bar in b_ens:
        v = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#065f46")

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"Hosp {h}" for h in hosps], fontsize=10, fontweight="bold")
    ax2.set_ylim(30, max(s_ens) + 8)
    ax2.set_ylabel("Macro mIoU (%)", fontsize=10, fontweight="bold")
    ax2.set_title("B. Cross-Hospital Generalization Across 6 Official Hold-Out Test Hospitals", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig4_test_diagnostics_hospitals.png"), bbox_inches="tight", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    fig1_ablation()
    fig2_full_benchmark()
    fig3_learning_curves()
    fig4_test_diagnostics()
    print("Generated all 4 publication figures in", OUT_DIR)
