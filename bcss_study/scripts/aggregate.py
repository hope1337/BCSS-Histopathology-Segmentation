"""Aggregate finished runs into tables (CSV + Markdown)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import FULL21_NAMES
from src.metrics import bootstrap_ci, bootstrap_ci_grouped
from src.utils import load_json

MAIN_IDS = ["E0a", "E0b", "E1", "E2", "E3", "E4"]

GROUP_LABELS = {
    "e0a_unet_r34": ("E0a", "U-Net ResNet34 (full FT)", "supervised CNN"),
    "e0b_segformer_b2": ("E0b", "SegFormer-B2 (full FT)", "supervised transformer"),
    "e1_phikon_dec": ("E1", "Phikon frozen + decoder", "frozen PFM"),
    "e2_phikon_cnn": ("E2", "Phikon frozen + CNN adapter", "frozen PFM + CNN"),
    "e3_phikon_lora16": ("E3", "Phikon + LoRA r16 + decoder", "PFM LoRA"),
    "e4_vitb_imagenet_cnn": ("E4", "ViT-B ImageNet + CNN adapter", "control"),
    "a1_e2_224": ("A1", "E2 @ 224", "ablation"),
    "a1_e2_448": ("A1", "E2 @ 448", "ablation"),
    "a2_e3_lora64": ("A2", "E3 LoRA r64", "ablation"),
    "a3_e2_ce": ("A3", "E2 CE only", "ablation"),
    "a3_e2_wce": ("A3", "E2 CE + inv-sqrt weights", "ablation"),
    "a3_e2_wce_dice": ("A3", "E2 CE+Dice + inv-sqrt weights", "ablation"),
    "a4_e2_main5": ("A4", "E2 main5 labels", "ablation"),
}


def collect(runs_dir: Path) -> pd.DataFrame:
    rows = []
    for run in sorted(runs_dir.iterdir()):
        mf = run / "metrics.json"
        if not mf.exists():
            continue
        m = load_json(mf)
        cfg = m["config"]
        gid, label, family = GROUP_LABELS.get(m["name"], (m["name"], m["name"], "other"))
        rows.append({
            "run": run.name, "exp": m["name"], "id": gid, "label": label, "family": family,
            "seed": m["seed"], "label_space": m["label_space"], "img_size": m["img_size"],
            "params_M": m["params_total"] / 1e6, "trainable_M": m["params_trainable"] / 1e6,
            "epochs_run": m["epochs_run"], "best_epoch": m["best_epoch"],
            "val_miou": m["val_best"]["miou"], "test_miou": m["test"]["miou"],
            "test_mdice": m["test"]["mdice"], "test_pixacc": m["test"]["pixel_acc"],
            "train_time_min": m["train_time_min"], "peak_gpu_gb": m["peak_gpu_gb"],
            "loss": cfg["train"].get("loss"), "class_weights": cfg["train"].get("class_weights", "none"),
            "lora_rank": (cfg["model"].get("lora") or {}).get("rank") if cfg["model"].get("lora") else None,
            "cnn_adapter": cfg["model"].get("cnn_adapter"),
            "backbone": cfg["model"].get("backbone") or cfg["model"].get("encoder") or cfg["model"].get("arch"),
        })
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["exp", "id", "label", "family", "label_space", "img_size", "params_M", "trainable_M"],
                   dropna=False)
    out = g.agg(
        seeds=("seed", "nunique"),
        val_miou_mean=("val_miou", "mean"), val_miou_std=("val_miou", "std"),
        test_miou_mean=("test_miou", "mean"), test_miou_std=("test_miou", "std"),
        test_mdice_mean=("test_mdice", "mean"), test_mdice_std=("test_mdice", "std"),
        pixacc_mean=("test_pixacc", "mean"),
        train_time_min=("train_time_min", "mean"), peak_gpu_gb=("peak_gpu_gb", "max"),
        epochs=("epochs_run", "mean"),
    ).reset_index()
    order = {k: i for i, k in enumerate(["E0a", "E0b", "E1", "E2", "E3", "E4", "A1", "A2", "A3", "A4"])}
    out["_o"] = out["id"].map(order).fillna(99)
    return out.sort_values(["_o", "exp"]).drop(columns="_o")


def fmt(mean, std, seeds, digits=4):
    if pd.isna(mean):
        return "-"
    if seeds and seeds > 1 and not pd.isna(std):
        return f"{mean:.{digits}f} ± {std:.{digits}f}"
    return f"{mean:.{digits}f}"


def write_tables(df: pd.DataFrame, summ: pd.DataFrame, out: Path, runs_root: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "runs_all.csv", index=False)
    cols = ["exp", "id", "label", "family", "label_space", "img_size", "params_M", "trainable_M", "seeds",
            "val_miou_mean", "test_miou_mean", "test_miou_std", "test_mdice_mean", "test_mdice_std",
            "pixacc_mean", "epochs", "train_time_min", "peak_gpu_gb"]
    summ[cols].to_csv(out / "main_results.csv", index=False)

    lines = ["# Main results (test_final = BCSS_512 val split, 2768 patches, never used for tuning)\n",
             "mIoU/mDice are averaged over the classes present in the ground truth of test_final "
             f"({len(FULL21_NAMES) - 1} possible tissue codes for full21, 5 for main5); code 0 (outside_roi) is ignored "
             "in both loss and metrics. Mean ± std is over seeds (1 seed -> no std).\n",
             "| exp | model | labels | px | params (trainable) | seeds | val mIoU | test mIoU | test mDice | epochs | time/run (min) | peak GB |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in summ.iterrows():
        lines.append("| {id} | {label} | {ls} | {px} | {p:.1f}M ({t:.1f}M) | {s} | {v} | {mi} | {md} | {e:.0f} | {tt:.0f} | {pk:.1f} |".format(
            id=r["id"], label=r["label"], ls=r["label_space"], px=r["img_size"], p=r["params_M"], t=r["trainable_M"],
            s=r["seeds"], v=fmt(r["val_miou_mean"], None, 1), mi=fmt(r["test_miou_mean"], r["test_miou_std"], r["seeds"]),
            md=fmt(r["test_mdice_mean"], r["test_mdice_std"], r["seeds"]), e=r["epochs"], tt=r["train_time_min"],
            pk=r["peak_gpu_gb"]))
    (out / "main_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # per-class IoU for the top 3 main experiments (architecture comparison, ablations excluded)
    top = summ[(summ["label_space"] == "full21") & summ["id"].isin(MAIN_IDS)].nlargest(3, "test_miou_mean")
    names = FULL21_NAMES if not top.empty else []
    rows_pc = []
    for _, r in top.iterrows():
        sub = df[df["exp"] == r["exp"]]
        per_class = {}
        for _, s in sub.iterrows():
            m = load_json(runs_root / s["run"] / "metrics.json")
            for k, v in m["test"]["per_class_iou"].items():
                per_class.setdefault(int(k), []).append(v)
        for k in sorted(per_class):
            rows_pc.append({"exp": r["exp"], "code": k, "class": names[k] if k < len(names) else str(k),
                            "iou_mean": float(np.mean(per_class[k])), "iou_std": float(np.std(per_class[k])),
                            "n_seeds": len(per_class[k])})
    pcd = pd.DataFrame(rows_pc)
    pcd.to_csv(out / "per_class_iou_top3.csv", index=False)
    md = ["# Per-class IoU on test_final - top 3 full21 models\n",
          "| class | " + " | ".join(top["exp"].tolist()) + " |",
          "|---|" + "---|" * len(top)]
    for cls in names[1:]:
        line = [cls]
        for _, r in top.iterrows():
            row = pcd[(pcd["exp"] == r["exp"]) & (pcd["class"] == cls)]
            line.append("-" if row.empty else f"{row.iloc[0]['iou_mean']:.3f}")
        md.append("| " + " | ".join(line) + " |")
    (out / "per_class_iou_top3.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="outputs/runs")
    ap.add_argument("--out", default="outputs/tables")
    ap.add_argument("--bootstrap-top", type=int, default=2)
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    df = collect(root / args.runs)
    if df.empty:
        raise SystemExit("no finished runs found")
    summ = summarise(df)
    write_tables(df, summ, root / args.out, root / args.runs)

    # bootstrap CI for the best full21 models (image-level and case-level)
    best = summ[(summ["label_space"] == "full21") & summ["id"].isin(MAIN_IDS)].nlargest(args.bootstrap_top, "test_miou_mean")
    splits = load_json(root / "outputs/splits.json")
    case_of = {n: n.split("_xmin")[0].split("-DX")[0] for n in splits["test_final"]}
    case_ids = np.array([case_of[n] for n in splits["test_final"]])
    ci_rows = []
    for _, r in best.iterrows():
        for _, s in df[df["exp"] == r["exp"]].iterrows():
            mats = np.load(root / args.runs / s["run"] / "test_confusions.npz")["mats"]
            ci = bootstrap_ci(mats, n_boot=1000, seed=0)
            ci_case = bootstrap_ci_grouped(mats, case_ids, n_boot=1000, seed=0)
            ci_rows.append({"exp": r["exp"], "run": s["run"], "test_miou": s["test_miou"],
                            "miou_lo": ci["miou_ci"][0], "miou_hi": ci["miou_ci"][1],
                            "mdice_lo": ci["mdice_ci"][0], "mdice_hi": ci["mdice_ci"][1],
                            "case_miou_lo": ci_case["miou_ci"][0], "case_miou_hi": ci_case["miou_ci"][1],
                            "case_mdice_lo": ci_case["mdice_ci"][0], "case_mdice_hi": ci_case["mdice_ci"][1]})
    pd.DataFrame(ci_rows).to_csv(root / args.out / "bootstrap_ci.csv", index=False)
    print(summ[["exp", "id", "label_space", "img_size", "seeds", "test_miou_mean", "test_mdice_mean"]].to_string(index=False))
    print(f"\nwrote {root/args.out}/main_results.{{csv,md}}, per_class_iou_top3.{{csv,md}}, bootstrap_ci.csv")


if __name__ == "__main__":
    main()
