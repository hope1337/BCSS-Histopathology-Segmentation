"""Figures: qualitative predictions, learning curves, params-vs-mIoU scatter."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import data as D
from src.utils import load_json

PALETTE = [
    "#000000", "#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6",
    "#bfef45", "#fabed4", "#469990", "#dcbeff", "#9a6324", "#fffac8", "#800000", "#aaffc3",
    "#808000", "#ffd8b1", "#000075", "#a9a9a9", "#00ff00", "#ff00ff",
]


def model_preds(run_dir: Path, names: list[str], device="cuda") -> np.ndarray:
    from src.eval import build_from_run
    model, cfg, _ = build_from_run(run_dir, device)
    ds = D.PatchDataset(root=cfg["_root"], names=names, split="test_final",
                        label_space=cfg["data"]["label_space"], img_size=cfg["data"]["img_size"],
                        train=False, norm=cfg["data"].get("norm", "imagenet"))
    loader = D.make_loader(ds, 4, 0, shuffle=False)
    preds = []
    with torch.inference_mode():
        for b in loader:
            x = b["image"].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()):
                logits = model(x)
            preds.append(logits.float().argmax(1).cpu().numpy())
    return np.concatenate(preds)


def pick_test_images(names: list[str], masks: Path, n_scan=250, n_pick=6) -> list[int]:
    """Prefer patches whose GT contains several classes, spread deterministically."""
    scores = []
    for i, nm in enumerate(names[:n_scan]):
        a = np.asarray(Image.open(masks / nm).convert("L"))
        valid = a[a != 0]
        scores.append((len(np.unique(valid)) if valid.size else 0, i))
    scores.sort(reverse=True)
    top = [i for _, i in scores[: max(n_pick * 6, n_pick)]]
    idx = np.linspace(0, len(top) - 1, n_pick).round().astype(int)
    return [top[i] for i in idx]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="outputs/runs")
    ap.add_argument("--tables", default="outputs/tables")
    ap.add_argument("--out", default="outputs/figures")
    ap.add_argument("--baseline", default="e0a_unet_r34")
    args = ap.parse_args()
    repo = Path(__file__).resolve().parents[1]
    out = repo / args.out
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(repo / args.tables / "main_results.csv")
    names = D.load_splits(repo / "outputs/splits.json")["test_final"]

    main = df[(df["label_space"] == "full21") & (df["id"] != "A1")]
    best_row = main.nlargest(1, "test_miou_mean").iloc[0]
    def first_run(exp: str) -> Path:
        cands = sorted(p for p in (repo / args.runs).glob(f"{exp}*") if (p / "metrics.json").exists())
        if not cands:
            raise SystemExit(f"no finished run for {exp}")
        return cands[0]
    base_run = first_run(args.baseline)
    best_run = first_run(best_row["exp"])
    print("baseline:", base_run.name, "| best:", best_run.name, f"(test mIoU {best_row['test_miou_mean']:.4f})")

    maskedir = Path(D.resolve_dirs(Path(os.environ.get("BCSS_ROOT", r"E:\Download Chrome\archive")), "test_final")[1])
    idx = pick_test_images(names, maskedir)
    picks = [names[i] for i in idx]
    preds_b = model_preds(base_run, picks)
    preds_g = model_preds(best_run, picks)

    fig, axes = plt.subplots(len(picks), 4, figsize=(4 * 3.4, len(picks) * 3.4))
    cmap = matplotlib.colors.ListedColormap(PALETTE)
    titles = ["image", "ground truth", f"baseline: {args.baseline}", f"best: {best_row['exp']}"]
    for r, nm in enumerate(picks):
        img = np.asarray(Image.open(Path(os.environ.get("BCSS_ROOT", r"E:\Download Chrome\archive")) / "BCSS_512/val_512" / nm).convert("RGB"))
        gt = np.asarray(Image.open(maskedir / nm).convert("L"))
        for c, arr in enumerate([img, gt, preds_b[r], preds_g[r]]):
            ax = axes[r, c]
            ax.imshow(arr, cmap=None if c == 0 else cmap, vmin=0 if c else None,
                      vmax=len(PALETTE) - 1 if c else None, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(titles[c], fontsize=12)
        axes[r, 0].set_ylabel(nm.split("_xmin")[0] + "\n" + nm.split("_MPP")[0].split("_xmin")[-1], fontsize=8)
    handles = [mpatches.Patch(color=PALETTE[c], label=f"{c} {n}") for c, n in enumerate(D.FULL21_NAMES) if c != 0]
    fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "qualitative_predictions.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / "qualitative_predictions.png")

    # learning curves (seed 0 of every experiment)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    full21 = {r["exp"] for _, r in df[df["label_space"] == "full21"].iterrows()}
    for exp in sorted({p.parent.name.rsplit("_s", 1)[0] for p in (repo / args.runs).glob("*/metrics.json")} & full21):
        mf = repo / args.runs / f"{exp}_s0" / "metrics.json"
        if not mf.exists():
            continue
        h = load_json(mf)["history"]
        ax.plot([x["epoch"] for x in h], [x["val_miou"] for x in h], label=exp, lw=1.6)
    ax.set_xlabel("epoch"); ax.set_ylabel("internal-val mIoU"); ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png", dpi=160)
    plt.close(fig)

    # params vs test mIoU (claim b)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for _, r in df[(df["label_space"] == "full21") & (df["img_size"] == 512)].iterrows():
        ax.scatter(r["params_M"], r["test_miou_mean"], s=40, label=r["exp"] if r["seeds"] == 1 else None)
        ax.annotate(r["id"], (r["params_M"], r["test_miou_mean"]), fontsize=7,
                    xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("total parameters (M)"); ax.set_ylabel("test mIoU")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "params_vs_miou.png", dpi=160)
    plt.close(fig)
    print("wrote learning_curves.png, params_vs_miou.png")


if __name__ == "__main__":
    main()
