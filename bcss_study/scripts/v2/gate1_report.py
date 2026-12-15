"""Fold balance table + pilot learning curves for Gate 1."""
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

from src.v2.labels import load_codes, valid_codes

ROOT = Path(r"E:\Download Chrome\archive")
OUT = REPO / "outputs/v2"


def fold_balance() -> pd.DataFrame:
    meta = pd.read_csv(OUT / "patch_meta.csv")
    counts = np.load(OUT / "cache/per_patch_counts.npz")["counts"]
    code2name, _ = load_codes(ROOT / "gtruth_codes_512.tsv")
    codes = valid_codes(code2name)
    names20 = [code2name[c] for c in codes]
    core = json.loads((REPO / "configs/core_classes.json").read_text())["core_names"]
    core_codes = [c for c in codes if code2name[c] in core]
    meta = meta.assign(**{f"c{c}": counts[:, c] for c in codes})
    meta["valid_px"] = counts[:, codes].sum(1)
    usable = meta[meta.valid_px > 0]
    pool_px = usable[[f"c{c}" for c in core_codes]].sum()
    s1 = json.loads((REPO / "splits/S1.json").read_text())

    rows = []
    for f in s1["folds"]:
        tr = usable[usable.name.isin(f["train"])]
        te = usable[usable.name.isin(f["test"])]
        te_valid = te[[f"c{c}" for c in core_codes]].values.sum()
        for c in core_codes:
            rows.append({"fold": f["fold"], "class": code2name[c],
                         "train_cases": int((tr.groupby("case")[f"c{c}"].sum() > 0).sum()),
                         "train_sites": int(tr.loc[tr[f"c{c}"] > 0, "site"].nunique()),
                         "test_cases": int((te.groupby("case")[f"c{c}"].sum() > 0).sum()),
                         "test_share_pct": round(100 * te[f"c{c}"].sum() / max(te_valid, 1), 3),
                         "pool_share_pct": round(100 * pool_px[f"c{c}"] / pool_px.sum(), 3)})
    df = pd.DataFrame(rows)
    df["share_ratio"] = (df.test_share_pct / df.pool_share_pct).round(2)
    df["outside_50"] = (df.share_ratio < 0.5) | (df.share_ratio > 1.5)
    df.to_csv(OUT / "tables/fold_balance.csv", index=False)

    # patch-level re-validation of the stored S1 folds (single source of truth for the gate report)
    for f in s1["folds"]:
        bad = df[(df.fold == f["fold"]) & df.outside_50]
        f["passes_share50"] = bool(len(bad) == 0)
        f["share50_fails"] = [f"{r['class']}={r['share_ratio']}" for _, r in bad.iterrows()]
    (REPO / "splits/S1.json").write_text(json.dumps(s1, indent=1))
    n_fail_folds = sum(1 for f in s1["folds"] if not f["passes_share50"])
    print(f"S1 folds failing the +-50% pixel-share check: {n_fail_folds}/5 "
          f"(details in outputs/v2/tables/fold_balance.csv)")

    # wide table: class x fold (train sites / test cases)
    wide = df.pivot(index="class", columns="fold", values=["train_sites", "train_cases", "share_ratio"])
    wide.to_csv(OUT / "tables/fold_balance_wide.csv")
    return df


def pilot_curves() -> None:
    plt.figure(figsize=(7.5, 4.2))
    for d in sorted((OUT / "runs").glob("pilot_*")):
        m = d / "metrics.json"
        if not m.exists() or "smoke" in d.name:
            continue
        data = json.loads(m.read_text())
        steps = [h["step"] for h in data["monitor"]]
        vals = [h["mon_miou"] for h in data["monitor"]]
        label = d.name.replace("pilot_", "").replace("_s0", "")
        plt.plot(steps, vals, marker="o", ms=3, lw=1.3, label=label)
    plt.xlabel("optimiser step"); plt.ylabel("monitor mIoU (S0 val, 256 patches, 8 classes)")
    plt.grid(alpha=0.3); plt.legend(fontsize=6.5, ncol=2)
    plt.tight_layout()
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT / "figures/pilot_curves.png", dpi=170)
    print("wrote", OUT / "figures/pilot_curves.png")


def summary() -> pd.DataFrame:
    rows = []
    for d in sorted((OUT / "runs").glob("pilot_*")):
        m = d / "metrics.json"
        if not m.exists() or "smoke" in d.name:
            continue
        data = json.loads(m.read_text())
        mon = data["monitor"]
        rows.append({"job": d.name.replace("pilot_", "").replace("_s0", ""),
                     "arm": data["arm"], "steps": data["steps"],
                     "mon_miou_250": next((h["mon_miou"] for h in mon if h["step"] == 250), np.nan),
                     "mon_miou_final": mon[-1]["mon_miou"],
                     "gain_250_to_end": mon[-1]["mon_miou"] - next((h["mon_miou"] for h in mon if h["step"] == 250), np.nan),
                     "sec_per_step": round(data["seconds_per_step"], 3),
                     "minutes": round(data["minutes"], 1), "peak_gb": round(data["peak_gb"], 2)})
    df = pd.DataFrame(rows).sort_values(["arm", "mon_miou_final"], ascending=[True, False])
    df.to_csv(OUT / "tables/pilot_results.csv", index=False)
    return df


if __name__ == "__main__":
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    fold_balance()
    pilot_curves()
    df = summary()
    print(df.to_string(index=False))
