"""Aggregate all v2 runs: pooled out-of-fold metrics, per-site stats, paired case bootstrap, Holm.

Writes outputs/v2/tables/*.csv and outputs/v2/stats/*.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.v2.metrics import CLASSES20, CORE_NAMES, all_metrics, l5_groups, merge

B = 5000
SEED = 12345


def load_runs(out: Path):
    meta = pd.read_csv(out / "patch_meta.csv")[["name", "case", "site"]]
    runs = {}
    for d in sorted((out / "runs").iterdir()):
        mf = d / "metrics.json"
        cf = d / "test_confusions.npz"
        if not (mf.exists() and cf.exists()):
            continue
        m = json.loads(mf.read_text())
        cfg = m.get("config", {})
        if "tier" not in cfg:
            continue
        z = np.load(cf, allow_pickle=True)
        mats, names = z["mats"].astype(np.int64), z["names"].astype(str)
        key = (cfg["tier"], cfg["arm"], "off" if (cfg.get("aug", {}).get("hed", 0) == 0 and cfg.get("aug", {}).get("color", 0) == 0) else "on",
               cfg.get("loss"), cfg.get("split"))
        runs.setdefault(key, []).append({"run_id": d.name, "fold": cfg["fold"], "seed": cfg["seed"],
                                         "mats": mats, "names": names, "minutes": m["minutes"],
                                         "peak_gb": m["peak_gb"], "steps": m["steps"],
                                         "lr": cfg["lr"], "config": cfg})
    return runs, meta


def pool(fold_runs: list[dict], meta: pd.DataFrame):
    mats = np.concatenate([r["mats"] for r in fold_runs])
    names = np.concatenate([r["names"] for r in fold_runs])
    df = pd.DataFrame({"name": names}).merge(meta, on="name", how="left")
    assert df.site.notna().all(), "unmatched names"
    return mats, df


def case_cube(mats: np.ndarray, df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    cases = sorted(df.case.unique())
    s = df.case.values
    cube = np.stack([mats[s == c].sum(0) for c in cases])
    return cube, cases


def summary_from_cube(cube: np.ndarray, weights: np.ndarray, which: str) -> np.ndarray:
    """metrics for each arm: cube (A, C, 20, 20), weights (C,) -> array (A,)"""
    out = []
    for a in range(cube.shape[0]):
        m = np.tensordot(weights, cube[a], axes=(0, 0))
        out.append(all_metrics(m)[which])
    return np.array(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/v2")
    args = ap.parse_args()
    out = REPO / args.out
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "stats").mkdir(parents=True, exist_ok=True)
    runs, meta = load_runs(out)

    # ---------- per-run metrics
    rows = []
    for key, lst in runs.items():
        for r in lst:
            m = all_metrics(r["mats"].sum(0))
            rows.append({"run_id": r["run_id"], "tier": key[0], "arm": key[1], "aug": key[2], "loss": key[3],
                         "split": key[4], "fold": r["fold"], "seed": r["seed"], "steps": r["steps"],
                         "minutes": round(r["minutes"], 1), "peak_gb": round(r["peak_gb"], 2),
                         **{k: v for k, v in m.items() if not k.startswith("core_per_class")}})
    per_run = pd.DataFrame(rows).sort_values(["tier", "arm", "fold", "seed"])
    per_run.to_csv(out / "tables/runs_metrics.csv", index=False)

    # ---------- pooled out-of-fold S1 table
    s1_keys = sorted({k for k in runs if k[4] == "S1"})
    pooled_rows = []
    arm_cubes = {}
    for key in s1_keys:
        lst = runs[key]
        folds = sorted(r["fold"] for r in lst)
        if len(folds) != 5:
            print(f"skip {key}: only {len(folds)} folds")
            continue
        mats, df = pool(lst, meta)
        cube, cases = case_cube(mats, df)
        arm_cubes[key] = (cube, cases, df)
        m = all_metrics(mats.sum(0))
        pooled_rows.append({"tier": key[0], "arm": key[1], "aug": key[2], "loss": key[3],
                            "n_images": len(mats), "n_cases": len(cases),
                            **{k: v for k, v in m.items() if not k.startswith("core_per_class")}})
        # per-site
        site_rows = []
        for site, g in df.groupby("site"):
            sm = mats[df.site.values == site].sum(0)
            site_rows.append({"tier": key[0], "arm": key[1], "aug": key[2], "loss": key[3], "site": site,
                              "patches": int(len(g)), "gt_pixels": int(sm.sum()),
                              **{k: v for k, v in all_metrics(sm).items() if not k.startswith("core_per_class")}})
        (out / "tables").mkdir(exist_ok=True)
        pd.DataFrame(site_rows).to_csv(out / f"tables/site_{key[0]}_{key[1]}_{key[2]}_{key[3]}.csv", index=False)
        # per-class
        pc = [{"tier": key[0], "arm": key[1], "aug": key[2], "loss": key[3], "class": c,
               "iou": m["core_per_class_iou"][c], "support_px": m["core_per_class_support"][c]} for c in CORE_NAMES]
        pd.DataFrame(pc).to_csv(out / f"tables/perclass_{key[0]}_{key[1]}_{key[2]}_{key[3]}.csv", index=False)
    pooled = pd.DataFrame(pooled_rows).sort_values("core_miou", ascending=False)

    # RQ5: per-class IoU change (alt loss vs default) and which classes are ever predicted
    f0 = out / "tables/perclass_T0.1_pfm_adapter_on_ce_dice.csv"
    f1 = out / "tables/perclass_T1.3_pfm_adapter_on_wce_dice.csv"
    if f0.exists() and f1.exists():
        a = pd.read_csv(f0).set_index("class")
        b = pd.read_csv(f1).set_index("class")
        d = pd.DataFrame({"default_loss_iou": a.iou, "alt_loss_iou": b.iou,
                          "delta_alt_minus_default": b.iou - a.iou, "support_px": a.support_px}).reset_index()
        d["rare"] = d.support_px < 0.01 * d.support_px.sum()
        d.to_csv(out / "tables/rq5_perclass_delta.csv", index=False)
    pred_rows = []
    for key in s1_keys:
        if key[0] != "T0.1":
            continue
        mats = np.concatenate([r["mats"] for r in runs[key]]).sum(0)
        col, row = mats.sum(0), mats.sum(1)
        for i, name in enumerate(CLASSES20):
            pred_rows.append({"arm": key[1], "class": name, "core": name in CORE_NAMES,
                              "gt_px": int(row[i]), "pred_px": int(col[i]), "predicted": bool(col[i] > 0)})
    pd.DataFrame(pred_rows).to_csv(out / "tables/classes_predicted.csv", index=False)
    pooled.to_csv(out / "tables/pooled_s1.csv", index=False)
    print("=== pooled cross-site CV (S1, 5 folds, seed 0) ===")
    print(pooled[["tier", "arm", "aug", "loss", "core_miou", "core_mdice", "l5_miou", "m4main_iou",
                  "all20_miou", "pixel_acc", "n_cases"]].round(4).to_string(index=False))

    # ---------- per-site stats
    site_all = pd.concat([pd.read_csv(out / f"tables/site_{k[0]}_{k[1]}_{k[2]}_{k[3]}.csv") for k in arm_cubes], ignore_index=True)
    site_tot = site_all.groupby("site").gt_pixels.first()
    keep_sites = site_tot[site_tot >= 0.01 * site_tot.sum()].index
    site_all["excluded_small"] = ~site_all.site.isin(keep_sites)
    site_all.to_csv(out / "tables/site_stats.csv", index=False)
    ssum = site_all[~site_all.excluded_small].groupby(["tier", "arm", "aug", "loss"]).agg(
        mean_site=("core_miou", "mean"), worst_site=("core_miou", "min"), std_site=("core_miou", "std"),
        best_site=("core_miou", "max"), n_sites=("site", "nunique")).reset_index()
    ssum.to_csv(out / "tables/site_summary.csv", index=False)
    print("\n=== per-site (sites with >=1% of valid pixels) ===")
    print(ssum.round(4).to_string(index=False))

    # ---------- paired case bootstrap over the arms present in S1
    keys = list(arm_cubes.keys())
    cases_ref = arm_cubes[keys[0]][1]
    for k in keys:
        assert arm_cubes[k][1] == cases_ref, "case order mismatch across arms"
    cube = np.stack([arm_cubes[k][0] for k in keys], 0).astype(np.float64)  # (A, C, 20, 20)
    A, C = cube.shape[0], cube.shape[1]
    from src.v2.metrics import CORE_IDX
    P = np.zeros((5, len(CLASSES20)))
    for gi, g in enumerate(l5_groups()):
        P[gi, g] = 1
    rng = np.random.RandomState(SEED)
    boot = {m: np.zeros((B, A)) for m in ["core_miou", "core_mdice", "l5_miou", "m4main_iou", "all20_miou"]}

    def _iou(tp, row, col):
        den = row + col - tp
        return np.where(den > 0, tp / np.maximum(den, 1e-12), np.nan)

    ci = np.array(CORE_IDX)
    for b in range(B):
        idx = rng.randint(0, C, size=C)
        w = np.bincount(idx, minlength=C).astype(np.float64)
        mats = np.tensordot(w, cube, axes=([0], [1]))          # (A, 20, 20)
        tp = np.diagonal(mats, axis1=1, axis2=2)               # (A, 20)
        row = mats.sum(2)
        col = mats.sum(1)
        den = row + col - tp
        iou = _iou(tp, row, col)
        dice = np.where(den > 0, 2 * tp / np.maximum(row + col, 1e-12), np.nan)
        present = row > 0
        boot["all20_miou"][b] = np.nanmean(np.where(present, iou, np.nan), axis=1)
        core_ok = present[:, ci]
        boot["core_miou"][b] = np.nanmean(np.where(core_ok, iou[:, ci], np.nan), axis=1)
        boot["core_mdice"][b] = np.nanmean(np.where(core_ok, dice[:, ci], np.nan), axis=1)
        m5 = np.einsum("ij,ajk,lk->ail", P, mats, P)
        tp5 = np.diagonal(m5, axis1=1, axis2=2)
        r5 = m5.sum(2)
        c5 = m5.sum(1)
        iou5 = _iou(tp5, r5, c5)
        p5 = r5 > 0
        boot["l5_miou"][b] = np.nanmean(np.where(p5, iou5, np.nan), axis=1)
        boot["m4main_iou"][b] = np.nanmean(np.where(p5[:, :4], iou5[:, :4], np.nan), axis=1)
        if b % 1000 == 0:
            print(f"  bootstrap {b}/{B}", flush=True)

    # point estimates recomputed with the same present-mask rule
    for a, k in enumerate(keys):
        m = cube[a].sum(0)
        tp = np.diag(m); row = m.sum(1); col = m.sum(0)
        assert abs(all_metrics(m)["core_miou"] - np.nanmean(_iou(tp, row, col)[ci][row[ci] > 0])) < 1e-12

    def label(k):
        return f"{k[0]}|{k[1]}|aug={k[2]}|loss={k[3]}"

    ci_rows = []
    for a, k in enumerate(keys):
        row = {"key": label(k)}
        for m in boot:
            lo, hi = np.percentile(boot[m][:, a], [2.5, 97.5])
            pt = pooled[(pooled.arm == k[1]) & (pooled.aug == k[2]) & (pooled.loss == k[3]) & (pooled.tier == k[0])][m].iloc[0]
            row.update({f"{m}": pt, f"{m}_lo": lo, f"{m}_hi": hi})
        ci_rows.append(row)
    pd.DataFrame(ci_rows).to_csv(out / "stats/arm_ci.csv", index=False)

    # ---------- pairwise differences + Holm over confirmatory family C1..C7
    def find_idx(tier, arm, aug="on", loss=None):
        for a, k in enumerate(keys):
            if k[0] == tier and k[1] == arm and k[2] == aug and (loss is None or k[3] == loss):
                return a
        return None

    best_pfm = None
    cand = [k for k in keys if k[0] == "T0.1" and k[1] in ("pfm_adapter", "pfm_dec") and k[2] == "on"]
    if cand:
        # T1.2/T1.3 were run on the PFM arm that is statistically tied for best (C3 p=0.57);
        # pick the arm that actually carries the ablations, documented in report_draft.md
        ablated = {k[1] for k in keys if k[0] in ("T1.2", "T1.3")}
        cand = [k for k in cand if k[1] in ablated] or cand
        cand.sort(key=lambda k: -pooled[(pooled.arm == k[1]) & (pooled.aug == k[2]) & (pooled.loss == k[3]) &
                                        (pooled.tier == k[0])].core_miou.iloc[0])
        best_pfm = cand[0][1]
    pairs = []
    if find_idx("T0.1", "pfm_adapter") is not None:
        for other in ["unet_r34", "segformer_b2", "pfm_dec", "vitin_adapter"]:
            if find_idx("T0.1", other) is not None:
                pairs.append((f"C{[1, 2, 3, 4][['unet_r34', 'segformer_b2', 'pfm_dec', 'vitin_adapter'].index(other)]}: "
                              f"PFM-Adapter vs {other}", find_idx("T0.1", "pfm_adapter"), find_idx("T0.1", other)))
    if find_idx("T0.1", "segformer_b2") is not None and find_idx("T0.1", "unet_r34") is not None:
        pairs.append(("C5: SegFormer-B2 vs UNet-R34", find_idx("T0.1", "segformer_b2"), find_idx("T0.1", "unet_r34")))
    if best_pfm:
        off = find_idx("T1.2", best_pfm, aug="off")
        on = find_idx("T0.1", best_pfm, aug="on")
        if off is not None and on is not None:
            pairs.append((f"C6: colour ON vs OFF ({best_pfm})", on, off))
        alt = find_idx("T1.3", best_pfm)
        if alt is not None and on is not None:
            pairs.append((f"C7: default vs alternative loss ({best_pfm})", on, alt))
    pw = []
    for name, ia, ib in pairs:
        d = boot["core_miou"][:, ia] - boot["core_miou"][:, ib]
        lo, hi = np.percentile(d, [2.5, 97.5])
        p = 2 * min((d <= 0).mean(), (d >= 0).mean())
        pw.append({"comparison": name, "arm_a": label(keys[ia]), "arm_b": label(keys[ib]),
                   "delta_a_minus_b": float(boot["core_miou"][:, ia].mean() - boot["core_miou"][:, ib].mean()),
                   "ci_lo": float(lo), "ci_hi": float(hi), "p_raw": float(max(p, 1.0 / B)),
                   "ci_excludes_zero": bool(lo > 0 or hi < 0)})
    pwd = pd.DataFrame(pw)
    if len(pwd):
        order = np.argsort(pwd.p_raw.values)
        m = len(pwd)
        adj = np.empty(m)
        prev = 0.0
        for rank, i in enumerate(order):
            val = min(1.0, pwd.p_raw.values[i] * (m - rank))
            prev = max(prev, val)
            adj[i] = prev
        pwd["p_holm"] = adj
        pwd["significant_holm"] = (pwd.p_holm < 0.05) & pwd.ci_excludes_zero
    pwd.to_csv(out / "stats/pairwise_holm.csv", index=False)
    print("\n=== confirmatory comparisons (paired case bootstrap, Holm) ===")
    print(pwd.round(4).to_string(index=False))

    # ---------- S2 (official) seeds
    s2 = per_run[per_run.split == "S2"]
    if len(s2):
        agg = s2.groupby(["arm", "aug", "loss"]).agg(
            seeds=("seed", "nunique"), core_miou_mean=("core_miou", "mean"), core_miou_std=("core_miou", "std"),
            core_mdice_mean=("core_mdice", "mean"), l5_miou_mean=("l5_miou", "mean"),
            m4main_mean=("m4main_iou", "mean"), all20_mean=("all20_miou", "mean"),
            pixacc_mean=("pixel_acc", "mean"), minutes=("minutes", "mean"), peak_gb=("peak_gb", "max")).reset_index()
        agg.to_csv(out / "tables/official_s2.csv", index=False)
        print("\n=== S2 official (mean +- std over seeds) ===")
        print(agg.round(4).to_string(index=False))
        s2.to_csv(out / "tables/official_s2_runs.csv", index=False)

    # ---------- RQ verdicts
    lines = ["# RQ verdicts (auto-generated from outputs/v2/stats)\n",
             "| RQ | hypothesis | verdict | evidence |", "|---|---|---|---|"]
    if len(pwd):
        def get(prefix):
            r = pwd[pwd.comparison.str.startswith(prefix)]
            return r.iloc[0] if len(r) else None
        c1 = get("C1")
        c4 = get("C4")
        c2 = get("C2")
        c6 = get("C6")
        c7 = get("C7")
        def verdict(r, higher_a_supports: bool = True):
            if r is None:
                return "not tested"
            if r.significant_holm:
                good = (r.delta_a_minus_b > 0) if higher_a_supports else (r.delta_a_minus_b < 0)
                return "supported" if good else "contradicted"
            return "not distinguishable"
        lines.append(f"| RQ2/H2 | PFM arms beat UNet-R34 cross-site | {verdict(c1)} | C1 delta {c1.delta_a_minus_b:+.4f} "
                     f"[{c1.ci_lo:+.4f},{c1.ci_hi:+.4f}] p_holm={c1.p_holm:.3g} |" if c1 is not None else "| RQ2/H2 | not tested | | |")
        lines.append(f"| RQ3/H3 | PFM-Adapter > ViT-IN-Adapter | {verdict(c4)} | C4 delta {c4.delta_a_minus_b:+.4f} "
                     f"[{c4.ci_lo:+.4f},{c4.ci_hi:+.4f}] p_holm={c4.p_holm:.3g} |" if c4 is not None else "| RQ3/H3 | not tested | | |")
        lines.append(f"| RQ3 | PFM-Adapter vs SegFormer-B2 | {verdict(c2)} | C2 delta {c2.delta_a_minus_b:+.4f} "
                     f"[{c2.ci_lo:+.4f},{c2.ci_hi:+.4f}] p_holm={c2.p_holm:.3g} |" if c2 is not None else "| RQ3 | not tested | | |")
        lines.append(f"| RQ4/H4 | colour/HED ON beats OFF | {verdict(c6)} | C6 delta(ON-OFF) {c6.delta_a_minus_b:+.4f} "
                     f"[{c6.ci_lo:+.4f},{c6.ci_hi:+.4f}] p_holm={c6.p_holm:.3g} |" if c6 is not None else "| RQ4/H4 | not tested | | |")
        lines.append(f"| RQ5/H5 | alternative loss (wce) beats default | {verdict(c7, higher_a_supports=False)} | "
                     f"C7 delta(default-alt) {c7.delta_a_minus_b:+.4f} [{c7.ci_lo:+.4f},{c7.ci_hi:+.4f}] "
                     f"p_holm={c7.p_holm:.3g} |" if c7 is not None else "| RQ5/H5 | not tested | | |")
    lines.append(f"\nB={B} paired case-bootstrap replicates, seed {SEED}, 95% percentile intervals; "
                 f"Holm over {len(pwd)} confirmatory comparisons; 'significant' requires both Holm p<0.05 and CI excluding 0.")
    (out / "tables/rq_verdicts.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nwrote tables + stats")


if __name__ == "__main__":
    main()
