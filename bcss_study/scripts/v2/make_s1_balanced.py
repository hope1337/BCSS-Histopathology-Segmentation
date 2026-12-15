"""Build S1 with a custom site assignment that balances per-fold class pixel share.

Replaces the sklearn StratifiedGroupKFold attempt for S1 only: 21 sites must be split into 5 folds
so that each fold's share of every CORE class is as close as possible to the pooled share, subject to
20-45 cases per fold and whole sites. Greedy seeding over 500 random orders + local swap search.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.v2.labels import load_codes, valid_codes

K = 5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="E:/Download Chrome/archive")
    ap.add_argument("--out", default="outputs/v2")
    args = ap.parse_args()
    root, out = Path(args.data), REPO / args.out
    code2name, name2code = load_codes(root / "gtruth_codes_512.tsv")
    codes = valid_codes(code2name)
    core = json.loads((REPO / "configs/core_classes.json").read_text())["core_names"]
    core_codes = [c for c in codes if code2name[c] in core]

    meta = pd.read_csv(out / "patch_meta.csv")
    counts = np.load(out / "cache/per_patch_counts.npz")["counts"]
    meta["valid_px"] = counts[:, codes].sum(1)
    u = meta[meta.valid_px > 0].reset_index(drop=True)
    c = counts[meta.valid_px.values > 0]

    case = pd.DataFrame({"case": u.case, "site": u.site})
    for code in codes:
        case[f"c{code}"] = c[:, code]
    case = case.groupby(["case", "site"], as_index=False).sum()
    case["n_patches"] = u.groupby("case").size().reindex(case.case).values
    sites = case.groupby("site").agg(cases=("case", "size"), patches=("n_patches", "sum"),
                                     **{f"c{x}": (f"c{x}", "sum") for x in codes}).reset_index()
    pool_total = sites[[f"c{x}" for x in core_codes]].values.sum()
    target_share = {x: sites[f"c{x}"].sum() / pool_total for x in core_codes}

    def fold_stats(assign: np.ndarray) -> np.ndarray:
        """assign: (n_sites,) fold index -> (K, n_core) pixel shares."""
        out = np.zeros((K, len(core_codes)))
        for k in range(K):
            sel = assign == k
            out[k] = sites.loc[sel, [f"c{x}" for x in core_codes]].values.sum(0) / max(
                sites.loc[sel, [f"c{x}" for x in codes]].values.sum(), 1)
        return out

    def penalty(assign: np.ndarray) -> float:
        shares = fold_stats(assign)
        ratio = shares / np.array([target_share[x] for x in core_codes])[None, :]
        w = np.sqrt(np.array([target_share[x] for x in core_codes]))[None, :]
        logr = np.log(np.clip(ratio, 1e-3, 1e3))
        pen = float((w * logr ** 2).sum())
        cases = np.array([sites.loc[assign == k, "cases"].sum() for k in range(K)])
        pen += 10.0 * float(((cases < 20) | (cases > 45)).sum())
        return pen

    n = len(sites)
    S = sites[[f"c{x}" for x in core_codes]].values.astype(float)      # (n, nc)
    Sall = sites[[f"c{x}" for x in codes]].values.sum(1).astype(float)  # (n,)
    NS = sites.cases.values.astype(int)
    tgt = np.array([target_share[x] for x in core_codes])
    w = np.sqrt(tgt)

    def pen_from(agg_core, agg_all, agg_cases) -> float:
        shares = agg_core / np.maximum(agg_all, 1)[:, None]
        logr = np.log(np.clip(shares / tgt[None, :], 1e-3, 1e3))
        p = float((w[None, :] * logr ** 2).sum())
        p += 10.0 * float(((agg_cases < 20) | (agg_cases > 45)).sum())
        return p

    best, best_pen = None, np.inf
    rng = np.random.RandomState(0)
    for trial in range(40):
        order = rng.permutation(n) if trial else np.argsort(-NS)
        agg_core = np.zeros((K, len(core_codes)))
        agg_all = np.zeros(K)
        agg_cases = np.zeros(K, dtype=int)
        assign = np.full(n, -1)
        for i in order:
            best_k, best_p = 0, np.inf
            for k in range(K):
                ac, aa, an = agg_core.copy(), agg_all.copy(), agg_cases.copy()
                ac[k] += S[i]; aa[k] += Sall[i]; an[k] += NS[i]
                p = pen_from(ac, aa, an)
                if p < best_p:
                    best_k, best_p = k, p
            assign[i] = best_k
            agg_core[best_k] += S[i]; agg_all[best_k] += Sall[i]; agg_cases[best_k] += NS[i]
        # limited local search
        for _ in range(2):
            improved = False
            for i in range(n):
                for k in range(K):
                    if k == assign[i]:
                        continue
                    ac = agg_core.copy(); aa = agg_all.copy(); an = agg_cases.copy()
                    ac[assign[i]] -= S[i]; aa[assign[i]] -= Sall[i]; an[assign[i]] -= NS[i]
                    ac[k] += S[i]; aa[k] += Sall[i]; an[k] += NS[i]
                    if pen_from(ac, aa, an) < pen_from(agg_core, agg_all, agg_cases) - 1e-9:
                        assign[i] = k
                        agg_core, agg_all, agg_cases = ac, aa, an
                        improved = True
            if not improved:
                break
        p = pen_from(agg_core, agg_all, agg_cases)
        if p < best_pen:
            best, best_pen = assign.copy(), p
    assign = best

    s1 = {"method": "custom site assignment (greedy + single-site local search), seed 0",
          "n_sites": int(n), "penalty": round(best_pen, 4), "folds": []}
    for k in range(K):
        te_sites = sorted(sites.loc[assign == k, "site"].tolist())
        test_cases = sorted(case[case.site.isin(te_sites)].case.tolist())
        train_cases = sorted(set(case.case) - set(test_cases))
        shares = fold_stats(assign)[k]
        rows = []
        for j, code in enumerate(core_codes):
            tr = case[case.case.isin(train_cases)]
            rows.append({"class": code2name[code],
                         "train_cases": int((tr[f"c{code}"] > 0).sum()),
                         "train_sites": int(tr.loc[tr[f"c{code}"] > 0, "site"].nunique()),
                         "test_cases": int((case[case.case.isin(test_cases)][f"c{code}"] > 0).sum()),
                         "share_ratio": round(float(shares[j] / target_share[code]), 2)})
        s1["folds"].append({"fold": k, "test_sites": te_sites, "test_cases": test_cases,
                            "train": u[~u.case.isin(test_cases)].name.tolist(),
                            "test": u[u.case.isin(test_cases)].name.tolist(),
                            "classes": rows,
                            "passes_share50": bool(all(0.5 <= r["share_ratio"] <= 1.5 for r in rows))})
    (REPO / "splits/S1.json").write_text(json.dumps(s1, indent=1))
    n_bad = sum(1 for f in s1["folds"] if not f["passes_share50"])
    print(f"folds failing +-50%: {n_bad}/5 | penalty {best_pen:.4f}")
    for f in s1["folds"]:
        bad = [f"{r['class']}={r['share_ratio']}" for r in f["classes"] if not (0.5 <= r["share_ratio"] <= 1.5)]
        print(f"  fold {f['fold']}: sites {f['test_sites']} cases {len(f['test_cases'])} "
              f"patches {len(f['test'])} fails={bad}")


if __name__ == "__main__":
    main()
