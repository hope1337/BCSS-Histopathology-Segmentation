"""Phase 1 splits: S0 pilot (site-grouped holdout from train_512), S1 cross-site CV,
S1b in-site CV, S2 official. Fully-ignored patches are dropped everywhere.

Writes splits/S0.json, S1.json, S1b.json, S2.json plus outputs/v2/split_report.csv.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.v2.labels import load_codes, valid_codes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("BCSS_ROOT", r"E:\Download Chrome\archive"))
    ap.add_argument("--out", default="outputs/v2")
    ap.add_argument("--splits", default="splits")
    args = ap.parse_args()
    root, out, spdir = Path(args.root), Path(args.out), Path(args.splits)
    spdir.mkdir(exist_ok=True)

    meta = pd.read_csv(out / "patch_meta.csv")
    counts = np.load(out / "cache/per_patch_counts.npz")["counts"]
    code2name, _ = load_codes(root / "gtruth_codes_512.tsv")
    codes = valid_codes(code2name)
    names20 = [code2name[c] for c in codes]
    core = json.loads((REPO / "configs/core_classes.json").read_text())["core_names"]
    core_codes = [c for c in codes if code2name[c] in core]

    meta = meta.assign(**{f"c{c}": counts[:, c] for c in codes})
    meta["valid_px"] = counts[:, codes].sum(1)
    usable = meta[meta.valid_px > 0].reset_index(drop=True)
    dropped = meta[meta.valid_px == 0]
    print(f"patches kept {len(usable)}, dropped fully-ignored {len(dropped)}")

    # per-case aggregates
    case = usable.groupby("case").agg(site=("site", "first"), patches=("name", "size"),
                                      **{f"c{c}": (f"c{c}", "sum") for c in codes}).reset_index()
    case["dominant"] = case[[f"c{c}" for c in core_codes]].values.argmax(1)
    pool_px = case[[f"c{c}" for c in codes]].sum()
    print(f"cases {len(case)}, sites {case.site.nunique()}")

    pool_share = {c: float(pool_px[f"c{c}"] / pool_px.sum()) for c in codes}

    def fold_stats(train_cases, test_cases) -> dict:
        tr = case[case.case.isin(train_cases)]
        te = case[case.case.isin(test_cases)]
        te_valid = float(te[[f"c{c}" for c in codes]].values.sum())
        rows = []
        for c in core_codes:
            share = float(te[f"c{c}"].sum() / max(te_valid, 1)) / max(pool_share[c], 1e-9)
            rows.append({"class": code2name[c],
                         "train_cases": int((tr[f"c{c}"] > 0).sum()),
                         "train_sites": int(tr.loc[tr[f"c{c}"] > 0, "site"].nunique()),
                         "test_cases": int((te[f"c{c}"] > 0).sum()),
                         "share_ratio": share})
        return {"n_train_cases": len(tr), "n_test_cases": len(te),
                "train_sites": sorted(tr.site.unique()), "test_sites": sorted(te.site.unique()),
                "classes": rows}

    def acceptance(st: dict, min_sites=2, min_cases=4, tol=0.5, min_test_cases=20,
                   max_test_cases=45, waive_rare=False) -> tuple[bool, list[str]]:
        fails = []
        if min_test_cases is not None and not (min_test_cases <= st["n_test_cases"] <= max_test_cases):
            fails.append(f"test cases {st['n_test_cases']} outside {min_test_cases}-{max_test_cases}")
        for r in st["classes"]:
            if r["train_sites"] < min_sites or r["train_cases"] < min_cases:
                fails.append(f"{r['class']}: train sites {r['train_sites']} cases {r['train_cases']}")
            if not (1 - tol <= r["share_ratio"] <= 1 + tol):
                rare = pool_share[code_by_name(r["class"])] < 0.005
                if not (waive_rare and rare):
                    fails.append(f"{r['class']}: test share / pooled share = {r['share_ratio']:.2f}")
        return len(fails) == 0, fails

    def code_by_name(n):
        return [c for c in codes if code2name[c] == n][0]

    # relaxation cascade (documented in gate1_report.md): strict first, then wider pixel-share
    # tolerance, then the hard floor of 2 training sites.
    LEVELS = [(3, 0.5, False), (3, 1.0, False), (2, 1.0, False), (2, 1.0, True)]

    # ---------------- S0: from train_512 only, hold out whole sites
    tr_cases = case[case.site.isin(set(meta[meta.set == "train"].site))]
    sites = sorted(tr_cases.site.unique())
    target = 0.2 * len(tr_cases)
    best = None
    for level, (ms, tol, waive) in enumerate(LEVELS):
        for k in (2, 3, 4):
            for seed in range(50):
                rng = np.random.RandomState(seed)
                picked = [str(s) for s in rng.choice(sites, size=k, replace=False)]
                val = tr_cases[tr_cases.site.isin(picked)]
                if abs(len(val) - target) > 0.5 * target:
                    continue
                st = fold_stats(tr_cases.case, val.case)
                ok, fails = acceptance(st, min_sites=ms, tol=tol, min_test_cases=15, waive_rare=waive)
                cand = {"sites": picked, "n_val_cases": len(val), "stats": st, "ok": ok,
                        "fails": fails, "seed": seed, "k": k, "level": level, "min_sites": ms, "tol": tol, "waive_rare": waive}
                if best is None or (ok, -len(fails)) > (best["ok"], -len(best["fails"])):
                    best = cand
                if ok:
                    break
            if best and best["ok"]:
                break
        if best and best["ok"]:
            break
    assert best, "could not build S0"
    s0_val_cases = tr_cases[tr_cases.site.isin(best["sites"])].case.tolist()
    s0 = {"val_sites": best["sites"], "seed": best["seed"], "relaxation_level": best["level"],
          "min_sites": best["min_sites"], "share_tol": best["tol"],
          "train": usable[(usable.set == "train") & (~usable.case.isin(s0_val_cases))].name.tolist(),
          "val": usable[(usable.set == "train") & (usable.case.isin(s0_val_cases))].name.tolist(),
          "stats": best["stats"], "acceptance_ok": best["ok"], "acceptance_fails": best["fails"]}
    (spdir / "S0.json").write_text(json.dumps(s0, indent=1))
    print(f"S0: val sites {best['sites']} ({len(s0['val'])} patches, {best['n_val_cases']} cases) "
          f"ok={best['ok']} level={best['level']} fails={best['fails'][:3]}")

    # ---------------- S1: cross-site 5-fold, search seeds, relaxation cascade
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True)
    best_s1 = None
    for level, (ms, tol, waive) in enumerate(LEVELS):
        for seed in range(200):
            splits = list(skf.split(case, y=case.dominant, groups=case.site))
            folds, score, allok = [], 0, True
            for fi, (tr_i, te_i) in enumerate(splits):
                st = fold_stats(case.case.iloc[tr_i], case.case.iloc[te_i])
                ok, fails = acceptance(st, min_sites=ms, tol=tol, waive_rare=waive)
                allok &= ok
                score += len(st["classes"]) - len(fails)
                folds.append({"fold": fi, "test_cases": sorted(case.case.iloc[te_i]),
                              "stats": st, "passes": ok, "fails": fails})
            cand = {"seed": seed, "folds": folds, "all_ok": allok, "level": level,
                    "min_sites": ms, "tol": tol}
            if best_s1 is None or (allok, -sum(len(f["fails"]) for f in folds)) > (
                    best_s1["all_ok"], -sum(len(f["fails"]) for f in best_s1["folds"])):
                best_s1 = cand
            if allok:
                break
        if best_s1 and best_s1["all_ok"]:
            break
    assert best_s1, "no S1 candidate"

    s1 = {"seed": best_s1["seed"], "all_folds_pass": best_s1["all_ok"],
          "relaxation_level": best_s1["level"], "min_sites": best_s1["min_sites"],
          "share_tol": best_s1["tol"], "folds": []}
    for f in best_s1["folds"]:
        trn = usable[(usable.case.isin(case.case) & (~usable.case.isin(f["test_cases"])))].name.tolist()
        tst = usable[usable.case.isin(f["test_cases"])].name.tolist()
        s1["folds"].append({"fold": f["fold"], "train": trn, "test": tst,
                            "test_sites": f["stats"]["test_sites"], "stats": f["stats"],
                            "passes": f["passes"], "fails": f["fails"]})
    (spdir / "S1.json").write_text(json.dumps(s1, indent=1))
    print(f"S1: seed {best_s1['seed']} all_folds_pass={best_s1['all_ok']}")
    for f in s1["folds"]:
        print(f"  fold {f['fold']}: test sites {f['test_sites']} patches {len(f['test'])} "
              f"cases {f['stats']['n_test_cases']} pass={f['passes']} {f['fails'][:2]}")

    # ---------------- S1b: in-site 5-fold (group = case)
    skf2 = StratifiedGroupKFold(n_splits=5, shuffle=True)
    s1b = {"folds": []}
    for seed in range(50):
        splits = list(skf2.split(case, y=case.dominant, groups=case.case))
        sizes = [len(te) for _, te in splits]
        if max(sizes) <= 45 and min(sizes) >= 20:
            s1b["seed"] = seed
            for fi, (tr_i, te_i) in enumerate(splits):
                te_cases = sorted(case.case.iloc[te_i])
                trn = usable[(~usable.case.isin(te_cases))].name.tolist()
                tst = usable[usable.case.isin(te_cases)].name.tolist()
                s1b["folds"].append({"fold": fi, "train": trn, "test": tst, "test_cases": te_cases})
            break
    assert s1b["folds"], "could not build S1b"
    (spdir / "S1b.json").write_text(json.dumps(s1b, indent=1))
    print(f"S1b: seed {s1b['seed']} folds {[len(f['test']) for f in s1b['folds']]}")

    # ---------------- S2: official
    s2 = {"train": usable[usable.set == "train"].name.tolist(),
          "test": usable[usable.set == "val"].name.tolist()}
    (spdir / "S2.json").write_text(json.dumps(s2, indent=1))

    # ---------------- assertions + report
    def assert_disjoint(a, b, label):
        assert not (set(a) & set(b)), f"{label}: case overlap"
    for f in s1["folds"]:
        assert_disjoint(f["train"], f["test"], f"S1 fold {f['fold']}")
    for f in s1b["folds"]:
        assert_disjoint(f["train"], f["test"], f"S1b fold {f['fold']}")
    assert_disjoint(s2["train"], s2["test"], "S2")

    rows = []
    for tag, folds in [("S0", [{"fold": 0, "train": s0["train"], "test": s0["val"]}]),
                       ("S1", s1["folds"]), ("S1b", s1b["folds"]), ("S2", [{"fold": 0, "train": s2["train"], "test": s2["test"]}])]:
        for f in folds:
            tr_cases = usable[usable.name.isin(f["train"])].case.nunique()
            te_cases = usable[usable.name.isin(f["test"])].case.nunique()
            tr_sites = sorted(usable[usable.name.isin(f["train"])].site.unique())
            te_sites = sorted(usable[usable.name.isin(f["test"])].site.unique())
            rows.append({"split": tag, "fold": f["fold"], "train_patches": len(f["train"]),
                         "test_patches": len(f["test"]), "train_cases": tr_cases, "test_cases": te_cases,
                         "train_sites": len(tr_sites), "test_sites": len(te_sites),
                         "site_overlap": len(set(tr_sites) & set(te_sites)),
                         "test_site_list": ";".join(te_sites)})
    pd.DataFrame(rows).to_csv(out / "split_report.csv", index=False)
    print("\n", pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
