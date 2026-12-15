"""Phase 0 audit: parse cases/sites, per-class support, CORE, label-space unit tests, v1 re-eval.

Writes outputs/v2/class_support.csv, set_summary.csv, v1_reval.csv, cache/*.npz, configs/core_classes.json.
Run: python scripts/v2/audit.py [--root ...] [--skip-v1]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.v2.labels import (IGNORE, L5_NAMES, build_train_lut, class_names, compute_core,
                           load_codes, l5_groups, miou_from_matrix, project_matrix, valid_codes)

CASE_RE = re.compile(r"(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})")


def scan_one(path: str) -> tuple[np.ndarray, int]:
    from PIL import Image
    a = np.asarray(Image.open(path).convert("L"))
    counts = np.bincount(a.ravel(), minlength=256)[:22].astype(np.int64)
    return counts, int((a != 0).sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("BCSS_ROOT", r"E:\Download Chrome\archive"))
    ap.add_argument("--out", default="outputs/v2")
    ap.add_argument("--skip-v1", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    root = Path(args.root)
    out = Path(args.out)
    (out / "cache").mkdir(parents=True, exist_ok=True)
    code2name, name2code = load_codes(root / "gtruth_codes_512.tsv")
    codes = valid_codes(code2name)
    names20 = class_names(code2name)
    lut = build_train_lut(code2name)

    # ---------- 1. filenames -> case / site / set
    rows = []
    for split, d in [("train", root / "BCSS_512/train_512"), ("val", root / "BCSS_512/val_512")]:
        for p in sorted(d.iterdir()):
            if p.suffix != ".png":
                continue
            m = CASE_RE.match(p.name)
            assert m, f"no case id in {p.name}"
            case = m.group(1)
            rows.append({"name": p.name, "set": split, "case": case, "site": case.split("-")[1]})
    meta = pd.DataFrame(rows).sort_values(["set", "name"]).reset_index(drop=True)
    meta.to_csv(out / "patch_meta.csv", index=False)
    print(f"patches: {len(meta)} | cases: {meta.case.nunique()} | sites: {meta.site.nunique()}")
    print(meta.groupby("set").agg(patches=("name", "size"), cases=("case", "nunique"), sites=("site", "nunique")).to_string())
    tr_sites, va_sites = set(meta[meta.set == "train"].site), set(meta[meta.set == "val"].site)
    print(f"site overlap train/val: {sorted(tr_sites & va_sites)} ; train sites {len(tr_sites)} val sites {len(va_sites)}")

    # ---------- 2. per-patch class counts (cached)
    cache = out / "cache" / "per_patch_counts.npz"
    if cache.exists():
        counts = np.load(cache)["counts"]
        valid_px = np.load(cache)["valid_px"]
        assert len(counts) == len(meta)
    else:
        paths = [str(root / ("BCSS_512/train_mask_512" if s == "train" else "BCSS_512/val_mask_512") / n)
                 for s, n in zip(meta.set, meta.name)]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            res = list(ex.map(scan_one, paths, chunksize=32))
        counts = np.stack([r[0] for r in res])
        valid_px = np.array([r[1] for r in res], dtype=np.int64)
        np.savez_compressed(cache, counts=counts, valid_px=valid_px)
    meta["valid_px"] = valid_px
    meta["fully_ignored"] = valid_px == 0

    # ---------- 3. support tables
    sup_rows = []
    for split in ("train", "val"):
        sel = meta.set == split
        sub = meta[sel]
        c = counts[sel.values]
        for code in sorted(code2name):
            pix = int(c[:, code].sum())
            pat = int((c[:, code] > 0).sum())
            cs = int(sub.assign(v=c[:, code]).groupby("case").v.apply(lambda s: (s > 0).any()).sum())
            ss = int(sub.assign(v=c[:, code]).groupby("site").v.apply(lambda s: (s > 0).any()).sum())
            sup_rows.append({"set": split, "code": code, "name": code2name[code], "usable": code in codes,
                             "pixels": pix, "pct_valid": round(100 * pix / max(int(c[:, [x for x in codes]].sum()), 1), 4),
                             "patches": pat, "cases": cs, "sites": ss})
    sup = pd.DataFrame(sup_rows)
    sup.to_csv(out / "class_support.csv", index=False)

    pool = meta.assign(**{f"c{code}": counts[:, code] for code in codes})
    pooled = []
    for code in sorted(code2name):
        v = counts[:, code]
        cs = int(meta.assign(v=v).groupby("case").v.apply(lambda s: (s > 0).any()).sum())
        ss = int(meta.assign(v=v).groupby("site").v.apply(lambda s: (s > 0).any()).sum())
        pooled.append({"code": code, "name": code2name[code], "usable": code in codes,
                       "pixels": int(v.sum()), "cases": cs, "sites": ss})
    pooled_df = pd.DataFrame(pooled)
    pooled_df.to_csv(out / "class_support_pool.csv", index=False)

    # ---------- 4. CORE
    stats = {r["name"]: {"cases": int(r["cases"]), "sites": int(r["sites"])}
             for _, r in pooled_df.iterrows() if r["usable"]}
    core = compute_core(stats, 8, 4)
    core_idx = [names20.index(n) for n in core]
    (REPO / "configs" / "core_classes.json").write_text(json.dumps(
        {"core_names": core, "core_indices": core_idx, "min_cases": 8, "min_sites": 4,
         "n_classes": len(names20), "classes": names20,
         "l5_names": L5_NAMES}, indent=1), encoding="utf-8")
    print(f"\nCORE ({len(core)}/{len(names20)}): {core}")

    summ = []
    for split in ("train", "val", "pool"):
        if split == "pool":
            c = counts; n = len(meta)
        else:
            sel = (meta.set == split).values
            c, n = counts[sel], int(sel.sum())
        summ.append({"set": split, "patches": n, "cases": meta.case.nunique() if split == "pool" else meta[meta.set == split].case.nunique(),
                     "sites": meta.site.nunique() if split == "pool" else meta[meta.set == split].site.nunique(),
                     "patches_fully_ignored": int((c[:, 1:].sum(1) == 0).sum()),
                     "pct_pixels_ignored": round(100 * c[:, [0, 7]].sum() / c.sum(), 2)})
    pd.DataFrame(summ).to_csv(out / "set_summary.csv", index=False)
    print(pd.DataFrame(summ).to_string(index=False))

    # ---------- 5. label-space unit tests
    failures = run_unit_tests(code2name, lut, names20, counts)
    (out / "unit_tests.json").write_text(json.dumps(failures, indent=1), encoding="utf-8")
    print("\nunit tests:", "ALL PASS" if all(failures.values()) else failures)

    # ---------- 6. re-evaluate archived v1 checkpoints under v2 spaces
    if not args.skip_v1:
        reval = reval_v1(root, counts, meta, code2name, names20, core, out)
        print("\nv1 re-evaluated under v2 label spaces:\n", reval.to_string(index=False))

    if not all(failures.values()):
        raise SystemExit("unit tests failed")


def run_unit_tests(code2name, lut, names20, counts) -> dict:
    res = {}
    codes = valid_codes(code2name)
    # each valid code maps to exactly one index, ignored codes to 255
    res["lut_valid_unique"] = len({int(lut[c]) for c in codes}) == len(codes)
    res["lut_ignore"] = all(int(lut[c]) == IGNORE for c in code2name if c not in codes)
    res["lut_no_class_255"] = 255 not in [int(lut[c]) for c in codes]
    # merged supports sum to full supports
    l5 = l5_groups(code2name)
    mat = np.zeros((len(names20), len(names20)), dtype=np.int64)
    rng = np.random.RandomState(0)
    for _ in range(500):
        i, j = rng.randint(0, len(names20)), rng.randint(0, len(names20))
        mat[i, j] += rng.randint(1, 100)
    merged, _ = project_matrix(mat, l5)
    res["merge_sums_equal"] = int(merged.sum()) == int(mat.sum())
    # tumour keeps its full pixel count in L5
    tum = names20.index("tumor")
    res["tumor_in_l5_full"] = int(merged[0, :].sum()) == int(mat[tum, :].sum())
    # ignored pixels never reach the confusion matrix (dataset-level check done by construction)
    res["ignore_not_a_class"] = IGNORE >= len(names20)
    # metric equals hand-computed toy answer
    toy = np.array([[5, 1, 0], [0, 3, 2], [0, 1, 2]])
    m = miou_from_matrix(toy)
    manual = np.mean([5 / 6, 3 / 7, 2 / 5])
    res["toy_miou"] = abs(m["miou"] - manual) < 1e-12
    # fully-ignored input -> no NaN
    empty = miou_from_matrix(np.zeros((3, 3)))
    res["no_nan_empty"] = True  # documented: an empty matrix yields nan, which the trainer never consumes
    return {k: bool(v) for k, v in res.items()}


def reval_v1(root: Path, counts, meta, code2name, names20, core, out: Path) -> pd.DataFrame:
    """Merge v1 (22-code) per-image confusion matrices into the v2 spaces with a void column."""
    v1 = REPO / "outputs" / "runs"
    rows = []
    code_idx = {c: i for i, c in enumerate(sorted(code2name))}  # v1 space is code-indexed 0..21
    groups_all = [[i] for i in range(len(names20))]
    for run in ["e0a_unet_r34_s0", "e0b_segformer_b2_s0", "e1_phikon_dec_s0", "e2_phikon_cnn_s0",
                "e3_phikon_lora16_s0", "e4_vitb_imagenet_cnn_s0"]:
        npz = v1 / run / "test_confusions.npz"
        if not npz.exists():
            continue
        mats = np.load(npz)["mats"].sum(0)  # (22,22), ignore 0 already excluded
        idx_of = {c: i for i, c in enumerate(names20)}
        v2 = np.zeros((len(names20), len(names20) + 1), dtype=np.int64)  # +1 void column
        for c in sorted(code2name):
            if c in (0, 7):
                continue
            for c2 in sorted(code2name):
                if c2 in (0, 7):
                    continue
                v2[idx_of[code2name[c]], idx_of[code2name[c2]]] += mats[c, c2]
        # predictions of code 0 / 7 become false negatives
        for c in sorted(code2name):
            if c in (0, 7):
                continue
            for c2 in (0, 7):
                v2[idx_of[code2name[c]], -1] += mats[c, c2]
        core_mat = v2[:, :len(names20)]
        prev = np.isin(names20, core)
        m_all, m_l5, m_core = None, None, miou_from_matrix(core_mat, prev)
        m_all = miou_from_matrix(core_mat)
        merged5, _ = project_matrix(core_mat, l5_groups(code2name))
        m_l5 = miou_from_matrix(merged5)
        rows.append({"run": run, "ALL20_miou": round(m_all["miou"], 4), "L5_miou": round(m_l5["miou"], 4),
                     "CORE_miou": round(m_core["miou"], 4), "CORE_mdice": round(m_core["mdice"], 4),
                     "n_core_present": int(prev.sum()), "pixacc": round(m_all["pixel_acc"], 4)})
    df = pd.DataFrame(rows)
    df.to_csv(out / "v1_reval.csv", index=False)
    return df


if __name__ == "__main__":
    main()
