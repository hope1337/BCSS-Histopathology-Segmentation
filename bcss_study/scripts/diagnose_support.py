"""Check 1/8: per-class support (pixels, patches, cases) for train_final / internal_val / test_final,
plus ignored-pixel fractions, per-site support and the effect of dropping all-background patches.

Writes outputs/tables/class_support.csv, split_summary.csv, site_support.csv and
outputs/tables/train_drop_effect.csv.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = r"E:\Download Chrome\archive"
CASE_RE = re.compile(r"(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})")
NAMES = ["outside_roi", "tumor", "stroma", "lymphocytic_infiltrate", "necrosis_or_debris",
         "glandular_secretions", "blood", "exclude", "metaplasia_NOS", "fat", "plasma_cells",
         "other_immune_infiltrate", "mucoid_material", "normal_acinus_or_duct", "lymphatics",
         "undetermined", "nerve", "skin_adnexa", "blood_vessel", "angioinvasion", "dcis", "other"]


def scan_one(path: str) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(Image.open(path).convert("L"))
    counts = np.bincount(a.ravel(), minlength=256)[:22].astype(np.int64)
    present = np.zeros(22, dtype=np.int64)
    present[counts > 0] = 1
    return counts, present


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--splits", default="outputs/splits.json")
    ap.add_argument("--out", default="outputs/tables")
    args = ap.parse_args()
    root = Path(args.root)
    splits = json.loads(Path(args.splits).read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    mask_dirs = {"train_final": root / "BCSS_512/train_mask_512",
                 "internal_val": root / "BCSS_512/train_mask_512",
                 "test_final": root / "BCSS_512/val_mask_512"}

    rows, split_rows, site_rows = [], [], []
    site_support = defaultdict(lambda: np.zeros(22, dtype=np.int64))
    for split in ("train_final", "internal_val", "test_final"):
        names = splits[split]
        paths = [str(mask_dirs[split] / n) for n in names]
        with ProcessPoolExecutor(max_workers=8) as ex:
            res = list(ex.map(scan_one, paths, chunksize=32))
        counts = np.sum([r[0] for r in res], axis=0)
        patches = np.sum([r[1] for r in res], axis=0)
        cases = defaultdict(set)
        for n in names:
            c = CASE_RE.match(n).group(1)
            cases[c].add(n)
        # per-case support
        case_support = {}
        for i, n in enumerate(names):
            c = CASE_RE.match(n).group(1)
            case_support.setdefault(c, np.zeros(22, dtype=np.int64))
            case_support[c] += res[i][1]
        for c, sup in case_support.items():
            site_support[c.split("-")[1]] += sup
            site_rows.append({"split": split, "site": c.split("-")[1], "case": c,
                              "patches": len(cases[c]), "classes_present": int((sup > 0).sum())})
        valid = counts.sum() - counts[0]
        for code in range(22):
            rows.append({"split": split, "code": code, "name": NAMES[code],
                         "pixels": int(counts[code]),
                         "pct_of_valid": round(100 * counts[code] / max(valid, 1), 4),
                         "patches_present": int(patches[code]),
                         "pct_patches": round(100 * patches[code] / len(names), 2),
                         "cases_present": int(sum(1 for s in case_support.values() if s[code] > 0))})
        split_rows.append({"split": split, "n_patches": len(names), "n_cases": len(cases),
                           "total_pixels": int(counts.sum()),
                           "ignored_pixels_code0": int(counts[0]),
                           "pct_ignored": round(100 * counts[0] / counts.sum(), 2),
                           "classes_present_in_gt": int((counts[1:] > 0).sum()),
                           "patches_fully_ignored": int(sum(1 for r in res if r[0][1:].sum() == 0))})

    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(out / "class_support.csv", index=False)
    pd.DataFrame(split_rows).to_csv(out / "split_summary.csv", index=False)
    site_df = pd.DataFrame(site_rows)
    site_df.to_csv(out / "site_support.csv", index=False)

    # effect of dropping 488 all-background patches from train
    names_all = sorted(p.name for p in (root / "BCSS_512/train_mask_512").iterdir() if p.suffix == ".png")
    with ProcessPoolExecutor(max_workers=8) as ex:
        res_all = list(ex.map(scan_one, [str(root / "BCSS_512/train_mask_512" / n) for n in names_all], chunksize=32))
    counts_all = np.sum([r[0] for r in res_all], axis=0)
    kept = set(splits["train_final"]) | set(splits["internal_val"])
    idx_kept = [i for i, n in enumerate(names_all) if n in kept]
    counts_kept = np.sum([res_all[i][0] for i in idx_kept], axis=0)
    drop_rows = []
    for code in range(22):
        drop_rows.append({"code": code, "name": NAMES[code],
                          "pct_valid_all5087": round(100 * counts_all[code] / max(counts_all[1:].sum(), 1), 4),
                          "pct_valid_kept4599": round(100 * counts_kept[code] / max(counts_kept[1:].sum(), 1), 4)})
    pd.DataFrame(drop_rows).to_csv(out / "train_drop_effect.csv", index=False)

    print(pd.DataFrame(split_rows).to_string(index=False))
    print("\nper-class support (train_final) ----------------------------------------")
    print(df[df.split == "train_final"][["code", "name", "pixels", "pct_of_valid", "patches_present",
                                         "cases_present"]].to_string(index=False))
    print("\nflag: classes with <3 train cases or absent in train but present in test")
    tr = df[df.split == "train_final"].set_index("code")
    te = df[df.split == "test_final"].set_index("code")
    for code in range(1, 22):
        flags = []
        if tr.loc[code, "cases_present"] < 3:
            flags.append(f"train_cases={tr.loc[code,'cases_present']}")
        if tr.loc[code, "pixels"] == 0 and te.loc[code, "pixels"] > 0:
            flags.append(f"absent_in_train_but_{te.loc[code,'pixels']}_px_in_test")
        if flags:
            print(f"  code {code:>2} {NAMES[code]:<24} " + "; ".join(flags))


if __name__ == "__main__":
    main()
