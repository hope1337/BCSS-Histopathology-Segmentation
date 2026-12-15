"""Build leak-free splits and write outputs/splits.json.

Groups are TCGA cases parsed from the filename. internal_val is 15% of the train
groups (seed 42) and is used only for early stopping / checkpoint selection.
test_final is the provided BCSS_512 val split and is never used for tuning.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
from PIL import Image

CASE_RE = re.compile(r"(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("BCSS_ROOT", r"E:\Download Chrome\archive"))
    ap.add_argument("--out", default="outputs/splits.json")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep-empty", action="store_true",
                    help="keep train patches whose mask is 100%% outside_roi (they carry no supervision)")
    args = ap.parse_args()
    args.drop_empty = not args.keep_empty

    root = Path(args.root)
    train_dir, val_dir = root / "BCSS_512/train_512", root / "BCSS_512/val_512"

    def names(d: Path) -> list[str]:
        return sorted(p.name for p in d.iterdir() if p.suffix.lower() == ".png")

    def group(n: str) -> str:
        m = CASE_RE.match(n)
        if not m:
            raise SystemExit(f"No TCGA case id in {n!r}; refusing to split randomly.")
        return m.group(1)

    train_names, test_names = names(train_dir), names(val_dir)
    train_groups: dict[str, list[str]] = {}
    for n in train_names:
        train_groups.setdefault(group(n), []).append(n)
    test_groups = {group(n) for n in test_names}

    overlap = sorted(set(train_groups) & test_groups)
    assert not overlap, f"train/test case overlap: {overlap}"

    # patches whose mask is 100% outside_roi carry no supervision; drop them from train_final
    cache = Path("outputs/cache/train_valid_pixels_per_patch.npy")
    if args.drop_empty:
        if cache.exists():
            valid_pp = np.load(cache)
        else:
            from concurrent.futures import ProcessPoolExecutor

            def n_valid(p: Path) -> int:
                return int(np.count_nonzero(np.asarray(Image.open(p).convert("L"))))

            with ProcessPoolExecutor(max_workers=8) as ex:
                valid_pp = np.array(list(ex.map(n_valid, [train_dir / n for n in train_names], chunksize=64)))
        has_label = {n for n, v in zip(train_names, valid_pp) if v > 0}
    else:
        has_label = set(train_names)

    gnames = sorted(train_groups)
    rng = np.random.RandomState(args.seed)
    order = rng.permutation(len(gnames))
    n_val = max(1, int(round(args.val_frac * len(gnames))))
    val_groups = {gnames[i] for i in order[:n_val]}
    fit_groups = set(gnames) - val_groups

    train_final = sorted(n for g in fit_groups for n in train_groups[g] if n in has_label)
    n_dropped = sum(len(train_groups[g]) for g in fit_groups) - len(train_final)
    internal_val = sorted(n for g in val_groups for n in train_groups[g])

    assert not (set(map(group, train_final)) & set(map(group, internal_val)))
    assert not (set(map(group, train_final)) & test_groups)
    assert not (set(map(group, internal_val)) & test_groups)
    assert len(train_final) + len(internal_val) + n_dropped == len(train_names)

    splits = {
        "meta": {
            "root": str(root),
            "seed": args.seed,
            "val_frac": args.val_frac,
            "group_by": "TCGA case id parsed from filename",
            "n_train_final": len(train_final),
            "n_dropped_empty_train": n_dropped,
            "n_internal_val": len(internal_val),
            "n_test_final": len(test_names),
            "n_groups_fit": len(fit_groups),
            "n_groups_internal_val": len(val_groups),
            "n_groups_test": len(test_groups),
        },
        "train_final": train_final,
        "internal_val": internal_val,
        "test_final": test_names,
        "groups": {
            "fit": sorted(fit_groups),
            "internal_val": sorted(val_groups),
            "test": sorted(test_groups),
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(splits, indent=1), encoding="utf-8")
    print(json.dumps(splits["meta"], indent=1))
    print("\ntrain_final groups:", len(fit_groups), "| internal_val groups:", sorted(val_groups))


if __name__ == "__main__":
    main()
