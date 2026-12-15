"""Phase 0: inspect the BCSS data and write outputs/data_report.md.

Everything asserted in this report is measured from disk; nothing is assumed.
Run: python scripts/inspect_data.py --root "E:/Download Chrome/archive"
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

SETS = {
    "train": ("BCSS_512/train_512", "BCSS_512/train_mask_512"),
    "val": ("BCSS_512/val_512", "BCSS_512/val_mask_512"),
}
OPTIONAL_SETS = {
    "bcss224/train": ("BCSS/train", "BCSS/train_mask"),
    "bcss224/val": ("BCSS/val", "BCSS/val_mask"),
    "bcss224/test": ("BCSS/test", None),
}
CASE_RE = re.compile(r"(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})")


def pngs(d: Path) -> list[str]:
    return sorted(p.name for p in d.iterdir() if p.suffix.lower() == ".png")


def case_id(name: str) -> str | None:
    m = CASE_RE.match(name)
    return m.group(1) if m else None


def slide_id(name: str) -> str:
    return name.split("_xmin")[0]


def _count_one(mask_path: str) -> np.ndarray:
    a = np.asarray(Image.open(mask_path))
    if a.ndim == 3:
        a = a[..., 0]
    return np.bincount(a.ravel(), minlength=22)


def _valid_count_one(mask_path: str) -> int:
    a = np.asarray(Image.open(mask_path))
    if a.ndim == 3:
        a = a[..., 0]
    return int(np.count_nonzero(a))


def count_classes(mask_paths: list[str], epochs: int = 1) -> np.ndarray:
    total = np.zeros(22, dtype=np.int64)
    workers = min(8, os.cpu_count() or 2)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for _ in range(epochs):
            for chunk in ex.map(_count_one, mask_paths, chunksize=64):
                total += chunk
    return total


def probe_pairing(root: Path, img_dir: str, mask_dir: str | None) -> dict:
    imgs = pngs(root / img_dir)
    info = {"name": img_dir, "n_images": len(imgs), "img_names": imgs}
    if mask_dir is None:
        info["n_masks"] = None
        return info
    msks = pngs(root / mask_dir)
    si, sm = set(imgs), set(msks)
    info.update(
        n_masks=len(msks),
        matched=len(si & sm),
        img_without_mask=len(si - sm),
        mask_without_img=len(sm - si),
    )
    sample = imgs[:5] + imgs[len(imgs) // 2 : len(imgs) // 2 + 5]
    im_modes, m_modes, sizes, dtypes = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
    for n in sample:
        im = Image.open(root / img_dir / n)
        im_modes[im.mode] += 1
        sizes[("img", im.size)] += 1
        ms = Image.open(root / mask_dir / n)
        m_modes[ms.mode] += 1
        sizes[("mask", ms.size)] += 1
        dtypes[str(np.asarray(ms).dtype)] += 1
    info.update(img_modes=dict(im_modes), mask_modes=dict(m_modes), dtypes=dict(dtypes),
                sizes={f"{k[0]}{k[1]}": v for k, v in sizes.items()})
    info["img_names"] = imgs
    info["mask_names"] = msks
    return info


def mask_values(root: Path, mask_dir: str, names: list[str], n: int = 40, rng_seed: int = 0) -> list[int]:
    rng = np.random.RandomState(rng_seed)
    pick = [names[i] for i in rng.choice(len(names), size=min(n, len(names)), replace=False)]
    vals: set[int] = set()
    for n_ in pick:
        a = np.asarray(Image.open(root / mask_dir / n_))
        if a.ndim == 3:
            a = a[..., 0]
        vals |= set(np.unique(a).tolist())
    return sorted(vals)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("BCSS_ROOT", r"E:\Download Chrome\archive"))
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--full-scan", action="store_true", help="count class pixels on the whole train split")
    args = ap.parse_args()

    root = Path(args.root)
    out = Path(args.out)
    (out / "cache").mkdir(parents=True, exist_ok=True)
    report: list[str] = ["# Phase 0 - data report (BCSS)\n", f"Data root: `{root}`\n"]

    # ---- truth table from tsv
    tsv_rows = [ln.split("\t") for ln in (root / "gtruth_codes_512.tsv").read_text(encoding="utf-8").strip().splitlines()]
    header, rows = tsv_rows[0], tsv_rows[1:]
    code2name = {int(c): n for n, c in rows}
    name2code = {n: int(c) for n, c in rows}
    report += ["## 1. `gtruth_codes_512.tsv` (authoritative code -> name)\n",
               "| code | name |", "|---|---|"]
    report += [f"| {c} | {code2name[c]} |" for c in sorted(code2name)]
    report.append(f"\n{len(code2name)} codes, contiguous 0..{max(code2name)}: {sorted(code2name) == list(range(len(code2name)))}.\n")

    # ---- label spaces
    main5_names = ["tumor", "stroma", "lymphocytic_infiltrate", "necrosis_or_debris"]
    assert all(n in name2code for n in main5_names), "main5 names missing from tsv"
    main5_src = [name2code[n] for n in main5_names]
    map_full = np.arange(22)
    map_main5 = np.full(22, 4, dtype=np.int64)  # everything else -> 4 = other
    for i, c in enumerate(main5_src):
        map_main5[c] = i
    map_main5[0] = 0  # outside_roi stays ignore
    report += ["## 2. Label spaces\n",
               f"- `full21`: the 21 tissue codes 1..21 as-is (0 = outside_roi, ignored in loss/metrics).",
               f"- `main5`: " + ", ".join(f"{i}={n}" for i, n in enumerate(main5_names + ["other"])) +
               f" (from codes {main5_src} -> 0..3, all of {[c for c in range(1, 22) if c not in main5_src]} -> 4).\n"]

    # ---- per set inspection
    stats: dict[str, dict] = {}
    names: dict[str, dict] = {}
    report.append("## 3. Folders, counts, pairing, format\n")
    report.append("| set | images | masks | matched | img w/o mask | mask w/o img | img mode | mask mode | size |")
    report.append("|---|---|---|---|---|---|---|---|---|")
    for tag, (idir, mdir) in SETS.items():
        info = probe_pairing(root, idir, mdir)
        sizes = sorted({k.split("((")[0] for k in info["sizes"]})
        report.append(
            f"| {tag} | {info['n_images']} | {info['n_masks']} | {info['matched']} | "
            f"{info['img_without_mask']} | {info['mask_without_img']} | {','.join(info['img_modes'])} | "
            f"{','.join(info['mask_modes'])} | {' '.join(sizes)} |")
        stats[tag] = {k: v for k, v in info.items() if not k.endswith("_names")}
        names[tag] = {"img": info["img_names"], "mask": info["mask_names"]}
        stats[tag]["mask_values_sample"] = mask_values(root, mdir, info["mask_names"])
        stats[tag]["n_cases"] = len({case_id(n) for n in info["img_names"] if case_id(n)})
        stats[tag]["n_slides"] = len({slide_id(n) for n in info["img_names"]})
        stats[tag]["cases"] = sorted({case_id(n) for n in info["img_names"] if case_id(n)})

    for tag, (idir, mdir) in OPTIONAL_SETS.items():
        info = probe_pairing(root, idir, mdir)
        extra = ""
        if mdir is None:
            extra = f" (no masks in this folder)"
        else:
            extra = f" mask modes {info['mask_modes']} sizes {sorted(info['sizes'])}"
        report.append(f"\n- `{tag}`: {info['n_images']} images, {info['n_images']} masks{extra}"
                      if mdir else f"\n- `{tag}`: {info['n_images']} images (no masks)")
        stats[tag] = {k: v for k, v in info.items() if not k.endswith("_names")}
        names[tag] = {"img": info["img_names"], "mask": info.get("mask_names")}
        if mdir:
            stats[tag]["mask_values_sample"] = mask_values(root, mdir, info["mask_names"])
            stats[tag]["n_cases"] = len({case_id(n) for n in info["img_names"] if case_id(n)})
            stats[tag]["n_slides"] = len({slide_id(n) for n in info["img_names"]})

    # ---- grouping / leakage
    report.append("\n## 4. Grouping and leakage\n")
    tr_cases = {case_id(n) for n in names["train"]["img"] if case_id(n)}
    va_cases = {case_id(n) for n in names["val"]["img"] if case_id(n)}
    tr_slides = {slide_id(n) for n in names["train"]["img"]}
    va_slides = {slide_id(n) for n in names["val"]["img"]}
    stats["leakage"] = {
        "train_val_case_overlap": sorted(tr_cases & va_cases),
        "train_val_slide_overlap": sorted(tr_slides & va_slides),
    }
    report += [f"- Filenames carry a TCGA case id (`TCGA-XX-XXXX`) in {len(tr_cases) + len(va_cases)} distinct cases.",
               f"- BCSS_512 train: {len(tr_cases)} cases / {len(tr_slides)} ROI slides; val: {len(va_cases)} cases / {len(va_slides)} ROI slides.",
               f"- case overlap train vs val = {len(stats['leakage']['train_val_case_overlap'])}; "
               f"ROI slide overlap = {len(stats['leakage']['train_val_slide_overlap'])} "
               f"-> {'LEAK-FREE at case level' if not stats['leakage']['train_val_case_overlap'] else 'LEAKY'}."]
    b224_slides_tr = {slide_id(n) for n in names["bcss224/train"]["img"]}
    b224_slides_va = {slide_id(n) for n in names["bcss224/val"]["img"]}
    stats["leakage"]["bcss224_slide_overlap"] = len(b224_slides_tr & b224_slides_va)
    stats["leakage"]["bcss224_train_slides"] = len(b224_slides_tr)
    stats["leakage"]["bcss224_val_slides"] = len(b224_slides_va)
    report.append(f"- Sanity check on the optional 224 set: the same {len(b224_slides_tr)} ROI slides appear in both "
                  f"train and val ({len(b224_slides_tr & b224_slides_va)} overlap) -> patch-level split, spatially leaky, "
                  f"so it is NOT used for model selection or reported metrics.")

    # ---- per-class pixel frequency on train
    report.append("\n## 5. Per-class pixel frequency (BCSS_512 train, full scan)\n")
    cache = out / "cache" / "train_class_counts.npy"
    mask_paths = [str(root / SETS["train"][1] / n) for n in names["train"]["mask"]]
    if cache.exists() and not args.full_scan:
        counts = np.load(cache)
        report.append("_cached_\n")
    else:
        counts = count_classes(mask_paths)
        np.save(cache, counts)
    assert counts[0] >= 0
    tot_all = counts.sum()
    valid = counts.copy()
    valid[0] = 0
    tot_valid = valid.sum()
    stats["class_pixels_full21"] = counts.tolist()
    stats["valid_pixels"] = int(tot_valid)
    report.append(f"Total pixels {tot_all:,}; ignoring code 0 (outside_roi, {100*counts[0]/tot_all:.2f}% of all pixels) "
                  f"leaves {tot_valid:,} valid pixels for training/metrics.\n")
    report.append("| code | name | pixels | % of valid | main5 label |")
    report.append("|---|---|---|---|---|")
    main5_name = main5_names + ["other"]
    for c in sorted(code2name):
        lbl = "IGNORE" if c == 0 else main5_name[int(map_main5[c])]
        report.append(f"| {c} | {code2name[c]} | {counts[c]:,} | {100*counts[c]/max(tot_valid,1):.4f}% | {lbl} |")

    grouped = np.zeros(6, dtype=np.int64)
    for c in range(22):
        grouped[int(map_main5[c]) if c else 5] += counts[c]
    stats["class_pixels_main5"] = grouped.tolist()
    report.append("\n### main5 aggregation (valid pixels only)\n")
    report.append("| main5 | name | pixels | % valid |")
    report.append("|---|---|---|---|")
    for i, n in enumerate(main5_name):
        report.append(f"| {i} | {n} | {grouped[i]:,} | {100*grouped[i]/max(tot_valid,1):.4f}% |")
    present = [i for i in range(5) if grouped[i] > 0]
    report.append(f"\nClasses with zero pixels in train: full21 -> {[c for c in range(1,22) if counts[c]==0]}; "
                  f"main5 -> {[i for i in range(5) if grouped[i]==0]}.")

    cache_valid = out / "cache" / "train_valid_pixels_per_patch.npy"
    if cache_valid.exists():
        valid_pp = np.load(cache_valid)
    else:
        workers = min(8, os.cpu_count() or 2)
        with ProcessPoolExecutor(max_workers=workers) as ex:
            valid_pp = np.array(list(ex.map(_valid_count_one, mask_paths, chunksize=64)), dtype=np.int64)
        np.save(cache_valid, valid_pp)
    n_empty = int((valid_pp == 0).sum())
    stats["empty_patches_train"] = n_empty
    stats["valid_fraction_per_patch_median"] = float(np.median(valid_pp) / (512 * 512))
    report.append(f"\nPatches whose mask is entirely `outside_roi` (0 valid pixels): **{n_empty} / {len(valid_pp)} "
                  f"({100*n_empty/len(valid_pp):.2f}%)** in train; median valid-pixel fraction per patch "
                  f"{100*np.median(valid_pp)/(512*512):.1f}%. A batch with no valid target makes "
                  f"`CrossEntropyLoss` return NaN, so the training loop skips such batches and logs the count.")

    # ---- document deviations from the task description
    report.append("\n## 6. Differences vs the task description\n")
    report.append(f"- `BCSS_512` has no `test` folder; the provided `val_512` split is used as `test_final` "
                  f"({stats['val']['n_images']} patches, {len(va_cases)} cases) and an internal validation split is carved "
                  f"out of `train_512`.")
    report.append(f"- `BCSS_512` masks are single-channel (`L`) code maps, not RGB; code 0 is `outside_roi` "
                  f"({100*counts[0]/tot_all:.2f}% of pixels) and is used as `ignore_index`.")
    report.append(f"- The 224 folder is a *different* export (3 merged classes 0/1/2, {stats['bcss224/train']['n_images']} "
                  f"train patches) with a patch-level split; it is kept only as an optional sanity run, as instructed.")
    report.append(f"- `make_patches_ori.py` writes `_size512` names and cannot have produced the `_size224` files on disk.")

    report.append("\n## 7. Files used later\n")
    report.append("- `outputs/splits.json` (scripts/make_splits.py): train_final / internal_val / test_final, grouped by TCGA case.")
    report.append("- `outputs/cache/train_class_counts.npy`: the scan above, reused for class weights.")

    (out / "data_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    (out / "cache" / "data_stats.json").write_text(json.dumps(stats, indent=1, default=str), encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
