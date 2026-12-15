"""Build a clean, leak-free 256x256 semantic segmentation dataset from data/BCSS_512.

Features:
- Non-overlapping 2x2 crops (256x256) preserving original 0.25 MPP resolution & stain normalization.
- Strict hospital-level (TSS) split with 0% institute/patient/slide overlap:
    * train : 11 institutes from train_512 (keeps large institutes A2, D8, BH)
    * val   : 4 balanced institutes from train_512 (C8, AN, A8, A1)
    * test  : 6 official BCSS hold-out institutes from val_512 (E2, EW, GM, LL, OL, S3)
- 5-class Amgad et al. (2019) label mapping with ignore_index=255:
    * 0   : Tumor        (1: tumor, 19: angioinvasion, 20: dcis)
    * 1   : Stroma       (2: stroma)
    * 2   : Inflammatory (3: lymphocytic_infiltrate, 10: plasma_cells, 11: other_immune_infiltrate)
    * 3   : Necrosis     (4: necrosis_or_debris)
    * 4   : Other tissue (5, 6, 8, 9, 12, 13, 14, 16, 17, 18, 21)
    * 255 : Ignore       (0: outside_roi, 7: exclude, 15: undetermined)
- Also saves raw 0..20 cropped masks in masks_raw/ for future relabeling flexibility.
- Exports metadata.csv and dataset_summary.json (with train-only RGB mean/std & class weights).
"""

import argparse
import csv
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image

FILENAME_RE = re.compile(
    r"^(TCGA-([A-Z0-9]{2})-([A-Z0-9]{4})-[^_]+_xmin\d+_ymin\d+_MPP-[^_]+)_(\d+)_(\d+)_size512\.png$"
)

VAL_INSTITUTES = {"C8", "AN", "A8", "A1"}
TEST_INSTITUTES = {"E2", "EW", "GM", "LL", "OL", "S3"}

CLASS_NAMES = ["tumor", "stroma", "inflammatory", "necrosis", "other_tissue"]
IGNORE_INDEX = 255

# Lookup table mapping raw BCSS codes (0..21) -> {0..4, 255}
LUT_5CLS = np.array(
    [
        255,  # 0: outside_roi             -> ignore
        0,    # 1: tumor                   -> Tumor
        1,    # 2: stroma                  -> Stroma
        2,    # 3: lymphocytic_infiltrate  -> Inflammatory
        3,    # 4: necrosis_or_debris      -> Necrosis
        4,    # 5: glandular_secretions    -> Other tissue
        4,    # 6: blood                   -> Other tissue
        255,  # 7: exclude                 -> ignore
        4,    # 8: metaplasia_NOS          -> Other tissue
        4,    # 9: fat                     -> Other tissue
        2,    # 10: plasma_cells           -> Inflammatory
        2,    # 11: other_immune_infiltrate-> Inflammatory
        4,    # 12: mucoid_material        -> Other tissue
        4,    # 13: normal_acinus_or_duct  -> Other tissue
        4,    # 14: lymphatics             -> Other tissue
        255,  # 15: undetermined           -> ignore
        4,    # 16: nerve                  -> Other tissue
        4,    # 17: skin_adnexa            -> Other tissue
        4,    # 18: blood_vessel           -> Other tissue
        0,    # 19: angioinvasion          -> Tumor
        0,    # 20: dcis                   -> Tumor
        4,    # 21: other                  -> Other tissue
    ],
    dtype=np.uint8,
)


def process_one_512(task):
    """Crop one 512x512 image/mask pair into up to 4 clean 256x256 patches."""
    img_path, mask_path, split, out_dir, min_valid_ratio, save_raw_masks = task
    fname = os.path.basename(img_path)
    m = FILENAME_RE.match(fname)
    if not m:
        raise ValueError(f"Unexpected filename format: {fname}")
    slide_roi, inst, pat_code, h_str, w_str = m.groups()
    h0, w0 = int(h_str), int(w_str)
    patient_id = f"TCGA-{inst}-{pat_code}"

    img_arr = np.array(Image.open(img_path).convert("RGB"), dtype=np.uint8)
    raw_mask = np.array(Image.open(mask_path), dtype=np.uint8)
    if img_arr.shape != (512, 512, 3) or raw_mask.shape != (512, 512):
        raise ValueError(f"Unexpected shape for {fname}: img={img_arr.shape}, mask={raw_mask.shape}")

    mapped_mask = LUT_5CLS[raw_mask]

    img_out_dir = os.path.join(out_dir, split, "images")
    msk_out_dir = os.path.join(out_dir, split, "masks")
    raw_out_dir = os.path.join(out_dir, split, "masks_raw")

    records = []
    px_counts = np.zeros(5, dtype=np.int64)
    ignore_px = 0
    rgb_sum = np.zeros(3, dtype=np.float64)
    rgb_sq_sum = np.zeros(3, dtype=np.float64)
    kept_crops = 0
    dropped_crops = 0

    total_tile_px = 256 * 256
    for dy in (0, 256):
        for dx in (0, 256):
            sub_map = mapped_mask[dy : dy + 256, dx : dx + 256]
            valid_mask = sub_map != IGNORE_INDEX
            valid_px = int(valid_mask.sum())
            valid_ratio = valid_px / total_tile_px

            # Filter rule: must have at least 1 valid pixel AND meet min_valid_ratio
            if valid_px == 0 or valid_ratio < min_valid_ratio:
                dropped_crops += 1
                continue

            sub_img = img_arr[dy : dy + 256, dx : dx + 256]
            out_name = f"{slide_roi}_{h0 + dy}_{w0 + dx}_size256.png"

            Image.fromarray(sub_img).save(os.path.join(img_out_dir, out_name), compress_level=3)
            Image.fromarray(sub_map).save(os.path.join(msk_out_dir, out_name), compress_level=6)
            if save_raw_masks:
                sub_raw = raw_mask[dy : dy + 256, dx : dx + 256]
                Image.fromarray(sub_raw).save(os.path.join(raw_out_dir, out_name), compress_level=6)

            # Accumulate class stats
            cls_cnts = np.bincount(sub_map[valid_mask], minlength=5)[:5]
            px_counts += cls_cnts
            ignore_px += total_tile_px - valid_px
            kept_crops += 1

            # Accumulate RGB stats (normalized to [0, 1]) for train split
            if split == "train":
                f_img = sub_img.astype(np.float64) / 255.0
                rgb_sum += f_img.sum(axis=(0, 1))
                rgb_sq_sum += (f_img * f_img).sum(axis=(0, 1))

            pcts = cls_cnts / valid_px
            records.append(
                {
                    "filename": out_name,
                    "split": split,
                    "institute": inst,
                    "patient_id": patient_id,
                    "slide_id": slide_roi,
                    "parent_512": fname,
                    "h": h0 + dy,
                    "w": w0 + dx,
                    "valid_ratio": round(valid_ratio, 6),
                    "pct_tumor": round(float(pcts[0]), 6),
                    "pct_stroma": round(float(pcts[1]), 6),
                    "pct_inflammatory": round(float(pcts[2]), 6),
                    "pct_necrosis": round(float(pcts[3]), 6),
                    "pct_other": round(float(pcts[4]), 6),
                }
            )

    return split, records, px_counts, ignore_px, rgb_sum, rgb_sq_sum, kept_crops, dropped_crops


def main():
    parser = argparse.ArgumentParser(description="Build clean BCSS_256 dataset from BCSS_512.")
    parser.add_argument("--src", default="data/BCSS_512", help="Source BCSS_512 directory")
    parser.add_argument("--dst", default="data/BCSS_256", help="Destination BCSS_256 directory")
    parser.add_argument("--min-valid-trainval", type=float, default=0.05, help="Min valid pixel ratio for train/val")
    parser.add_argument("--min-valid-test", type=float, default=0.0, help="Min valid pixel ratio for test (>0 px always enforced)")
    parser.add_argument("--no-raw-masks", action="store_true", help="Do not save masks_raw/")
    parser.add_argument("--workers", type=int, default=min(16, (os.cpu_count() or 4) * 2))
    args = parser.parse_args()

    save_raw_masks = not args.no_raw_masks
    t0 = time.time()

    # Create output directories
    for split in ("train", "val", "test"):
        os.makedirs(os.path.join(args.dst, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(args.dst, split, "masks"), exist_ok=True)
        if save_raw_masks:
            os.makedirs(os.path.join(args.dst, split, "masks_raw"), exist_ok=True)

    # Collect tasks from train_512 (split into train & val by institute) and val_512 (test)
    tasks = []
    for fn in sorted(os.listdir(os.path.join(args.src, "train_512"))):
        inst = fn[5:7]
        assert inst not in TEST_INSTITUTES, f"Test institute {inst} found in train_512!"
        split = "val" if inst in VAL_INSTITUTES else "train"
        tasks.append(
            (
                os.path.join(args.src, "train_512", fn),
                os.path.join(args.src, "train_mask_512", fn),
                split,
                args.dst,
                args.min_valid_trainval,
                save_raw_masks,
            )
        )

    for fn in sorted(os.listdir(os.path.join(args.src, "val_512"))):
        inst = fn[5:7]
        assert inst in TEST_INSTITUTES, f"Unexpected institute {inst} in val_512!"
        tasks.append(
            (
                os.path.join(args.src, "val_512", fn),
                os.path.join(args.src, "val_mask_512", fn),
                "test",
                args.dst,
                args.min_valid_test,
                save_raw_masks,
            )
        )

    print(f"Processing {len(tasks):,} source 512x512 pairs with {args.workers} workers...")

    all_records = []
    split_px = {s: np.zeros(5, dtype=np.int64) for s in ("train", "val", "test")}
    split_ign = {s: 0 for s in ("train", "val", "test")}
    split_kept = {s: 0 for s in ("train", "val", "test")}
    split_dropped = {s: 0 for s in ("train", "val", "test")}
    train_rgb_sum = np.zeros(3, dtype=np.float64)
    train_rgb_sq_sum = np.zeros(3, dtype=np.float64)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(process_one_512, tasks), 1):
            split, recs, px_c, ign_c, r_sum, r_sq, kept, dropped = res
            all_records.extend(recs)
            split_px[split] += px_c
            split_ign[split] += ign_c
            split_kept[split] += kept
            split_dropped[split] += dropped
            if split == "train":
                train_rgb_sum += r_sum
                train_rgb_sq_sum += r_sq
            if i % 2000 == 0 or i == len(tasks):
                print(f"  [{i:>4}/{len(tasks)}] elapsed={time.time()-t0:.1f}s")

    # Sort metadata deterministically
    split_order = {"train": 0, "val": 1, "test": 2}
    all_records.sort(key=lambda r: (split_order[r["split"]], r["filename"]))

    meta_path = os.path.join(args.dst, "metadata.csv")
    fieldnames = [
        "filename",
        "split",
        "institute",
        "patient_id",
        "slide_id",
        "parent_512",
        "h",
        "w",
        "valid_ratio",
        "pct_tumor",
        "pct_stroma",
        "pct_inflammatory",
        "pct_necrosis",
        "pct_other",
    ]
    with open(meta_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_records)

    # Compute train-only RGB mean/std and recommended class weights
    n_train_px_rgb = split_kept["train"] * 256 * 256
    rgb_mean = train_rgb_sum / n_train_px_rgb
    rgb_std = np.sqrt(np.maximum(train_rgb_sq_sum / n_train_px_rgb - rgb_mean * rgb_mean, 1e-12))

    tr_freq = split_px["train"] / split_px["train"].sum()
    # 1) Inverse frequency normalized to mean=1
    w_inv = (1.0 / tr_freq)
    w_inv = w_inv / w_inv.mean()
    # 2) Sqrt inverse frequency (smoother, great for CE + Dice)
    w_sqrt = np.sqrt(1.0 / tr_freq)
    w_sqrt = w_sqrt / w_sqrt.mean()
    # 3) Median frequency balancing (Eigen & Fergus)
    w_med = np.median(tr_freq) / tr_freq

    # Build per-split summary
    split_meta = {}
    for s in ("train", "val", "test"):
        s_recs = [r for r in all_records if r["split"] == s]
        tot_valid = int(split_px[s].sum())
        tot_all = tot_valid + int(split_ign[s])
        split_meta[s] = {
            "num_patches": split_kept[s],
            "dropped_patches": split_dropped[s],
            "num_institutes": len({r["institute"] for r in s_recs}),
            "institutes": sorted({r["institute"] for r in s_recs}),
            "num_patients": len({r["patient_id"] for r in s_recs}),
            "num_slides": len({r["slide_id"] for r in s_recs}),
            "valid_pixel_ratio": round(tot_valid / tot_all, 6) if tot_all else 0.0,
            "class_pixels": {CLASS_NAMES[i]: int(split_px[s][i]) for i in range(5)},
            "class_pct_valid": {CLASS_NAMES[i]: round(float(split_px[s][i] / tot_valid * 100), 3) for i in range(5)},
            "ignore_pixels": int(split_ign[s]),
        }

    summary = {
        "source": args.src,
        "patch_size": 256,
        "mpp": 0.25,
        "num_classes": 5,
        "ignore_index": IGNORE_INDEX,
        "class_mapping": {
            "0": {"name": "tumor", "raw_codes": [1, 19, 20]},
            "1": {"name": "stroma", "raw_codes": [2]},
            "2": {"name": "inflammatory", "raw_codes": [3, 10, 11]},
            "3": {"name": "necrosis", "raw_codes": [4]},
            "4": {"name": "other_tissue", "raw_codes": [5, 6, 8, 9, 12, 13, 14, 16, 17, 18, 21]},
            "255": {"name": "ignore", "raw_codes": [0, 7, 15]},
        },
        "filter_rules": {
            "train_val_min_valid_ratio": args.min_valid_trainval,
            "test_min_valid_ratio": args.min_valid_test,
            "always_drop_zero_valid": True,
        },
        "train_rgb_stats_0_1": {
            "mean": [round(float(x), 6) for x in rgb_mean],
            "std": [round(float(x), 6) for x in rgb_std],
        },
        "recommended_class_weights_train": {
            "class_order": CLASS_NAMES,
            "inverse_freq_norm": [round(float(x), 4) for x in w_inv],
            "sqrt_inverse_freq_norm": [round(float(x), 4) for x in w_sqrt],
            "median_freq_balancing": [round(float(x), 4) for x in w_med],
        },
        "splits": split_meta,
    }

    summary_path = os.path.join(args.dst, "dataset_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.1f}s! Saved to {args.dst}")
    for s in ("train", "val", "test"):
        sm = split_meta[s]
        pcts = sm["class_pct_valid"]
        print(
            f"  {s:<5}: {sm['num_patches']:>6,} patches (dropped {sm['dropped_patches']:>4,}) | "
            f"{sm['num_institutes']:>2} insts, {sm['num_slides']:>2} slides | "
            f"T={pcts['tumor']:.1f}% S={pcts['stroma']:.1f}% I={pcts['inflammatory']:.1f}% "
            f"N={pcts['necrosis']:.1f}% O={pcts['other_tissue']:.1f}%"
        )
    print(f"  Train RGB mean={summary['train_rgb_stats_0_1']['mean']}, std={summary['train_rgb_stats_0_1']['std']}")
    print(f"  Sqrt-inv class weights (recommended for CE+Dice): {summary['recommended_class_weights_train']['sqrt_inverse_freq_norm']}")


if __name__ == "__main__":
    main()
