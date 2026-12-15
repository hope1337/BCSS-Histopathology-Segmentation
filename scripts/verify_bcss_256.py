"""Automated integrity, leakage, label, and visual verification for data/BCSS_256."""

import argparse
import csv
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

VALID_VALUES = {0, 1, 2, 3, 4, 255}
CLASS_NAMES = ["tumor", "stroma", "inflammatory", "necrosis", "other_tissue"]
PALETTE = {
    0:   ((220, 38, 38),  "0: Tumor"),
    1:   ((16, 185, 129), "1: Stroma"),
    2:   ((37, 99, 235),  "2: Inflammatory"),
    3:   ((245, 158, 11), "3: Necrosis"),
    4:   ((236, 72, 153), "4: Other tissue"),
    255: ((35, 35, 35),   "255: Ignore"),
}


def colorize(mask):
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for k, (col, _) in PALETTE.items():
        rgb[mask == k] = col
    return rgb


def verify_batch(args):
    img_dir, msk_dir, raw_dir, files, min_valid_ratio = args
    errors = []
    px_counts = np.zeros(5, dtype=np.int64)
    ignore_px = 0
    for fn in files:
        try:
            im = np.array(Image.open(os.path.join(img_dir, fn)))
            mk = np.array(Image.open(os.path.join(msk_dir, fn)))
            if im.shape != (256, 256, 3) or im.dtype != np.uint8:
                errors.append(f"Bad image shape/dtype {fn}: {im.shape}, {im.dtype}")
                continue
            if mk.shape != (256, 256) or mk.dtype != np.uint8:
                errors.append(f"Bad mask shape/dtype {fn}: {mk.shape}, {mk.dtype}")
                continue
            u = set(np.unique(mk).tolist())
            if not u.issubset(VALID_VALUES):
                errors.append(f"Invalid mask values in {fn}: {u - VALID_VALUES}")
                continue
            valid = mk != 255
            v_cnt = int(valid.sum())
            if v_cnt == 0 or (v_cnt / (256 * 256)) < min_valid_ratio - 1e-9:
                errors.append(f"Below min valid ratio in {fn}: {v_cnt / (256 * 256):.4f}")
                continue
            px_counts += np.bincount(mk[valid], minlength=5)[:5]
            ignore_px += (256 * 256) - v_cnt

            if raw_dir is not None:
                rm = np.array(Image.open(os.path.join(raw_dir, fn)))
                if rm.shape != (256, 256) or rm.dtype != np.uint8 or rm.max() > 21:
                    errors.append(f"Bad raw mask {fn}: shape={rm.shape}, max={rm.max()}")
        except Exception as e:
            errors.append(f"Exception reading {fn}: {e}")
    return errors, px_counts, ignore_px


def make_sanity_grid(dst, out_png):
    rng = random.Random(42)
    fig, axes = plt.subplots(3, 8, figsize=(18, 7.8), dpi=150, facecolor="white")
    plt.subplots_adjust(wspace=0.06, hspace=0.22, top=0.88, bottom=0.10)

    for row_idx, split in enumerate(("train", "val", "test")):
        img_dir = os.path.join(dst, split, "images")
        msk_dir = os.path.join(dst, split, "masks")
        files = sorted(os.listdir(img_dir))
        # Pick 4 diverse patches (ideally containing multiple classes)
        picks = rng.sample(files, min(40, len(files)))
        scored = []
        for fn in picks:
            mk = np.array(Image.open(os.path.join(msk_dir, fn)))
            n_cls = len(set(np.unique(mk).tolist()) - {255})
            scored.append((n_cls, fn))
        scored.sort(key=lambda x: -x[0])
        chosen = [fn for _, fn in scored[:4]]

        for k, fn in enumerate(chosen):
            im = np.array(Image.open(os.path.join(img_dir, fn)))
            mk = np.array(Image.open(os.path.join(msk_dir, fn)))
            ax_i = axes[row_idx, k * 2]
            ax_m = axes[row_idx, k * 2 + 1]
            ax_i.imshow(im)
            ax_m.imshow(colorize(mk))
            ax_i.set_xticks([]); ax_i.set_yticks([])
            ax_m.set_xticks([]); ax_m.set_yticks([])
            inst = fn[5:7]
            ax_i.set_title(f"{split.upper()} | {inst}", fontsize=8.2, fontweight="bold")
            u, cnts = np.unique(mk, return_counts=True)
            top2 = sorted(zip(u, cnts), key=lambda x: -x[1])[:2]
            lbl = ", ".join(f"{v}:{c/(256*256)*100:.0f}%" for v, c in top2)
            ax_m.set_title(lbl, fontsize=7.6, color="#333333")

    handles = [mpatches.Patch(color=np.array(col) / 255.0, label=lbl) for _, (col, lbl) in PALETTE.items()]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=9, frameon=True, facecolor="#f8fafc", bbox_to_anchor=(0.5, 0.015))
    fig.suptitle("BCSS_256 Sanity Check: Ảnh RGB & Mask 5 lớp (+255 Ignore) từ Train / Val / Test", fontsize=13, fontweight="bold", y=0.95)
    plt.savefig(out_png, bbox_inches="tight", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dst", default="data/BCSS_256")
    parser.add_argument("--workers", type=int, default=min(16, (os.cpu_count() or 4) * 2))
    args = parser.parse_args()

    with open(os.path.join(args.dst, "dataset_summary.json"), "r", encoding="utf-8") as f:
        summary = json.load(f)

    # 1. Verify metadata & 0% leakage
    meta_rows = []
    with open(os.path.join(args.dst, "metadata.csv"), "r", encoding="utf-8") as f:
        meta_rows = list(csv.DictReader(f))

    by_split = {s: [r for r in meta_rows if r["split"] == s] for s in ("train", "val", "test")}
    print("=== 1. LEAKAGE CHECK (INSTITUTES / PATIENTS / SLIDES) ===")
    for field in ("institute", "patient_id", "slide_id"):
        sets = {s: {r[field] for r in by_split[s]} for s in ("train", "val", "test")}
        ov_tv = sets["train"] & sets["val"]
        ov_tt = sets["train"] & sets["test"]
        ov_vt = sets["val"] & sets["test"]
        assert not ov_tv and not ov_tt and not ov_vt, f"LEAKAGE DETECTED in {field}!"
        print(
            f"  [PASS] {field:<10}: train={len(sets['train']):>3}, val={len(sets['val']):>3}, test={len(sets['test']):>3} | overlaps=0"
        )

    # 2. Full file & pixel scan
    print("\n=== 2. FULL FILE, SHAPE, LABEL RANGE & SUMMARY CHECK ===")
    min_ratios = {
        "train": summary["filter_rules"]["train_val_min_valid_ratio"],
        "val": summary["filter_rules"]["train_val_min_valid_ratio"],
        "test": summary["filter_rules"]["test_min_valid_ratio"],
    }

    for split in ("train", "val", "test"):
        img_dir = os.path.join(args.dst, split, "images")
        msk_dir = os.path.join(args.dst, split, "masks")
        raw_dir = os.path.join(args.dst, split, "masks_raw")
        if not os.path.isdir(raw_dir):
            raw_dir = None

        imgs = sorted(os.listdir(img_dir))
        msks = sorted(os.listdir(msk_dir))
        meta_fns = sorted(r["filename"] for r in by_split[split])
        assert imgs == msks == meta_fns, f"Filename mismatch in {split}!"
        if raw_dir:
            raws = sorted(os.listdir(raw_dir))
            assert raws == imgs, f"Raw mask mismatch in {split}!"

        chunk = max(1, (len(imgs) + args.workers - 1) // args.workers)
        chunks = [(img_dir, msk_dir, raw_dir, imgs[i : i + chunk], min_ratios[split]) for i in range(0, len(imgs), chunk)]

        all_errs = []
        px_tot = np.zeros(5, dtype=np.int64)
        ign_tot = 0
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for errs, pc, ic in ex.map(verify_batch, chunks):
                all_errs.extend(errs)
                px_tot += pc
                ign_tot += ic

        assert not all_errs, f"Verification errors in {split}: {all_errs[:5]}"
        # Cross-check pixel counts against dataset_summary.json
        for idx, cname in enumerate(CLASS_NAMES):
            expected = summary["splits"][split]["class_pixels"][cname]
            assert int(px_tot[idx]) == expected, f"Pixel count mismatch {split}/{cname}: {px_tot[idx]} vs {expected}"
        assert ign_tot == summary["splits"][split]["ignore_pixels"], f"Ignore pixel mismatch in {split}"
        print(f"  [PASS] {split:<5}: {len(imgs):>6,} pairs verified (0 errors, exact pixel counts match summary)")

    # 3. Generate sanity check visual grid
    sanity_png = os.path.join(args.dst, "sanity_check.png")
    make_sanity_grid(args.dst, sanity_png)
    print(f"\n=== 3. VISUAL SANITY CHECK ===\n  Saved: {sanity_png}\nALL CHECKS PASSED!")


if __name__ == "__main__":
    main()
