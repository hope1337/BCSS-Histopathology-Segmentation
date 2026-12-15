"""Run all demo models over the official test split (val_512, valid patches only).

Saves per-image metrics (for demo sample ranking) and global confusion matrices
(to verify that demo inference reproduces the reported test metrics).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from inference import (
    CLASS_KEYS, DATA_DIR, MODEL_ORDER, VAL_IMG, VAL_MASK,
    ModelManager, compute_metrics, load_gt5, to_tensor, update_confusion, metrics_from_confusion,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--limit-batches", type=int, default=0)
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    mm = ModelManager()
    mm.load_all()

    files = sorted(p.name for p in VAL_IMG.glob("*.png"))
    records = []
    for fn in files:
        gt_path = VAL_MASK / fn
        if not gt_path.exists():
            continue
        gt = load_gt5(fn)
        n_valid = int((gt != 255).sum())
        if n_valid == 0:
            continue
        rec = {"filename": fn, "gt": gt, "n_valid": n_valid}
        records.append(rec)
    print(f"Valid test patches: {len(records)} / {len(files)}", flush=True)

    confs = {mid: np.zeros((5, 6), dtype=np.int64) for mid in MODEL_ORDER}
    per_image = []
    bs = args.batch_size
    n_batches = (len(records) + bs - 1) // bs
    if args.limit_batches:
        n_batches = min(n_batches, args.limit_batches)

    t_start = time.perf_counter()
    from PIL import Image

    for bi in range(n_batches):
        recs = records[bi * bs : (bi + 1) * bs]
        imgs = []
        gts = []
        for r in recs:
            img = np.asarray(Image.open(VAL_IMG / r["filename"]).convert("RGB"), dtype=np.uint8)
            imgs.append(to_tensor(img))
            gts.append(r["gt"])
        x = torch.stack(imgs).to(mm.device)
        gt_batch = np.stack(gts)
        tiles = mm.make_tiles(x)

        preds = {}
        # Workstream A (20-class -> harmonised 5-class with void=5)
        preds["unet_r34_a"] = mm.a_mask("a_unet", x)
        preds["segformer_b2"] = mm.a_mask("a_segformer", x)
        preds["pfm_adapter"] = mm.a_mask("a_pfm", x)

        # Workstream B 256-context models
        prob_unet = F.softmax(mm.fwd_b_logits("b_unet", tiles).float(), dim=1)
        preds["unet_r34_b"] = mm.fold_tiles(prob_unet).argmax(1).to(torch.uint8).cpu().numpy()
        prob_exp6 = F.softmax(mm.fwd_b_logits("b_exp6", tiles).float(), dim=1)
        prob_exp5 = F.softmax(mm.fwd_b_logits("b_exp5", tiles).float(), dim=1)

        # 512-context models
        prob_exp10 = F.softmax(mm.fwd_b_logits("b_exp10", x).float(), dim=1)
        prob_exp9 = F.softmax(mm.fwd_b_logits("b_exp9", x).float(), dim=1)
        prob_exp11 = F.softmax(mm.fwd_b_logits("b_exp11", x).float(), dim=1)

        preds["segformer_b3"] = prob_exp9.argmax(1).to(torch.uint8).cpu().numpy()
        ens_prob = (
            0.30 * prob_exp10
            + 0.25 * prob_exp9
            + 0.20 * prob_exp11
            + 0.125 * mm.fold_tiles(prob_exp6)
            + 0.125 * mm.fold_tiles(prob_exp5)
        )
        preds["ensemble_c"] = ens_prob.argmax(1).to(torch.uint8).cpu().numpy()

        del tiles, prob_unet, prob_exp6, prob_exp5, prob_exp10, prob_exp9, prob_exp11, ens_prob

        for i, r in enumerate(recs):
            gt = gt_batch[i]
            row = {
                "filename": r["filename"],
                "institute": r["filename"][5:7],
                "valid_px": r["n_valid"],
                "valid_ratio": float(r["n_valid"] / gt.size),
                "gt_pcts": {
                    CLASS_KEYS[c]: float(((gt == c).sum()) / max(r["n_valid"], 1)) for c in range(5)
                },
                "models": {},
            }
            for mid in MODEL_ORDER:
                p = preds[mid][i]
                confs[mid] = update_confusion(confs[mid], gt, p)
                m = compute_metrics(gt, p)
                row["models"][mid] = {"miou": m["miou"], "mdice": m["mdice"], "pixel_acc": m["pixel_acc"]}
            per_image.append(row)

        if (bi + 1) % 25 == 0 or bi + 1 == n_batches:
            el = time.perf_counter() - t_start
            print(f"  batch {bi+1}/{n_batches} | {el:.1f}s | {(bi+1)*bs/el:.1f} patches/s", flush=True)

    elapsed = time.perf_counter() - t_start
    print(f"\nDone {n_batches} batches ({len(per_image)} patches) in {elapsed:.1f}s\n")

    expected = {
        "unet_r34_a": 0.1296,
        "segformer_b2": 0.6393,
        "pfm_adapter": 0.3642,
        "unet_r34_b": 0.6553,
        "segformer_b3": 0.6909,
        "ensemble_c": 0.7004,
    }
    summary = {"n_patches": len(per_image), "elapsed_s": round(elapsed, 1), "models": {}}
    print(f"{'model':<16} {'mIoU':>8} {'expect':>8} {'d(mIoU)':>9} {'mDice':>8} {'pixAcc':>8}")
    for mid in MODEL_ORDER:
        s = metrics_from_confusion(confs[mid])
        exp = expected[mid]
        diff = (s["miou"] - exp) if s["miou"] is not None else None
        print(f"{mid:<16} {s['miou']*100:8.2f} {exp*100:8.2f} {diff*100:+9.2f} {s['mdice']*100:8.2f} {s['pixel_acc']*100:8.2f}")
        s["expected_miou"] = exp
        s["expected_mdice"] = None
        summary["models"][mid] = s
    print("\nPer-class IoU (%):")
    for mid in MODEL_ORDER:
        s = summary["models"][mid]["per_class"]
        print(mid, {k: round(v["iou"] * 100, 2) for k, v in s.items()})

    if not args.no_save and not args.limit_batches:
        out_per = DATA_DIR / "eval_per_image.json"
        out_sum = DATA_DIR / "eval_summary.json"
        out_per.write_text(json.dumps(per_image, indent=1), encoding="utf-8")
        out_sum.write_text(json.dumps(summary, indent=1), encoding="utf-8")
        print(f"\nSaved {out_per} and {out_sum}")


if __name__ == "__main__":
    main()
