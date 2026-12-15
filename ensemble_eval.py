"""Multi-architecture & Multi-scale (256 + 512) Ensemble Evaluator with optional D4 TTA.

Evaluates any combination of BCSS_256 and BCSS_512 checkpoints on the exact same pixel grid
of BCSS_256 (val or test) by grouping 256 patches under their parent_512 tile (zero RAM blowup!).
"""

import argparse
import csv
import json
import os
import time
from collections import defaultdict
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.constants import IGNORE_INDEX, IMAGENET_MEAN, IMAGENET_STD
from src.engine import forward_with_tta, save_confusion_matrix_plot, save_worst_predictions_plot
from src.metrics import GroupedMetricsTracker
from src.models import build_model


def norm_to_tensor(rgb_uint8: np.ndarray) -> torch.Tensor:
    arr = rgb_uint8.astype(np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    arr = (arr - mean) / std
    return torch.from_numpy(arr.transpose(2, 0, 1))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Multi-model & Multi-scale Ensemble Evaluator.")
    parser.add_argument("--exps", nargs="+", required=True, help="List of experiment dirs under runs/")
    parser.add_argument("--weights", nargs="+", type=float, default=None, help="Optional ensemble weights")
    parser.add_argument("--class-multipliers", nargs=5, type=float, default=None, help="Optional 5-class prob multipliers tuned on Val")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--tta", type=int, choices=[1, 4, 8], default=4)
    parser.add_argument("--out-dir", required=True, help="Directory to store ensemble results")
    parser.add_argument("--data-256", default="data/BCSS_256")
    parser.add_argument("--data-512", default="data/BCSS_512")
    parser.add_argument("--parent-batch", type=int, default=8, help="Number of parent 512 tiles per batch")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    weights = args.weights if args.weights is not None else [1.0] * len(args.exps)
    assert len(weights) == len(args.exps)
    w_sum = sum(weights)
    weights = [w / w_sum for w in weights]

    # Load all models
    models_256 = []
    models_512 = []
    for exp_dir, w in zip(args.exps, weights):
        ckpt = torch.load(os.path.join(exp_dir, "best.pt"), map_location=device, weights_only=False)
        cfg = ckpt["config"]
        m = build_model(cfg["arch"], cfg["encoder"], encoder_weights=None).to(device)
        m.load_state_dict(ckpt["model_state_dict"])
        m.eval()
        info = (os.path.basename(exp_dir), m, w, cfg["dataset"])
        if cfg["dataset"] == "256":
            models_256.append(info)
        else:
            models_512.append(info)
        print(f"Loaded {info[0]} ({cfg['arch']}/{cfg['encoder']}, ds={cfg['dataset']}, weight={w:.3f})")

    # Group target BCSS_256 patches by parent_512
    groups = defaultdict(list)
    with open(os.path.join(args.data_256, "metadata.csv"), "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] == args.split:
                groups[row["parent_512"]].append(row)

    parent_keys = sorted(groups.keys())
    src512_dir = os.path.join(args.data_512, "train_512" if args.split in ("train", "val") else "val_512")
    img256_dir = os.path.join(args.data_256, args.split, "images")
    msk256_dir = os.path.join(args.data_256, args.split, "masks")

    tracker = GroupedMetricsTracker()
    worst_heap = []
    import heapq
    tie = 0
    t0 = time.time()

    for b_idx in range(0, len(parent_keys), args.parent_batch):
        batch_parents = parent_keys[b_idx : b_idx + args.parent_batch]

        # 1. Run 512 models on this batch of parent tiles (if any 512 models in ensemble)
        probs512_map = {}
        if models_512:
            imgs512_t = []
            for p_fn in batch_parents:
                im = cv2.cvtColor(cv2.imread(os.path.join(src512_dir, p_fn), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                imgs512_t.append(norm_to_tensor(im))
            x512 = torch.stack(imgs512_t).to(device, non_blocking=True)

            p512_acc = None
            for _, m5, w5, _ in models_512:
                p = forward_with_tta(m5, x512, tta_views=args.tta, amp_dtype=amp_dtype).float() * w5
                p512_acc = p if p512_acc is None else p512_acc + p
            for idx_p, p_fn in enumerate(batch_parents):
                probs512_map[p_fn] = p512_acc[idx_p]  # (5, 512, 512) on GPU

        # 2. Collect all child 256 patches belonging to this batch of parents
        child_rows = []
        child_imgs_t = []
        child_masks = []
        child_offsets = []
        for p_fn in batch_parents:
            pts = p_fn.replace(".png", "").split("_")
            h5, w5 = int(pts[-3]), int(pts[-2])
            for row in groups[p_fn]:
                fn = row["filename"]
                im2 = cv2.cvtColor(cv2.imread(os.path.join(img256_dir, fn), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                mk2 = cv2.imread(os.path.join(msk256_dir, fn), cv2.IMREAD_GRAYSCALE)
                child_rows.append(row)
                child_imgs_t.append(norm_to_tensor(im2))
                child_masks.append(mk2)
                child_offsets.append((p_fn, int(row["h"]) - h5, int(row["w"]) - w5))

        x256 = torch.stack(child_imgs_t).to(device, non_blocking=True)
        probs_tot = None

        # 256 models contribution
        for _, m2, w2, _ in models_256:
            p = forward_with_tta(m2, x256, tta_views=args.tta, amp_dtype=amp_dtype).float() * w2
            probs_tot = p if probs_tot is None else probs_tot + p

        # 512 models sliced contribution
        if models_512:
            slices = []
            for p_fn, dy, dx in child_offsets:
                slices.append(probs512_map[p_fn][:, dy : dy + 256, dx : dx + 256])
            p5_sliced = torch.stack(slices, dim=0)
            probs_tot = p5_sliced if probs_tot is None else probs_tot + p5_sliced

        if args.class_multipliers is not None:
            cmult = torch.tensor(args.class_multipliers, dtype=torch.float32, device=device).view(1, 5, 1, 1)
            probs_tot = probs_tot * cmult

        preds_np = probs_tot.argmax(dim=1).cpu().numpy().astype(np.uint8)
        masks_np = np.stack(child_masks, axis=0)
        insts = [r["institute"] for r in child_rows]
        slides = [r["slide_id"] for r in child_rows]
        tracker.update_batch(preds_np, masks_np, insts, slides)

        # Track top-8 worst predictions
        imgs_np = torch.stack(child_imgs_t).numpy()
        for i in range(len(preds_np)):
            valid = masks_np[i] != IGNORE_INDEX
            if int(valid.sum()) < 0.25 * (256 * 256):
                continue
            err_rate = float((preds_np[i][valid] != masks_np[i][valid]).mean())
            item = (
                err_rate,
                tie,
                {
                    "image": imgs_np[i],
                    "mask": masks_np[i],
                    "pred": preds_np[i],
                    "filename": child_rows[i]["filename"],
                    "institute": child_rows[i]["institute"],
                    "err_rate": err_rate,
                },
            )
            tie += 1
            if len(worst_heap) < 8:
                heapq.heappush(worst_heap, item)
            elif err_rate > worst_heap[0][0]:
                heapq.heapreplace(worst_heap, item)

    elapsed = time.time() - t0
    metrics = tracker.summarize()
    metrics["exps"] = [os.path.basename(e) for e in args.exps]
    metrics["weights"] = [round(w, 4) for w in weights]
    metrics["class_multipliers"] = args.class_multipliers if args.class_multipliers is not None else [1.0] * 5
    metrics["tta_views"] = args.tta
    metrics["split"] = args.split
    metrics["eval_time_s"] = round(elapsed, 1)

    tag = f"{args.split}_tta{args.tta}"
    with open(os.path.join(args.out_dir, f"{tag}_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    save_confusion_matrix_plot(
        metrics["confusion_matrix"],
        os.path.join(args.out_dir, f"{tag}_confusion_matrix.png"),
        title=f"Ensemble ({args.split.upper()}, TTA={args.tta}) — mIoU={metrics['mIoU']:.4f}",
    )
    worst = [x[2] for x in sorted(worst_heap, key=lambda x: -x[0])]
    save_worst_predictions_plot(
        worst,
        os.path.join(args.out_dir, f"{tag}_worst_predictions.png"),
        title=f"Ensemble — Top-8 Worst {args.split.upper()} Predictions",
    )

    iou = metrics["per_class_iou"]
    print(
        f"\n[ENSEMBLE] {args.split.upper()} (TTA={args.tta}, {elapsed:.1f}s) | "
        f"mIoU={metrics['mIoU']:.4f} | mDice={metrics['mDice']:.4f} | fwIoU={metrics['fwIoU']:.4f} | "
        f"T={iou['tumor']:.4f} S={iou['stroma']:.4f} I={iou['inflammatory']:.4f} "
        f"N={iou['necrosis']:.4f} O={iou['other_tissue']:.4f}"
    )
    print("  Per-hospital mIoU:", {h: d["mIoU"] for h, d in metrics["per_hospital"].items()})


if __name__ == "__main__":
    main()
