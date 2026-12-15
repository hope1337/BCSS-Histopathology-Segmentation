"""Standalone evaluator for any saved checkpoint on val or test with optional D4 TTA."""

import argparse
import json
import os
import time
import torch
from torch.utils.data import DataLoader

from src.dataset import BCSS256Dataset, BCSS512Dataset
from src.engine import evaluate_model, save_confusion_matrix_plot, save_worst_predictions_plot
from src.models import build_model
from src.transforms import get_transforms


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained BCSS checkpoint.")
    parser.add_argument("--exp-dir", required=True, help="Path to runs/<exp_name>")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--tta", type=int, choices=[1, 4, 8], default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    ckpt = torch.load(os.path.join(args.exp_dir, "best.pt"), map_location=device, weights_only=False)
    cfg = ckpt["config"]
    ds_type = cfg["dataset"]
    data_root = cfg["data_root"]

    tf = get_transforms("none", split=args.split)
    if ds_type == "256":
        ds = BCSS256Dataset(data_root, args.split, transform=tf)
    else:
        ds = BCSS512Dataset(data_root, args.split, transform=tf)

    bs = args.batch_size if ds_type == "256" else min(args.batch_size, 16)
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=args.workers, pin_memory=True)

    model = build_model(cfg["arch"], cfg["encoder"], encoder_weights=None).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    t0 = time.time()
    metrics, worst = evaluate_model(
        model, loader, criterion=None, device=device, tta_views=args.tta, amp_dtype=amp_dtype, collect_worst_k=8
    )
    elapsed = time.time() - t0
    metrics["tta_views"] = args.tta
    metrics["eval_time_s"] = round(elapsed, 1)
    metrics["split"] = args.split

    tag = f"{args.split}_tta{args.tta}" if args.tta > 1 else args.split
    out_json = os.path.join(args.exp_dir, f"{tag}_metrics.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    save_confusion_matrix_plot(
        metrics["confusion_matrix"],
        os.path.join(args.exp_dir, f"{tag}_confusion_matrix.png"),
        title=f"{os.path.basename(args.exp_dir)} — {args.split.upper()} (TTA={args.tta}, mIoU={metrics['mIoU']:.4f})",
    )
    save_worst_predictions_plot(
        worst,
        os.path.join(args.exp_dir, f"{tag}_worst_predictions.png"),
        title=f"{os.path.basename(args.exp_dir)} — Worst {args.split.upper()} Predictions (TTA={args.tta})",
    )

    iou = metrics["per_class_iou"]
    print(
        f"[{os.path.basename(args.exp_dir)}] {args.split.upper()} (TTA={args.tta}, {elapsed:.1f}s) | "
        f"mIoU={metrics['mIoU']:.4f} | mDice={metrics['mDice']:.4f} | fwIoU={metrics['fwIoU']:.4f} | "
        f"T={iou['tumor']:.4f} S={iou['stroma']:.4f} I={iou['inflammatory']:.4f} "
        f"N={iou['necrosis']:.4f} O={iou['other_tissue']:.4f}"
    )
    print("  Per-hospital mIoU:", {h: d["mIoU"] for h, d in metrics["per_hospital"].items()})


if __name__ == "__main__":
    main()
