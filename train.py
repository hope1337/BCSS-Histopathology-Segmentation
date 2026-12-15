"""Unified training CLI for BCSS_256 and BCSS_512 semantic segmentation experiments."""

import argparse
import csv
import json
import os
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.constants import CLASS_NAMES, IGNORE_INDEX
from src.dataset import BCSS256Dataset, BCSS512Dataset
from src.engine import (
    ModelEMA,
    evaluate_model,
    save_confusion_matrix_plot,
    save_worst_predictions_plot,
    train_one_epoch,
)
from src.losses import HybridSegLoss
from src.models import build_model, count_parameters
from src.transforms import get_transforms


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description="Train BCSS segmentation model.")
    parser.add_argument("--exp-name", required=True, help="Experiment directory name under runs/")
    parser.add_argument("--dataset", choices=["256", "512"], default="256")
    parser.add_argument("--data-root", default=None, help="Override data root (defaults to data/BCSS_256 or data/BCSS_512)")
    parser.add_argument("--arch", default="unet", help="unet, unetplusplus, deeplabv3plus, fpn, upernet, segformer, manet")
    parser.add_argument("--encoder", default="resnet34", help="SMP / timm encoder name")
    parser.add_argument("--loss", choices=["ce", "wce_dice", "focal_dice", "wce_dice_lovasz"], default="wce_dice")
    parser.add_argument("--aug", choices=["none", "basic", "histopath"], default="histopath")
    parser.add_argument("--sampler", choices=["random", "class_aware"], default="random")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--encoder-lr-mult", type=float, default=0.3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--ema", action="store_true", help="Use Model EMA (decay=0.995)")
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience on val mIoU")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overfit-samples", type=int, default=None, help="Sanity check: overfit N train samples")
    parser.add_argument("--runs-dir", default="runs")
    args = parser.parse_args()

    set_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.data_root is None:
        args.data_root = "data/BCSS_256" if args.dataset == "256" else "data/BCSS_512"

    exp_dir = os.path.join(args.runs_dir, args.exp_name)
    os.makedirs(exp_dir, exist_ok=True)

    # Build datasets
    tr_tf = get_transforms(args.aug if args.overfit_samples is None else "none", split="train")
    va_tf = get_transforms("none", split="val")

    if args.dataset == "256":
        train_ds = BCSS256Dataset(args.data_root, "train", transform=tr_tf, max_samples=args.overfit_samples)
        val_ds = (
            train_ds
            if args.overfit_samples is not None
            else BCSS256Dataset(args.data_root, "val", transform=va_tf)
        )
    else:
        train_ds = BCSS512Dataset(args.data_root, "train", transform=tr_tf)
        val_ds = BCSS512Dataset(args.data_root, "val", transform=va_tf)

    if args.sampler == "class_aware" and args.overfit_samples is None:
        sampler = train_ds.build_class_aware_sampler()
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            sampler=sampler,
            num_workers=args.workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=args.workers > 0,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=min(args.batch_size, len(train_ds)),
            shuffle=True,
            num_workers=args.workers if args.overfit_samples is None else 0,
            pin_memory=True,
            drop_last=args.overfit_samples is None,
            persistent_workers=(args.workers > 0 and args.overfit_samples is None),
        )

    val_loader = DataLoader(
        val_ds,
        batch_size=min(args.batch_size, len(val_ds)),
        shuffle=False,
        num_workers=args.workers if args.overfit_samples is None else 0,
        pin_memory=True,
        persistent_workers=(args.workers > 0 and args.overfit_samples is None),
    )

    # Model, loss, optimizer, scheduler
    model = build_model(args.arch, args.encoder).to(device)
    total_params, trainable_params = count_parameters(model)
    criterion = HybridSegLoss(args.loss, ignore_index=IGNORE_INDEX).to(device)

    enc_params, dec_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("encoder."):
            enc_params.append(p)
        else:
            dec_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": args.lr * args.encoder_lr_mult},
            {"params": dec_params, "lr": args.lr},
        ],
        weight_decay=args.weight_decay,
    )

    total_steps = max(1, args.epochs * len(train_loader))
    warmup_steps = min(args.warmup_epochs * len(train_loader), total_steps // 3)

    def lr_lambda(step):
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.01 + 0.99 * 0.5 * (1.0 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ema = ModelEMA(model, decay=args.ema_decay) if args.ema else None
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda") if amp_dtype == torch.float16 else None

    config = vars(args).copy()
    config["total_params"] = total_params
    config["trainable_params"] = trainable_params
    config["train_samples"] = len(train_ds)
    config["val_samples"] = len(val_ds)
    config["amp_dtype"] = str(amp_dtype)
    with open(os.path.join(exp_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print(
        f"=== EXP: {args.exp_name} | {args.arch}({args.encoder}) | ds={args.dataset} | "
        f"params={total_params/1e6:.2f}M | loss={args.loss} | aug={args.aug} | sampler={args.sampler} | ema={args.ema} ==="
    )
    print(f"    Train={len(train_ds):,}, Val={len(val_ds):,}, Batch={args.batch_size}, Epochs={args.epochs}, AMP={amp_dtype}")

    history_path = os.path.join(exp_dir, "history.csv")
    hist_fields = [
        "epoch",
        "elapsed_s",
        "lr_dec",
        "train_loss",
        "train_mIoU",
        "val_loss",
        "val_mIoU",
        "val_mDice",
        "val_fwIoU",
        "val_iou_tumor",
        "val_iou_stroma",
        "val_iou_inflammatory",
        "val_iou_necrosis",
        "val_iou_other",
    ]

    best_miou = -1.0
    best_epoch = 0
    no_improve = 0
    t_start = time.time()

    with open(history_path, "w", newline="", encoding="utf-8") as hf:
        writer = csv.DictWriter(hf, fieldnames=hist_fields)
        writer.writeheader()

        for epoch in range(1, args.epochs + 1):
            t_ep = time.time()
            tr_m = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
                scaler=scaler,
                ema=ema,
                amp_dtype=amp_dtype,
                scheduler=scheduler,
            )
            eval_net = ema.ema if ema is not None else model
            va_m, _ = evaluate_model(eval_net, val_loader, criterion, device, tta_views=1, amp_dtype=amp_dtype)
            ep_s = time.time() - t_ep

            row = {
                "epoch": epoch,
                "elapsed_s": round(ep_s, 1),
                "lr_dec": round(optimizer.param_groups[1]["lr"], 7),
                "train_loss": tr_m["loss"],
                "train_mIoU": tr_m["mIoU"],
                "val_loss": va_m["loss"],
                "val_mIoU": va_m["mIoU"],
                "val_mDice": va_m["mDice"],
                "val_fwIoU": va_m["fwIoU"],
                "val_iou_tumor": va_m["per_class_iou"]["tumor"],
                "val_iou_stroma": va_m["per_class_iou"]["stroma"],
                "val_iou_inflammatory": va_m["per_class_iou"]["inflammatory"],
                "val_iou_necrosis": va_m["per_class_iou"]["necrosis"],
                "val_iou_other": va_m["per_class_iou"]["other_tissue"],
            }
            writer.writerow(row)
            hf.flush()

            marker = ""
            if va_m["mIoU"] > best_miou:
                best_miou = va_m["mIoU"]
                best_epoch = epoch
                no_improve = 0
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": eval_net.state_dict(),
                        "val_mIoU": best_miou,
                        "config": config,
                    },
                    os.path.join(exp_dir, "best.pt"),
                )
                marker = " *BEST*"
            else:
                no_improve += 1

            def _fmt(v):
                return f"{v:.3f}" if v is not None else " N/A "

            print(
                f"Ep {epoch:02d}/{args.epochs:02d} ({ep_s:4.1f}s) | "
                f"tr_loss={tr_m['loss']:.4f} tr_mIoU={tr_m['mIoU']:.4f} | "
                f"va_loss={va_m['loss']:.4f} va_mIoU={va_m['mIoU']:.4f} va_mDice={va_m['mDice']:.4f} | "
                f"T={_fmt(row['val_iou_tumor'])} S={_fmt(row['val_iou_stroma'])} "
                f"I={_fmt(row['val_iou_inflammatory'])} N={_fmt(row['val_iou_necrosis'])} O={_fmt(row['val_iou_other'])}{marker}",
                flush=True,
            )

            if args.overfit_samples is None and no_improve >= args.patience:
                print(f"Early stopping at epoch {epoch} (best epoch={best_epoch}, val_mIoU={best_miou:.4f})")
                break

    # Final full Val diagnostic pass using best checkpoint (skip plots on tiny overfit check)
    ckpt = torch.load(os.path.join(exp_dir, "best.pt"), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    va_full, worst_samples = evaluate_model(
        model,
        val_loader,
        criterion,
        device,
        tta_views=1,
        amp_dtype=amp_dtype,
        collect_worst_k=0 if args.overfit_samples else 8,
    )
    va_full["best_epoch"] = best_epoch
    va_full["total_train_time_s"] = round(time.time() - t_start, 1)
    with open(os.path.join(exp_dir, "val_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(va_full, f, indent=2)

    if args.overfit_samples is None:
        save_confusion_matrix_plot(
            va_full["confusion_matrix"],
            os.path.join(exp_dir, "val_confusion_matrix.png"),
            title=f"{args.exp_name} — Val Confusion Matrix (mIoU={va_full['mIoU']:.4f})",
        )
        save_worst_predictions_plot(
            worst_samples,
            os.path.join(exp_dir, "val_worst_predictions.png"),
            title=f"{args.exp_name} — Top-8 Worst Val Predictions",
        )

    print(
        f"DONE {args.exp_name} in {va_full['total_train_time_s']:.1f}s | "
        f"Best Ep={best_epoch} | Val mIoU={va_full['mIoU']:.4f} | mDice={va_full['mDice']:.4f} | "
        f"Per-hospital: " + ", ".join(f"{h}={d['mIoU']:.3f}" for h, d in va_full["per_hospital"].items())
    )


if __name__ == "__main__":
    main()
