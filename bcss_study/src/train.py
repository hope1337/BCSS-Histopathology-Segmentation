"""Training loop, evaluation helpers and run orchestration."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from pathlib import Path

import yaml

import numpy as np
import torch

from . import data as D
from .losses import CombinedLoss, inverse_sqrt_weights
from .metrics import ConfusionMatrix
from .models import build_model, param_groups
from .utils import (RunLogger, autocast_dtype, count_params, git_hash, load_config,
                    peak_gpu_gb, save_json, set_determinism)


def build_loaders(cfg: dict, splits: dict, seed: int):
    root = Path(cfg["_root"])
    ds_kw = dict(root=root, label_space=cfg["data"]["label_space"], img_size=cfg["data"]["img_size"],
                 norm=cfg["data"].get("norm", "imagenet"), seed=seed)
    train_ds = D.PatchDataset(names=splits["train_final"], split="train", train=True,
                              aug=cfg["data"]["aug"], **ds_kw)
    val_ds = D.PatchDataset(names=splits["internal_val"], split="internal_val", train=False, **ds_kw)
    test_ds = D.PatchDataset(names=splits["test_final"], split="test_final", train=False, **ds_kw)
    nw = cfg["data"]["num_workers"]
    bs = cfg["train"]["batch_size"]
    return (
        D.make_loader(train_ds, bs, nw, shuffle=True, drop_last=True),
        D.make_loader(val_ds, cfg["train"].get("eval_batch_size", bs * 2), nw, shuffle=False),
        D.make_loader(test_ds, cfg["train"].get("eval_batch_size", bs * 2), nw, shuffle=False),
    )


def class_weights_for(cfg: dict, n_classes: int, ignore: int) -> np.ndarray | None:
    kind = cfg["train"].get("class_weights", "none")
    if kind in (None, "none", False):
        return None
    counts = np.load(cfg["_class_counts"])
    if cfg["data"]["label_space"] == "main5":
        m = D.label_map("main5")
        g = np.zeros(6, dtype=np.int64)
        for c in range(22):
            g[m[c] if c else 5] += counts[c]
        counts = g
    return inverse_sqrt_weights(counts, n_classes, ignore)


@torch.inference_mode()
def evaluate(model, loader, n_classes: int, ignore_index: int, amp_dtype, device,
             collect_per_image: bool = False):
    model.eval()
    cm = ConfusionMatrix(n_classes, ignore_index)
    per_image = []
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["mask"].numpy()
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(x)
        pred = logits.float().argmax(1).cpu().numpy()
        if collect_per_image:
            for i in range(pred.shape[0]):
                m = ConfusionMatrix(n_classes, ignore_index)
                m.add(pred[i], y[i])
                per_image.append(m.mat)
        for i in range(pred.shape[0]):
            cm.add(pred[i], y[i])
    out = cm.summary()
    if collect_per_image:
        out["_per_image"] = np.stack(per_image).astype(np.int32)
    return out


def lr_lambda_factory(total_steps: int, warmup_steps: int):
    def fn(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        p = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(p, 1.0)))
    return fn


def train_run(cfg: dict, seed: int, splits: dict, run_dir: Path, device: str = "cuda",
              max_minutes: float | None = None) -> dict:
    run_dir = Path(run_dir)
    log = RunLogger(run_dir)
    log_path = run_dir / "train.log"
    if log_path.exists():
        log_path.unlink()
    set_determinism(seed)
    cfg = copy.deepcopy(cfg)
    cfg["_root"] = cfg["_root"] or str(cfg["data"]["root"])

    n_classes = D.SPACES[cfg["data"]["label_space"]]["n_classes"]
    ignore = D.SPACES[cfg["data"]["label_space"]]["ignore_index"]
    train_loader, val_loader, _ = build_loaders(cfg, splits, seed)
    model = build_model(cfg, n_classes, hf_token=cfg["train"].get("hf_token")).to(device)
    total_p, trainable_p = count_params(model)

    wd = cfg["train"]["weight_decay"]
    groups = param_groups(model, cfg["train"]["lr_backbone"], cfg["train"]["lr_head"],
                          head_prefixes=tuple(cfg["train"].get(
                              "head_prefixes",
                              ("decoder", "cnn", "model.decode_head", "decode_head", "segmentation_head"))))
    opt = torch.optim.AdamW(groups, weight_decay=wd)
    accum = max(1, cfg["train"]["grad_accum"])
    steps_per_epoch = max(1, len(train_loader) // accum)
    total_steps = steps_per_epoch * cfg["train"]["epochs"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda_factory(total_steps, steps_per_epoch * cfg["train"]["warmup_epochs"]))
    amp_dtype = autocast_dtype(cfg["train"].get("amp", "bf16"))
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    weights = class_weights_for(cfg, n_classes, ignore) if cfg["train"].get("class_weights", "none") != "none" else None
    loss_fn = CombinedLoss(n_classes, ignore, cfg["train"].get("loss", "ce_dice"), class_weights=weights).to(device)

    log(f"[{cfg['name']} seed={seed}] params total={total_p/1e6:.2f}M trainable={trainable_p/1e6:.2f}M "
        f"| n_classes={n_classes} ignore={ignore} | steps/epoch={steps_per_epoch} accum={accum} "
        f"| amp={amp_dtype} | git={git_hash()}")

    (run_dir / "config.yaml").write_text(yaml.safe_dump({k: v for k, v in cfg.items() if not k.startswith("_")}, sort_keys=False), encoding="utf-8")
    start_epoch, best_miou, best_epoch, history, bad = 0, -1.0, -1, [], 0
    total_skipped = 0
    last_ckpt = run_dir / "last.pt"
    if last_ckpt.exists() and cfg["train"].get("resume", True):
        ck = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        if ck.get("config_salt") == config_salt(cfg) and ck.get("seed") == seed:
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
            start_epoch = ck["epoch"] + 1
            best_miou, best_epoch, history, bad = ck["best_miou"], ck["best_epoch"], ck["history"], ck["bad"]
            log(f"resumed from epoch {start_epoch} (best {best_miou:.4f} @ {best_epoch})")

    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(start_epoch, cfg["train"]["epochs"]):
        if max_minutes and (time.time() - t0) / 60 > max_minutes:
            log(f"wall-clock cap {max_minutes} min reached at epoch {epoch}; stopping")
            break
        model.train()
        train_loader.dataset.set_epoch(epoch)
        sum_loss, n_batches, skipped, micro = 0.0, 0, 0, 0
        opt.zero_grad(set_to_none=True)
        params = [p for g in opt.param_groups for p in g["params"]]
        max_batches = steps_per_epoch * accum
        for it, batch in enumerate(train_loader):
            if it >= max_batches:
                break
            x = batch["image"].to(device, non_blocking=True)
            y = batch["mask"].to(device, non_blocking=True)
            # a patch can be entirely outside the ROI -> CE has no valid pixel and returns nan
            if not bool((y != ignore).any()):
                skipped += 1
                continue
            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(x)
                loss = loss_fn(logits, y) / accum
            if not torch.isfinite(loss):
                skipped += 1
                opt.zero_grad(set_to_none=True)
                micro = 0
                continue
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            micro += 1
            if micro == accum:
                finite = True
                if cfg["train"].get("clip_grad"):
                    norm = torch.nn.utils.clip_grad_norm_(params, cfg["train"]["clip_grad"])
                    finite = bool(torch.isfinite(norm))
                if finite:
                    if scaler.is_enabled():
                        scaler.step(opt); scaler.update()
                    else:
                        opt.step()
                else:
                    skipped += 1
                sched.step()
                opt.zero_grad(set_to_none=True)
                micro = 0
            sum_loss += float(loss.item()) * accum
            n_batches += 1
        if skipped:
            log(f"epoch {epoch:3d}: skipped {skipped} batch(es) with no valid pixel / non-finite loss")
            total_skipped += skipped
        train_loss = sum_loss / max(1, n_batches)
        val = evaluate(model, val_loader, n_classes, ignore, amp_dtype, device)
        log(f"epoch {epoch:3d} | loss {train_loss:.4f} | val mIoU {val['miou']:.4f} mDice {val['mdice']:.4f} "
            f"pixacc {val['pixel_acc']:.4f} | lr {opt.param_groups[0]['lr']:.2e} | {(time.time()-t0)/60:.1f} min")
        history.append({"epoch": epoch, "train_loss": train_loss, "val_miou": val["miou"],
                        "val_mdice": val["mdice"], "val_pixel_acc": val["pixel_acc"]})
        if val["miou"] > best_miou:
            best_miou, best_epoch, bad = val["miou"], epoch, 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "seed": seed,
                        "config_salt": config_salt(cfg), "val": val}, run_dir / "best.pt")
        else:
            bad += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch, "seed": seed, "config_salt": config_salt(cfg),
                    "best_miou": best_miou, "best_epoch": best_epoch, "history": history, "bad": bad},
                   last_ckpt)
        if bad >= cfg["train"]["patience"]:
            log(f"early stop at epoch {epoch} (patience {cfg['train']['patience']})")
            break

    train_time = time.time() - t0
    ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    val_best = evaluate(model, val_loader, n_classes, ignore, amp_dtype, device)
    _, _, test_loader = build_loaders(cfg, splits, seed)
    test = evaluate(model, test_loader, n_classes, ignore, amp_dtype, device, collect_per_image=True)
    per_image = test.pop("_per_image")
    np.savez_compressed(run_dir / "test_confusions.npz", mats=per_image, classes=np.arange(n_classes))

    result = {
        "name": cfg["name"], "seed": seed, "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
        "git": git_hash(), "label_space": cfg["data"]["label_space"], "img_size": cfg["data"]["img_size"],
        "params_total": total_p, "params_trainable": trainable_p,
        "epochs_run": len(history), "best_epoch": best_epoch, "best_val_miou": best_miou,
        "val_best": {k: v for k, v in val_best.items()}, "test": test,
        "train_time_min": train_time / 60, "peak_gpu_gb": peak_gpu_gb(), "history": history,
        "skipped_batches": total_skipped,
    }
    save_json(result, run_dir / "metrics.json")
    save_json(test, run_dir / "metrics_test.json")
    log(f"done: best val mIoU {best_miou:.4f} @ epoch {best_epoch} | test mIoU {test['miou']:.4f} "
        f"mDice {test['mdice']:.4f} | {train_time/60:.1f} min | peak {peak_gpu_gb():.2f} GB")
    return result


def config_salt(cfg: dict) -> str:
    keys = ["name", "data", "model", "train"]
    s = json.dumps({k: cfg.get(k) for k in keys}, sort_keys=True, default=str)
    return hashlib.sha256(s.encode()).hexdigest()[:12]


def run_is_finished(run_dir: Path) -> bool:
    return (Path(run_dir) / "metrics.json").exists()
