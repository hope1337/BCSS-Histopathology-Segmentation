"""v2 trainer: fixed step schedule, no early stopping, final checkpoint evaluated.

Monitor evaluation (if enabled) runs on a loader that is never the evaluation/test fold except in
the pilot, where S0 val is meant for tuning.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import data as D
from .labels import IGNORE, miou_from_matrix
from .losses import Loss, inverse_sqrt_weights
from .models import build, head_prefixes


def make_optim(model, cfg: dict):
    head_pref = head_prefixes(cfg["arm"])
    head, rest = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (head if any(n.startswith(x) for x in head_pref) else rest).append(p)
    wd = cfg["weight_decay"]
    groups = []
    if head:
        groups.append({"params": head, "base_lr": cfg["lr"]["head"], "lr": cfg["lr"]["head"]})
    if rest:
        base = cfg["lr"].get("encoder", cfg["lr"]["head"])
        groups.append({"params": rest, "base_lr": base, "lr": base})
    return torch.optim.AdamW(groups, weight_decay=wd)


@torch.inference_mode()
def evaluate(model, loader, n_classes: int, device: str, amp_dtype) -> tuple[dict, np.ndarray]:
    model.eval()
    per_image = []
    mat = np.zeros((n_classes, n_classes), dtype=np.int64)
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["mask"].numpy()
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(x)
        pred = logits.float().argmax(1).cpu().numpy()
        for i in range(pred.shape[0]):
            m = np.zeros((n_classes, n_classes), dtype=np.int64)
            g = y[i].ravel(); p = pred[i].ravel()
            keep = (g != IGNORE) & (g >= 0) & (g < n_classes)
            if keep.any():
                m += np.bincount(g[keep] * n_classes + p[keep], minlength=n_classes * n_classes).reshape(n_classes, n_classes)
            per_image.append(m)
            mat += m
    return miou_from_matrix(mat), np.stack(per_image)


def run_training(cfg: dict, root: Path, tsv: Path, train_names, monitor_names, test_names,
                 run_dir: Path, seed: int = 0, device: str = "cuda") -> dict:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "metrics.json").exists():
        return json.loads((run_dir / "metrics.json").read_text())
    torch.manual_seed(seed); np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

    counts = np.load(cfg["_counts_path"])["counts"]
    meta_names = cfg["_meta_names"]
    idx = {n: i for i, n in enumerate(meta_names)}
    tr_idx = [idx[n] for n in train_names]
    tr_counts = counts[tr_idx].sum(0)

    n_classes = cfg["n_classes"]
    ds_tr = D.BCSSv2(root, list(train_names), "train", tsv, img_size=512, crop=cfg["crop"], train=True,
                     aug=cfg["aug"], norm=cfg["norm"], seed=seed)
    bs, accum, workers = cfg["batch_size"], cfg["grad_accum"], cfg["workers"]
    train_loader = D.loader(ds_tr, bs, workers, shuffle=True, drop_last=True)
    ds_mon = D.BCSSv2(root, list(monitor_names), "monitor", tsv, img_size=512, crop=None, train=False, norm=cfg["norm"])
    mon_loader = D.loader(ds_mon, 8, min(workers, 2), shuffle=False, drop_last=False)
    ds_te = D.BCSSv2(root, list(test_names), "test_final", tsv, img_size=512, crop=None, train=False, norm=cfg["norm"])
    te_loader = D.loader(ds_te, 8, min(workers, 2), shuffle=False, drop_last=False)

    model = build(cfg["arm"], n_classes, cfg.get("model", {})).to(device)
    opt = make_optim(model, cfg)
    steps_per_epoch = max(1, len(train_names) // (bs * accum))
    total_steps = cfg["steps"]
    warm = min(3 * steps_per_epoch, max(1, total_steps // 5))
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    from .labels import build_train_lut, load_codes
    lut = build_train_lut(load_codes(tsv)[0])
    tr_cls = np.zeros(n_classes, dtype=np.float64)
    for code, ci in enumerate(lut[:22]):
        if ci != IGNORE:
            tr_cls[ci] += tr_counts[code]
    weights = inverse_sqrt_weights(tr_cls) if "wce" in cfg["loss"] else None
    loss_fn = Loss(n_classes, cfg["loss"], weights).to(device)

    start_step, hist, state = 0, [], "fresh"
    last = run_dir / "last.pt"
    if last.exists() and cfg.get("resume", True):
        ck = torch.load(last, map_location="cpu", weights_only=False)
        if ck.get("salt") == cfg["_salt"] and ck.get("seed") == seed:
            model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
            start_step, hist = ck["step"], ck["hist"]
            state = "resumed"
    log = open(run_dir / "train.log", "a", encoding="utf-8")

    def lr_scale(step):
        if step < warm:
            return (step + 1) / warm
        p = (step - warm) / max(1, total_steps - warm)
        return 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))

    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    model.train()
    step = start_step
    micro = 0
    epoch = 0
    opt.zero_grad(set_to_none=True)
    while step < total_steps:
        epoch += 1
        ds_tr.set_epoch(epoch)
        for bi, batch in enumerate(train_loader):
            if step >= total_steps:
                break
            y = batch["mask"].to(device, non_blocking=True)
            if not bool((y != IGNORE).any()):
                continue
            x = batch["image"].to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=True):
                logits = model(x)
                loss = loss_fn(logits, y) / accum
            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True); micro = 0; continue
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            micro += 1
            if micro == accum:
                scale = lr_scale(step)
                for g in opt.param_groups:
                    g["lr"] = g["base_lr"] * scale
                torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
                if scaler.is_enabled():
                    scaler.step(opt); scaler.update()
                else:
                    opt.step()
                opt.zero_grad(set_to_none=True)
                micro = 0
                step += 1
                if step % cfg["eval_every"] == 0 or step == total_steps:
                    res, _ = evaluate(model, mon_loader, n_classes, device, amp_dtype)
                    hist.append({"step": step, "mon_miou": res["miou"], "mon_mdice": res["mdice"],
                                 "mon_pixacc": res["pixel_acc"]})
                    print(f"  step {step:5d} | mon mIoU {res['miou']:.4f} | lr {opt.param_groups[-1]['lr']:.2e} | "
                          f"{(time.time()-t0)/60:.1f} min", flush=True)
                    log.write(json.dumps(hist[-1]) + "\n"); log.flush()
                    model.train()
            if step % 200 == 0 and micro == 0:
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                            "hist": hist, "salt": cfg["_salt"], "seed": seed}, last)

    torch.save({"model": model.state_dict(), "step": step, "salt": cfg["_salt"], "seed": seed}, run_dir / "final.pt")
    res_te, per_image = evaluate(model, te_loader, n_classes, device, amp_dtype)
    np.savez_compressed(run_dir / "test_confusions.npz", mats=per_image.astype(np.int32),
                        names=np.array(list(test_names), dtype=object))
    minutes = (time.time() - t0) / 60
    out = {"arm": cfg["arm"], "seed": seed, "steps": step, "eval_every": cfg["eval_every"],
           "seconds_per_step": minutes * 60 / max(step - start_step, 1),
           "minutes": minutes, "peak_gb": torch.cuda.max_memory_allocated() / 1024 ** 3,
           "monitor": hist, "test": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                                     for k, v in res_te.items() if k in ("miou", "mdice", "pixel_acc", "n_classes")},
           "test_per_class_iou": {int(i): float(x) for i, x in enumerate(res_te["iou"]) if res_te["present"][i]},
           "test_per_class_support": {int(i): float(x) for i, x in enumerate(res_te["support"]) if res_te["present"][i]},
           "config": {k: v for k, v in cfg.items() if not k.startswith("_")}}
    (run_dir / "metrics.json").write_text(json.dumps(out, indent=1, default=str))
    log.close()
    return out
