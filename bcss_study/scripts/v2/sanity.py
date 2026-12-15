"""Sanity-check runner for the slide review (GPU, one job per invocation).

Same training math as src/v2/train.py (v2 dataset / losses / metrics) but with:
  * periodic monitor evaluation (eval every `eval_every` steps or every epoch),
  * best.pt saved when the monitor mIoU improves + final.pt,
  * at the end both checkpoints are evaluated on the held-out eval set and the
    CORE / L5 / ALL20 metrics + per-image confusion matrices are stored.

Outputs: outputs/slides/sanity/<job>/{metrics.json,final.pt,best.pt,confusions_final.npz,confusions_best.npz}
Run:     python scripts/v2/sanity.py --job sanity_pilot5k_segformer_b2
Driver:  python scripts/v2/run_sanity.py
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.v2 import data as D  # noqa: E402
from src.v2.labels import IGNORE, build_train_lut, load_codes  # noqa: E402
from src.v2.losses import Loss, inverse_sqrt_weights  # noqa: E402
from src.v2.metrics import CLASSES20, all_metrics  # noqa: E402
from src.v2.models import build  # noqa: E402

ROOT = Path(os.environ.get("BCSS_ROOT", r"E:\Download Chrome\archive"))
V2 = REPO / "outputs" / "v2"
OUT = REPO / "outputs" / "slides" / "sanity"
TSV = ROOT / "gtruth_codes_512.tsv"

_full_hed = {"hflip": 0.5, "vflip": 0.5, "rot90": 0.5, "crop": True, "hed": 0.02, "color": 0.1}

_FULL_FT = {"unet_r34", "segformer_b2"}
_NORM = {"unet_r34": "imagenet", "segformer_b2": "imagenet", "pfm_dec": "imagenet",
         "pfm_adapter": "imagenet", "vitin_adapter": "half"}


def make_presets() -> dict:
    s0 = json.loads((REPO / "splits/S0.json").read_text())
    v1 = json.loads((REPO / "outputs/splits.json").read_text())
    p = {}
    for arm, lr in [("segformer_b2", 2e-4), ("pfm_adapter", 5e-4)]:
        p[f"sanity_pilot5k_{arm}"] = dict(
            mode="steps", arm=arm, lr_head=lr, lr_enc=(lr if arm in _FULL_FT else None),
            loss="ce_dice", steps=5000, eval_every=1000, crop=384, aug=dict(_full_hed), norm=_NORM[arm],
            train=s0["train"], monitor=s0["val"][:256], eval=s0["val"], patience=None, epochs=None)
    for loss in ["ce_dice", "wce_dice"]:
        p[f"sanity_s0_unet_{loss.replace('ce_dice', 'ce').replace('wce_dice', 'wce')}_5k"] = dict(
            mode="steps", arm="unet_r34", lr_head=2e-4, lr_enc=2e-4, loss=loss, steps=5000,
            eval_every=1000, crop=384, aug=dict(_full_hed), norm="imagenet",
            train=s0["train"], monitor=s0["val"][:256], eval=s0["val"], patience=None, epochs=None)
    # v1 E0a reproduction: v1 splits, v1 hyper-parameters, full 512 tile, unweighted CE+Dice,
    # early stopping patience 6 on internal_val (mIoU over present classes).
    counts = np.load(V2 / "cache/per_patch_counts.npz")
    meta_names = pd.read_csv(V2 / "patch_meta.csv")["name"].tolist()
    usable = set(meta_names[i] for i in np.where(counts["counts"][:, [c for c in range(22) if c not in (0, 7)]].sum(1) > 0)[0])
    eval_names = [n for n in v1["test_final"] if n in usable]
    p["sanity_s2_e0a_repro"] = dict(
        mode="epochs", arm="unet_r34", lr_head=3e-4, lr_enc=1e-4, loss="ce_dice", steps=None,
        eval_every=None, crop=512, aug={"hflip": 0.5, "vflip": 0.5, "rot90": 0.5, "crop": False,
                                        "hed": 0.0, "color": 0.1}, norm="imagenet",
        train=v1["train_final"], monitor=v1["internal_val"], eval=eval_names,
        patience=6, epochs=16)
    return p


PRESETS = make_presets()


@torch.inference_mode()
def evaluate(model, loader, n_classes: int, device: str, amp_dtype, per_image: bool = False):
    model.eval()
    mat = np.zeros((n_classes, n_classes), dtype=np.int64)
    mats = []
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["mask"].numpy()
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(x)
        pred = logits.float().argmax(1).cpu().numpy()
        for i in range(pred.shape[0]):
            g = y[i].ravel()
            p = pred[i].ravel()
            keep = (g != IGNORE) & (g >= 0) & (g < n_classes)
            m = np.zeros((n_classes, n_classes), dtype=np.int64)
            if keep.any():
                m += np.bincount(g[keep] * n_classes + p[keep], minlength=n_classes * n_classes).reshape(n_classes, n_classes)
            mat += m
            if per_image:
                mats.append(m)
    out = {"mat": mat, "mats": np.stack(mats) if per_image else None}
    return out


def summarize(mat: np.ndarray) -> dict:
    am = all_metrics(mat)
    return {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in am.items()}


def make_optim_v1(model, cfg: dict):
    prefixes = ("decoder", "cnn", "model.decode_head", "decode_head", "segmentation_head")
    head, rest = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (head if any(n.startswith(x) for x in prefixes) else rest).append(p)
    wd = cfg["weight_decay"]
    groups = []
    if head:
        groups.append({"params": head, "base_lr": cfg["lr"]["head"]})
    if rest:
        base = cfg["lr"].get("encoder", cfg["lr"]["head"])
        groups.append({"params": rest, "base_lr": base})
    return torch.optim.AdamW(groups, weight_decay=wd)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, choices=sorted(PRESETS))
    args = ap.parse_args()
    job = args.job
    cfg = PRESETS[job]
    run_dir = OUT / job
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "metrics.json").exists():
        print(f"skip {job}: finished")
        return

    device = "cuda"
    torch.manual_seed(0)
    np.random.seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.benchmark = True

    n_classes = len(CLASSES20)
    code2name, _ = load_codes(TSV)
    lut = build_train_lut(code2name)
    counts = np.load(V2 / "cache/per_patch_counts.npz")["counts"]
    meta_names = pd.read_csv(V2 / "patch_meta.csv")["name"].tolist()
    idx = {n: i for i, n in enumerate(meta_names)}
    tr_counts = counts[[idx[n] for n in cfg["train"]]].sum(0)
    tr_cls = np.zeros(n_classes, dtype=np.float64)
    for code, ci in enumerate(lut[:22]):
        if ci != IGNORE:
            tr_cls[ci] += tr_counts[code]
    weights = inverse_sqrt_weights(tr_cls) if "wce" in cfg["loss"] else None

    bs, accum, workers = 4, 4, 1
    ds_tr = D.BCSSv2(ROOT, list(cfg["train"]), "train", TSV, img_size=512, crop=cfg["crop"],
                     train=True, aug=cfg["aug"], norm=cfg["norm"], seed=0)
    tr_loader = D.loader(ds_tr, bs, workers, shuffle=True, drop_last=True)
    ds_mon = D.BCSSv2(ROOT, list(cfg["monitor"]), "monitor", TSV, img_size=512, crop=None,
                      train=False, norm=cfg["norm"])
    mon_loader = D.loader(ds_mon, 8, 0, shuffle=False, drop_last=False)
    ds_ev = D.BCSSv2(ROOT, list(cfg["eval"]), "eval", TSV, img_size=512, crop=None,
                     train=False, norm=cfg["norm"])
    ev_loader = D.loader(ds_ev, 8, 0, shuffle=False, drop_last=False)

    model = build(cfg["arm"], n_classes, {}).to(device)
    base_cfg = {"weight_decay": 1e-4, "lr": {"head": cfg["lr_head"]}}
    if cfg["lr_enc"] is not None:
        base_cfg["lr"]["encoder"] = cfg["lr_enc"]
    opt = make_optim_v1(model, base_cfg)
    loss_fn = Loss(n_classes, cfg["loss"], weights).to(device)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    steps_per_epoch = max(1, len(cfg["train"]) // (bs * accum))
    if cfg["mode"] == "steps":
        total_steps = cfg["steps"]
        eval_every = cfg["eval_every"]
    else:
        total_steps = steps_per_epoch * cfg["epochs"]
        eval_every = None  # evaluate at the end of each epoch
    warm = min(3 * steps_per_epoch, max(1, total_steps // 5))

    def lr_scale(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        p = (step - warm) / max(1, total_steps - warm)
        return 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))

    params = [p for g in opt.param_groups for p in g["params"]]
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    model.train()
    step, epoch, micro = 0, 0, 0
    opt.zero_grad(set_to_none=True)
    history = []
    best_miou, best_step, best_state = -1.0, 0, None
    bad_epochs = 0

    def monitor_eval(ev_step: int) -> dict:
        res = evaluate(model, mon_loader, n_classes, device, amp_dtype)
        mat = res["mat"]
        am = summarize(mat)
        return {"step": int(ev_step), "mon_miou20": _miou20(mat), "mon_core_miou": am["core_miou"],
                "mon_all20_miou": am["all20_miou"], "mon_pixel_acc": am["pixel_acc"]}

    while step < total_steps:
        epoch += 1
        ds_tr.set_epoch(epoch)
        for bi, batch in enumerate(tr_loader):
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
                opt.zero_grad(set_to_none=True)
                micro = 0
                continue
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            micro += 1
            if micro == accum:
                scale = lr_scale(step)
                for g in opt.param_groups:
                    g["lr"] = g["base_lr"] * scale
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                if scaler.is_enabled():
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                opt.zero_grad(set_to_none=True)
                micro = 0
                step += 1
                if eval_every and (step % eval_every == 0 or step == total_steps):
                    rec = monitor_eval(step)
                    rec["epoch"] = epoch
                    history.append(rec)
                    print(f"  [{job}] step {step}/{total_steps} | mon_miou20 {rec['mon_miou20']:.4f} "
                          f"core {rec['mon_core_miou']:.4f} | {(time.time()-t0)/60:.1f} min", flush=True)
                    if rec["mon_miou20"] > best_miou:
                        best_miou, best_step = rec["mon_miou20"], step
                        torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                                    "step": step, "mon": rec}, run_dir / "best.pt")
                    model.train()
        if cfg["mode"] == "epochs":
            rec = monitor_eval(step)
            rec["epoch"] = epoch
            history.append(rec)
            print(f"  [{job}] epoch {epoch} step {step}/{total_steps} | mon_miou20 {rec['mon_miou20']:.4f} "
                  f"core {rec['mon_core_miou']:.4f} | {(time.time()-t0)/60:.1f} min", flush=True)
            if rec["mon_miou20"] > best_miou:
                best_miou, best_step, bad_epochs = rec["mon_miou20"], step, 0
                torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                            "step": step, "epoch": epoch, "mon": rec}, run_dir / "best.pt")
            else:
                bad_epochs += 1
                if bad_epochs >= cfg["patience"]:
                    print(f"  [{job}] early stop at epoch {epoch} (patience {cfg['patience']})", flush=True)
                    break
        if step % 500 == 0:
            torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "step": step},
                       run_dir / "last.pt")

    minutes = (time.time() - t0) / 60
    torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "step": step},
               run_dir / "final.pt")

    # evaluate final and best checkpoints on the eval set
    res_final = evaluate(model, ev_loader, n_classes, device, amp_dtype, per_image=True)
    final_sum = summarize(res_final["mat"])
    final_sum = {k: v for k, v in final_sum.items() if not k.startswith("core_per_class_support")}
    np.savez_compressed(run_dir / "confusions_final.npz", mats=res_final["mats"].astype(np.int32),
                        names=np.array(list(cfg["eval"]), dtype=object))

    best_sum, best_core_dummy = None, None
    if (run_dir / "best.pt").exists():
        ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
        model.load_state_dict({k: torch.as_tensor(v) for k, v in ck["model"].items()})
        model.to(device)
        res_best = evaluate(model, ev_loader, n_classes, device, amp_dtype, per_image=True)
        best_sum = summarize(res_best["mat"])
        best_sum = {k: v for k, v in best_sum.items() if not k.startswith("core_per_class_support")}
        np.savez_compressed(run_dir / "confusions_best.npz", mats=res_best["mats"].astype(np.int32),
                            names=np.array(list(cfg["eval"]), dtype=object))

    out = {
        "job": job, "arm": cfg["arm"], "mode": cfg["mode"], "steps": int(step), "total_steps": int(total_steps),
        "minutes": minutes, "seconds_per_step": minutes * 60 / max(step, 1),
        "peak_gb": torch.cuda.max_memory_allocated() / 1024 ** 3,
        "config": {k: cfg[k] for k in ("lr_head", "lr_enc", "loss", "crop", "norm", "epochs", "patience")},
        "n_train": len(cfg["train"]), "n_monitor": len(cfg["monitor"]), "n_eval": len(cfg["eval"]),
        "history": history, "best_step": best_step, "best_mon_miou20": best_miou,
        "final": final_sum, "best": best_sum,
    }
    (run_dir / "metrics.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(f"[done] {job}: {step} steps in {minutes:.1f} min | final CORE {final_sum['core_miou']:.4f} "
          f"L5 {final_sum['l5_miou']:.4f} | best CORE "
          f"{best_sum['core_miou'] if best_sum else float('nan'):.4f} @ step {best_step}", flush=True)


def _miou20(mat: np.ndarray) -> float:
    """20-class mIoU over classes present in the confusion matrix (matches pilot 'mon_miou')."""
    m = mat.astype(np.float64)
    tp = np.diag(m)
    fp = m.sum(0) - tp
    fn = m.sum(1) - tp
    sup = m.sum(1)
    iou = np.where(tp + fp + fn > 0, tp / np.maximum(tp + fp + fn, 1), np.nan)
    pres = sup > 0
    return float(np.nanmean(iou[pres])) if pres.any() else float("nan")


if __name__ == "__main__":
    main()
