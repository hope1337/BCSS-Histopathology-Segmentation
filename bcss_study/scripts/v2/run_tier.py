"""Run one tier: a list of arms x folds x seeds, sequentially, resumable, appends to results.csv."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.v2.train import run_training

ARMS = {
    "unet_r34": dict(arch="unet_r34", norm="imagenet", lr_head=2e-4, lr_enc=2e-4, steps=2500, loss="wce_dice"),
    "segformer_b2": dict(arch="segformer_b2", norm="imagenet", lr_head=2e-4, lr_enc=2e-4, steps=1500, loss="ce_dice"),
    "pfm_dec": dict(arch="pfm_dec", norm="imagenet", lr_head=5e-4, lr_enc=None, steps=1000, loss="ce_dice"),
    "pfm_adapter": dict(arch="pfm_adapter", norm="imagenet", lr_head=5e-4, lr_enc=None, steps=1000, loss="ce_dice"),
    "vitin_adapter": dict(arch="vitin_adapter", norm="half", lr_head=5e-4, lr_enc=None, steps=1000, loss="ce_dice"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("BCSS_ROOT", r"E:\Download Chrome\archive"))
    ap.add_argument("--out", default="outputs/v2")
    ap.add_argument("--tier", required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--split", default="S1", choices=["S1", "S1b", "S2", "S0"])
    ap.add_argument("--folds", nargs="*", type=int, default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0])
    ap.add_argument("--steps", type=int, default=None, help="override N_steps")
    ap.add_argument("--loss", default=None, help="override loss")
    ap.add_argument("--aug-off", action="store_true", help="disable HED/colour jitter (T1.2)")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-minutes", type=float, default=None, help="stop scheduling new runs after this")
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    meta = pd.read_csv(out / "patch_meta.csv")
    core = json.loads((REPO / "configs/core_classes.json").read_text())
    n_classes = core["n_classes"]

    if args.split == "S2":
        sp = json.loads((REPO / "splits/S2.json").read_text())
        folds = [{"fold": 0, "train": sp["train"], "test": sp["test"]}]
    else:
        d = json.loads((REPO / f"splits/{args.split}.json").read_text())
        folds = d["folds"] if "folds" in d else [{"fold": 0, "train": d["train"], "test": d["val"]}]
        if args.folds:
            folds = [f for f in folds if f["fold"] in args.folds]

    results_path = out / "results.csv"
    import time
    t_start = time.time()
    for arm in args.arms:
        a = ARMS[arm]
        for f in folds:
            for seed in args.seeds:
                run_id = f"{args.tier}_{arm}_{args.split}f{f['fold']}_s{seed}"
                run_dir = out / "runs" / run_id
                if (run_dir / "metrics.json").exists():
                    continue
                if args.max_minutes and (time.time() - t_start) / 60 > args.max_minutes:
                    print("time cap reached; stopping scheduler", flush=True)
                    return
                lr = {"head": a["lr_head"]}
                if a["lr_enc"] is not None:
                    lr["encoder"] = a["lr_enc"]
                aug = {"hflip": 0.5, "vflip": 0.5, "rot90": 0.5, "crop": True,
                       "hed": 0.0 if args.aug_off else 0.02, "color": 0.0 if args.aug_off else 0.1}
                cfg = {"arm": arm, "n_classes": n_classes, "crop": 384, "aug": aug,
                       "batch_size": args.batch, "grad_accum": args.accum, "workers": args.workers,
                       "weight_decay": 1e-4, "loss": args.loss or a["loss"], "lr": lr,
                       "steps": args.steps or a["steps"], "eval_every": (args.steps or a["steps"]),
                       "norm": a["norm"], "model": {}, "resume": True, "seed": seed,
                       "split": args.split, "tier": args.tier, "fold": f["fold"], "run_id": run_id,
                       "_counts_path": str(out / "cache/per_patch_counts.npz"),
                       "_meta_names": meta["name"].tolist()}
                salt = json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")}, sort_keys=True)
                cfg["_salt"] = hashlib.sha256(salt.encode()).hexdigest()[:10]
                monitor = f["train"][:128]
                try:
                    res = run_training(cfg, root, root / "gtruth_codes_512.tsv", f["train"], monitor,
                                       f["test"], run_dir, seed=seed)
                except Exception:
                    traceback.print_exc()
                    (run_dir / "FAILED.txt").write_text(traceback.format_exc(), encoding="utf-8")
                    continue
                row = {"run_id": run_id, "tier": args.tier, "arm": arm, "split": args.split,
                       "fold": f["fold"], "seed": seed, "steps": res["steps"], "lr_head": lr["head"],
                       "lr_encoder": lr.get("encoder"), "loss": cfg["loss"],
                       "aug": "off" if args.aug_off else "on", "crop": 384,
                       "test_miou_20": res["test"]["miou"], "test_mdice_20": res["test"]["mdice"],
                       "pixacc": res["test"]["pixel_acc"], "minutes": round(res["minutes"], 1),
                       "peak_gb": round(res["peak_gb"], 2),
                       "git": os.popen("git rev-parse --short HEAD").read().strip() or "no-git"}
                df = pd.DataFrame([row])
                if results_path.exists():
                    old = pd.read_csv(results_path)
                    if (old.run_id == run_id).any():
                        old = old[old.run_id != run_id]
                    df = pd.concat([old, df], ignore_index=True)
                df.to_csv(results_path, index=False)
                print(f"[done] {run_id}: 20-class mIoU {row['test_miou_20']:.4f} "
                      f"({row['minutes']} min, {row['peak_gb']} GB)", flush=True)


if __name__ == "__main__":
    main()
