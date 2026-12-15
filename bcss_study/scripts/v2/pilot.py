"""S0 pilot: one job = (arm, lr, loss, steps) on the S0 split. Skips finished runs.

Example: python scripts/v2/pilot.py --arm unet_r34 --lr 2e-4 --loss ce_dice --steps 1200
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.v2.train import run_training

NORM = {"unet_r34": "imagenet", "segformer_b2": "imagenet", "pfm_dec": "imagenet", "pfm_adapter": "imagenet",
        "pfm_lora": "imagenet", "vitin_adapter": "half", "dinov2_adapter": "imagenet"}
FULL_FT = {"unet_r34", "segformer_b2"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("BCSS_ROOT", r"E:\Download Chrome\archive"))
    ap.add_argument("--out", default="outputs/v2")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--loss", default="ce_dice", choices=["ce_dice", "wce_dice"])
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--eval-every", type=int, default=400)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val-subsample", type=int, default=400)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    s0 = json.loads((REPO / "splits/S0.json").read_text())
    meta = json.loads((REPO / "configs/core_classes.json").read_text())
    n_classes = meta["n_classes"]
    lr_dict = {"head": args.lr}
    if args.arm in FULL_FT:
        lr_dict["encoder"] = args.lr
    cfg = {
        "arm": args.arm, "n_classes": n_classes, "crop": 384,
        "aug": {"hflip": 0.5, "vflip": 0.5, "rot90": 0.5, "hed": 0.02, "color": 0.1, "crop": True},
        "batch_size": args.batch, "grad_accum": args.accum, "workers": args.workers,
        "weight_decay": 1e-4, "loss": args.loss, "lr": lr_dict, "steps": args.steps,
        "eval_every": args.eval_every, "norm": NORM[args.arm], "model": {},
        "resume": True, "seed": 0,
        "_counts_path": str(out / "cache/per_patch_counts.npz"),
        "_meta_names": __import__("pandas").read_csv(out / "patch_meta.csv")["name"].tolist(),
    }
    salt_src = json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")}, sort_keys=True)
    cfg["_salt"] = hashlib.sha256(salt_src.encode()).hexdigest()[:10]
    tag = args.tag or f"{args.arm}_lr{args.lr:g}_{args.loss}"
    run_dir = out / "runs" / f"pilot_{tag}_s0"
    val_names = s0["val"][:args.val_subsample]
    res = run_training(cfg, root, root / "gtruth_codes_512.tsv", s0["train"], val_names, val_names,
                       run_dir, seed=0)
    (out / "pilot").mkdir(parents=True, exist_ok=True)
    (out / "pilot" / f"{tag}.json").write_text(json.dumps({k: v for k, v in res.items() if k != "config"},
                                                          indent=1, default=str))
    print(json.dumps({k: res[k] for k in ("arm", "steps", "seconds_per_step", "minutes", "peak_gb", "test")},
                     indent=1, default=str))


if __name__ == "__main__":
    main()
