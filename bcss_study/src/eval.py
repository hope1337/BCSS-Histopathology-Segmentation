"""Standalone evaluation of a finished run on test_final (with bootstrap CI)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import data as D
from src.metrics import bootstrap_ci
from src.models import build_model
from src.utils import load_json

ROOT_DEFAULT = os.environ.get("BCSS_ROOT", r"E:\Download Chrome\archive")


def build_from_run(run_dir: Path, device: str = "cuda"):
    meta = load_json(run_dir / "metrics.json")
    cfg = meta["config"]
    cfg["_root"] = cfg["data"].get("root") or ROOT_DEFAULT
    n_classes = D.SPACES[cfg["data"]["label_space"]]["n_classes"]
    model = build_model(cfg, n_classes, hf_token=os.environ.get("HF_TOKEN")).to(device)
    ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, cfg, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run_dir = Path(args.run_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg, meta = build_from_run(run_dir, device)
    n_classes = D.SPACES[cfg["data"]["label_space"]]["n_classes"]
    ignore = D.SPACES[cfg["data"]["label_space"]]["ignore_index"]
    splits = D.load_splits(Path.cwd() / "outputs/splits.json")
    ds = D.PatchDataset(root=cfg["_root"], names=splits["test_final"], split="test_final",
                        label_space=cfg["data"]["label_space"], img_size=cfg["data"]["img_size"],
                        train=False, norm=cfg["data"].get("norm", "imagenet"))
    loader = D.make_loader(ds, cfg["train"].get("eval_batch_size", 8), cfg["data"]["num_workers"], shuffle=False)
    from src.train import evaluate
    from src.utils import autocast_dtype
    res = evaluate(model, loader, n_classes, ignore, autocast_dtype(cfg["train"]["amp"]), device,
                   collect_per_image=True)
    mats = res.pop("_per_image")
    ci = bootstrap_ci(mats, n_boot=args.n_boot, seed=args.seed)
    print(json.dumps({k: res[k] for k in ("miou", "mdice", "pixel_acc", "n_classes_present")}, indent=1))
    print("bootstrap 95% CI:", json.dumps(ci))


if __name__ == "__main__":
    main()
