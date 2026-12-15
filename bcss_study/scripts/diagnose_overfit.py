"""Check 9: can the E2 architecture overfit 64 training patches (21 classes, 100 epochs, no aug)?

If train mIoU on the same 64 patches stays low, something is wrong in model/loss/labels.
Writes outputs/splits_overfit64.json and outputs/runs/a6_overfit64/.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.train import train_run
from src.utils import load_config

N = 64


def main() -> None:
    splits = json.loads((REPO / "outputs/splits.json").read_text())
    names = splits["train_final"]
    rng = np.random.RandomState(0)
    # keep it to a few cases so the subset is homogeneous, but not a single patch
    idx = rng.choice(len(names), size=N, replace=False)
    sub = [names[i] for i in sorted(idx)]
    tiny = {"train_final": sub, "internal_val": sub, "test_final": splits["test_final"][:8]}
    (REPO / "outputs/splits_overfit64.json").write_text(json.dumps(tiny, indent=1), encoding="utf-8")

    cfg = load_config(REPO / "configs/a6_overfit64.yaml")
    cfg["_root"] = os.environ.get("BCSS_ROOT", r"E:\Download Chrome\archive")
    cfg["data"]["root"] = cfg["_root"]
    cfg["_class_counts"] = str(REPO / "outputs/cache/train_class_counts.npy")
    cfg["train"]["resume"] = False
    res = train_run(cfg, seed=0, splits=tiny, run_dir=REPO / "outputs/runs/a6_overfit64")
    print(f"\nOVERFIT RESULT: epochs={res['epochs_run']} best_epoch={res['best_epoch']} "
          f"train/val(=same 64) mIoU={res['best_val_miou']:.4f} test(=same 64) mIoU={res['test']['miou']:.4f} "
          f"mDice={res['test']['mdice']:.4f}")


if __name__ == "__main__":
    main()
