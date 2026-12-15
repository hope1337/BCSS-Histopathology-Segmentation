"""Control for check 9: same 64 patches, same schedule, but a fully trainable U-Net (E0a).

If the U-Net memorises the 64 patches quickly while E2 cannot, the bottleneck is the frozen
encoder/decoder coupling, not a label or loss bug.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.train import train_run
from src.utils import load_config


def main() -> None:
    tiny = json.loads((REPO / "outputs/splits_overfit64.json").read_text())
    real = json.loads((REPO / "outputs/splits.json").read_text())
    tiny["test_final"] = real["test_final"][:8]  # only so the final test pass has valid paths
    cfg = load_config(REPO / "configs/a7_overfit64_unet.yaml")
    cfg["_root"] = os.environ.get("BCSS_ROOT", r"E:\Download Chrome\archive")
    cfg["data"]["root"] = cfg["_root"]
    cfg["_class_counts"] = str(REPO / "outputs/cache/train_class_counts.npy")
    cfg["train"]["resume"] = False
    res = train_run(cfg, seed=0, splits=tiny, run_dir=REPO / "outputs/runs/a7_overfit64_unet")
    print(f"\nUNET OVERFIT: epochs={res['epochs_run']} best_epoch={res['best_epoch']} "
          f"train(=same 64) mIoU={res['best_val_miou']:.4f} test(=same 64)={res['test']['miou']:.4f}")


if __name__ == "__main__":
    main()
