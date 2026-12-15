"""Driver: runs the S0 pilot jobs sequentially (one GPU process at a time)."""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 500
JOBS = [
    ("unet_r34", "6e-5", "ce_dice"), ("unet_r34", "6e-5", "wce_dice"),
    ("unet_r34", "2e-4", "ce_dice"), ("unet_r34", "2e-4", "wce_dice"),
    ("pfm_adapter", "5e-4", "ce_dice"), ("pfm_adapter", "5e-4", "wce_dice"),
    ("pfm_adapter", "1e-3", "ce_dice"), ("pfm_adapter", "1e-3", "wce_dice"),
]


def main() -> None:
    t0 = time.time()
    for arm, lr, loss in JOBS:
        tag = f"{arm}_lr{float(lr):g}_{loss}"
        metrics = REPO / "outputs/v2/runs" / f"pilot_{tag}_s0" / "metrics.json"
        if metrics.exists():
            print(f"skip {tag} (finished)")
            continue
        cmd = [sys.executable, str(REPO / "scripts/v2/pilot.py"), "--arm", arm, "--lr", lr,
               "--loss", loss, "--steps", str(STEPS), "--eval-every", str(STEPS // 2),
               "--val-subsample", "256", "--tag", f"{arm}_lr{float(lr):g}_{loss}"]
        print(f"\n=== {tag} ({STEPS} steps) === at {(time.time()-t0)/60:.1f} min", flush=True)
        subprocess.run(cmd, check=False)
    print(f"\npilot driver done in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
