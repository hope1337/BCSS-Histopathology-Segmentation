"""Driver: run the sanity-check jobs sequentially, one GPU process at a time, resumable."""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
JOBS = [
    "sanity_pilot5k_segformer_b2",
    "sanity_pilot5k_pfm_adapter",
    "sanity_s0_unet_ce_5k",
    "sanity_s0_unet_wce_5k",
    "sanity_s2_e0a_repro",
]


def main() -> None:
    t0 = time.time()
    out = REPO / "outputs" / "slides" / "sanity"
    out.mkdir(parents=True, exist_ok=True)
    for job in JOBS:
        meta = out / job / "metrics.json"
        if meta.exists():
            print(f"skip {job} (finished)", flush=True)
            continue
        print(f"\n=== {job} === at {(time.time() - t0) / 60:.1f} min", flush=True)
        cmd = [sys.executable, str(REPO / "scripts/v2/sanity.py"), "--job", job]
        subprocess.run(cmd, check=False)
    print(f"\nsanity driver done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
