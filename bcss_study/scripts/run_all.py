"""Run configs x seeds, skipping runs that already have metrics.json."""
from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.train import run_is_finished, train_run
from src.utils import load_config

# Priority order from the protocol; --order overrides.
DEFAULT_ORDER = [
    "e0a_unet_r34", "e1_phikon_dec", "e2_phikon_cnn", "e3_phikon_lora16",
    "e4_vitb_imagenet_cnn", "e0b_segformer_b2",
    "a1_e2_224", "a4_e2_main5", "a2_e3_lora64", "a1_e2_448",
    "a3_e2_ce", "a3_e2_wce", "a3_e2_wce_dice",
]

PRIORITY_GROUPS = [
    ["e0a_unet_r34"],
    ["e1_phikon_dec", "e2_phikon_cnn", "e3_phikon_lora16", "e4_vitb_imagenet_cnn", "e0b_segformer_b2"],
    ["a1_e2_224", "a1_e2_448", "a2_e3_lora64", "a3_e2_ce", "a3_e2_wce", "a3_e2_wce_dice", "a4_e2_main5"],
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=None, help="config stems to run, in order")
    ap.add_argument("--all", action="store_true", help="run every config in DEFAULT_ORDER")
    ap.add_argument("--seeds", nargs="*", type=int, default=None, help="override seed list")
    ap.add_argument("--data-root", default=os.environ.get("BCSS_ROOT", r"E:\Download Chrome\archive"))
    ap.add_argument("--splits", default="outputs/splits.json")
    ap.add_argument("--out", default="outputs/runs")
    ap.add_argument("--max-minutes", type=float, default=None, help="wall-clock cap per run")
    ap.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    repo = Path(__file__).resolve().parents[1]
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    from src.data import load_splits

    splits = load_splits(repo / args.splits)
    class_counts = str((repo / "outputs/cache/train_class_counts.npy").resolve())

    stems = args.configs or (DEFAULT_ORDER if args.all else DEFAULT_ORDER)
    runs = []
    for stem in stems:
        cfg_path = repo / "configs" / f"{stem}.yaml"
        cfg = load_config(cfg_path)
        cfg["_root"] = str(Path(args.data_root))
        cfg["data"]["root"] = str(Path(args.data_root))
        cfg["_class_counts"] = class_counts
        cfg["train"]["hf_token"] = args.hf_token
        seeds = args.seeds if args.seeds is not None else cfg["train"].get("seeds", [0])
        for seed in seeds:
            run_dir = repo / args.out / f"{cfg['name']}_s{seed}"
            runs.append((cfg, seed, run_dir))

    print(f"{len(runs)} run(s) planned:")
    for cfg, seed, run_dir in runs:
        state = "SKIP (finished)" if run_is_finished(run_dir) else "run"
        print(f"  {cfg['name']}_s{seed:>2}  [{state}]")
    if args.dry_run:
        return

    for i, (cfg, seed, run_dir) in enumerate(runs, 1):
        if run_is_finished(run_dir):
            continue
        print(f"\n=== [{i}/{len(runs)}] {cfg['name']} seed={seed} -> {run_dir}", flush=True)
        try:
            train_run(cfg, seed, splits, run_dir, max_minutes=args.max_minutes)
        except Exception:
            traceback.print_exc()
            (run_dir / "FAILED.txt").write_text(traceback.format_exc(), encoding="utf-8")
            print(f"!! run failed, continuing: {cfg['name']}_s{seed}", flush=True)


if __name__ == "__main__":
    main()
