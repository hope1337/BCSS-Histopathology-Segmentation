"""Smoke test: metric maths + every architecture on a tiny subset (1 epoch)."""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import load_splits
from src.metrics import ConfusionMatrix, bootstrap_ci
from src.train import train_run
from src.utils import load_config


def test_metrics() -> None:
    # 3 classes, ignore 0. gt/pred chosen so TP/FP/FN are hand-checkable.
    gt = np.array([[1, 1, 2, 2], [1, 2, 2, 3], [3, 3, 0, 0], [2, 1, 1, 1]])
    pred = np.array([[1, 1, 2, 3], [1, 2, 3, 3], [3, 2, 1, 1], [2, 1, 2, 1]])
    cm = ConfusionMatrix(4, ignore_index=0)
    cm.add(pred, gt)
    s = cm.summary()
    # hand-checked from the arrays above (row = gt, col = pred):
    # gt1 -> pred1 x5, pred2 x1 ; gt2 -> pred2 x3, pred3 x2 ; gt3 -> pred3 x2, pred2 x1
    expected = np.zeros((4, 4), dtype=np.int64)
    expected[1, 1], expected[1, 2] = 5, 1
    expected[2, 2], expected[2, 3] = 3, 2
    expected[3, 3], expected[3, 2] = 2, 1
    assert (cm.mat == expected).all(), cm.mat
    assert s["per_class_support"][1] == 6 and s["per_class_support"][2] == 5
    iou1 = 5 / (5 + 0 + 1)  # tp / (tp+fp+fn)
    assert abs(s["per_class_iou"][1] - iou1) < 1e-9, (s["per_class_iou"][1], iou1)
    assert abs(s["per_class_dice"][1] - 10 / 11) < 1e-9
    # ignored pixels: class 0 gt never counted
    assert s["per_class_support"].get(0) is None
    assert s["confusion_matrix"][0][0] == 0
    # ignore all -> returns nan-free zeros
    cm2 = ConfusionMatrix(3, ignore_index=0)
    cm2.add(np.zeros((4, 4), int), np.zeros((4, 4), int))
    assert cm2.mat.sum() == 0
    # bootstrap works on stacked per-image matrices
    mats = np.stack([cm.mat] * 8).astype(np.int32)
    ci = bootstrap_ci(mats, n_boot=20, seed=1)
    assert ci["miou_ci"][0] <= ci["miou_ci"][1]
    print("PASS metrics (confusion/IoU/Dice/ignore/bootstrap)")


def test_label_space() -> None:
    from src.data import label_map
    m = label_map("main5")
    assert m[0] == 0 and m[1] == 0 and m[2] == 1 and m[3] == 2 and m[4] == 3
    assert (m[5:] == 4).all() and m[7] == 4
    f = label_map("full21")
    assert (f[:22] == np.arange(22)).all()
    print("PASS label spaces (main5 / full21)")


def tiny_splits(splits: dict, n_train=12, n_val=8, n_test=8) -> dict:
    # one group only would be unrealistic; take first files across several groups
    return {
        "train_final": splits["train_final"][:n_train],
        "internal_val": splits["internal_val"][:n_val],
        "test_final": splits["test_final"][:n_test],
    }


ARCHS = ["e0a_unet_r34", "e0b_segformer_b2", "e1_phikon_dec", "e2_phikon_cnn", "e3_phikon_lora16", "e4_vitb_imagenet_cnn"]


def main() -> None:
    test_metrics()
    test_label_space()
    repo = Path(__file__).resolve().parents[1]
    splits = tiny_splits(load_splits(repo / "outputs/splits.json"))
    ok = []
    for stem in ARCHS:
        cfg = load_config(repo / "configs" / f"{stem}.yaml")
        cfg["_root"] = r"E:\Download Chrome\archive"
        cfg["data"]["root"] = cfg["_root"]
        cfg["_class_counts"] = str(repo / "outputs/cache/train_class_counts.npy")
        cfg["data"]["img_size"] = 128
        cfg["data"]["num_workers"] = 0
        cfg["train"].update({"epochs": 1, "batch_size": 2, "eval_batch_size": 2, "grad_accum": 2,
                             "patience": 1, "warmup_epochs": 0, "resume": False})
        run_dir = repo / "outputs" / "smoke" / stem
        try:
            r = train_run(cfg, seed=0, splits=splits, run_dir=run_dir)
            assert 0 <= r["test"]["miou"] <= 1 and np.isfinite(r["test"]["mdice"])
            ok.append(stem)
            print(f"PASS {stem}: params {r['params_total']/1e6:.1f}M trainable {r['params_trainable']/1e6:.1f}M "
                  f"| test mIoU {r['test']['miou']:.3f}")
        except Exception:
            print(f"FAIL {stem}")
            traceback.print_exc()
    print(f"\n{len(ok)}/{len(ARCHS)} architectures passed: {ok}")
    if len(ok) != len(ARCHS):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
