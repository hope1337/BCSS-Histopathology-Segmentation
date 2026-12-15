"""Checks 2/3/4/6: label-space merge experiment, metric unit test, rare-class behaviour,
per-case / per-institution error distribution. Pure CPU analysis of stored artefacts.

Writes: outputs/tables/merge_space_comparison.csv, rare_class_predictions.csv,
per_case_test_e2.csv, per_site_test_e2.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.data import FULL21_NAMES
from src.metrics import ConfusionMatrix, matrices_to_metrics

RUNS = REPO / "outputs/runs"
TAB = REPO / "outputs/tables"

# ---- label maps (index 0..21 -> merged index, -1 = dropped)
MAIN5_CODES = [1, 2, 3, 4]


def build_maps():
    a4_buggy = np.full(22, -1)      # same LUT the A4 run used: code1 -> 0 which is also ignore
    a4_buggy[2], a4_buggy[3], a4_buggy[4] = 1, 2, 3
    a4_buggy[5:] = 4
    fixed = np.full(22, -1)
    for i, c in enumerate(MAIN5_CODES):
        fixed[c] = i
    fixed[5:] = 4
    return a4_buggy, fixed


def merge_mats(mats: np.ndarray, lut: np.ndarray, n_out: int) -> np.ndarray:
    """(N,22,22) full21 per-image confusion -> (N,n_out,n_out+1).

    Predictions of classes that do not exist in the target space (e.g. E2 predicting tumour when
    scoring A4's 4-class task) cannot be silently dropped: they stay in the ground-truth support as
    false negatives, so they go to an explicit 'void' prediction column (index n_out).
    """
    a_gt = np.zeros((22, n_out))
    for i in range(22):
        if lut[i] >= 0:
            a_gt[i, lut[i]] = 1
    a_pred = np.zeros((22, n_out + 1))
    for j in range(22):
        a_pred[j, lut[j] if lut[j] >= 0 else n_out] = 1
    return np.einsum("ji,njk,kl->nil", a_gt, mats.astype(np.float64), a_pred)


def merged_metrics(mats: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray]:
    """mIoU/mDice of an (N,C,C+1) merged tensor; the void column only adds false negatives."""
    m = mats.sum(0)
    n_out = m.shape[0]
    core = m[:, :n_out]
    tp = np.diag(core)
    fp = core.sum(0) - tp
    support = m.sum(1)
    fn = support - tp
    iou = np.where(tp + fp + fn > 0, tp / np.maximum(tp + fp + fn, 1), np.nan)
    dice = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), np.nan)
    present = support > 0
    return float(np.nanmean(iou[present])), float(np.nanmean(dice[present])), iou, support


def metrics_from(mats: np.ndarray, present: np.ndarray | None = None):
    m = mats.sum(0)
    return matrices_to_metrics(m, present)


def toy_test():
    # gt/pred hand-computable, 3 classes, ignore 0
    gt = np.array([[1, 1, 2, 2], [1, 2, 2, 3], [3, 3, 0, 0], [2, 1, 1, 1]])
    pred = np.array([[1, 1, 2, 3], [1, 2, 3, 3], [3, 2, 1, 1], [2, 1, 2, 1]])
    cm = ConfusionMatrix(4, ignore_index=0)
    cm.add(pred, gt)
    s = cm.summary()
    expected = np.zeros((4, 4), dtype=np.int64)
    for g, p in zip(gt.ravel(), pred.ravel()):
        if g != 0:
            expected[g, p] += 1
    ok_matrix = (cm.mat == expected).all()
    # manual IoU: class1 tp=5 fp=0 fn=1 -> 5/6 ; class2 tp=3 fp=2 fn=2 -> 3/7 ; class3 tp=2 fp=2 fn=1 -> 2/5
    manual = {1: 5 / 6, 2: 3 / 7, 3: 2 / 5}
    ok_iou = all(abs(s["per_class_iou"][k] - v) < 1e-12 for k, v in manual.items())
    ok_mean = abs(s["miou"] - np.mean(list(manual.values()))) < 1e-12
    # ignore: class 0 never appears as GT or pred in the matrix; ignore-all returns nan-free summary
    ok_ignore = cm.mat[0].sum() == 0 and cm.mat[:, 0].sum() == 0
    cm2 = ConfusionMatrix(3, 0)
    cm2.add(np.ones((4, 4), int), np.zeros((4, 4), int))
    return {"matrix_ok": bool(ok_matrix), "iou_ok": bool(ok_iou), "mean_ok": bool(ok_mean),
            "ignore_ok": bool(ok_ignore), "ignore_all_empty": bool(cm2.mat.sum() == 0),
            "classes_in_mean": int(s["n_classes_present"])}


def main() -> None:
    splits = json.loads((REPO / "outputs/splits.json").read_text())
    test_names = splits["test_final"]
    cases = np.array([n.split("_xmin")[0].split("-DX")[0] for n in test_names])
    sites = np.array([c.split("-")[1] for c in cases])
    sup = pd.read_csv(TAB / "class_support.csv")
    tr = sup[sup.split == "train_final"].set_index("code")

    print("=== check 3: metric unit test ===")
    print(json.dumps(toy_test()))

    e2 = np.load(RUNS / "e2_phikon_cnn_s0/test_confusions.npz")["mats"]
    e1 = np.load(RUNS / "e1_phikon_dec_s0/test_confusions.npz")["mats"]
    e0a = np.load(RUNS / "e0a_unet_r34_s0/test_confusions.npz")["mats"]

    # how many pixels does E2 spend on the never-supervised class 0?
    col0_share = e2.sum(0)[:, 0].sum() / max(e2.sum(), 1)
    row0_share = e2.sum(0)[0, :].sum() / max(e2.sum(), 1)

    a4_buggy, fixed = build_maps()
    rows = []
    full_present = e2.sum(0).sum(1) > 0
    miou21, mdice21 = metrics_from(e2, full_present)
    rows.append({"variant": "E2 (21 classes, all present)", "n_classes_in_mean": int(full_present.sum()),
                 "miou": miou21, "mdice": mdice21, "note": "as reported in main_results"})

    few = [c for c in range(1, 22) if full_present[c] and tr.loc[c, "cases_present"] >= 5]
    present_few = np.zeros(22, bool)
    present_few[few] = True
    m_few, d_few = metrics_from(e2, present_few)
    rows.append({"variant": f"E2 (21 classes, restricted to {len(few)} classes with >=5 train cases)",
                 "n_classes_in_mean": len(few), "miou": m_few, "mdice": d_few,
                 "note": "excludes classes that cannot be learned from this split"})

    for name, lut, n_out, note in [
        ("E2 merged with A4's (buggy) map", a4_buggy, 5, "tumour+outside GT dropped; E2 predictions of "
                                                          "tumour/outside counted as false negatives"),
        ("E2 merged with corrected 5-class map", fixed, 5, "tumour scored; outside_roi ignored"),
    ]:
        mmerged = merge_mats(e2, lut, n_out)
        mi, md, iou_c, support_c = merged_metrics(mmerged)
        rows.append({"variant": name, "n_classes_in_mean": int((support_c > 0).sum()), "miou": mi, "mdice": md,
                     "note": note})
        print(f"  {name} per-class IoU: " +
              ", ".join(f"{k}:{iou_c[k]:.3f}" for k in range(n_out) if support_c[k] > 0))

    a4 = np.load(RUNS / "a4_e2_main5_s0/test_confusions.npz")["mats"]
    present_a4 = a4.sum(0).sum(1) > 0
    mi_a4, md_a4 = metrics_from(a4, present_a4)
    rows.append({"variant": "A4 trained on main5 (as executed, buggy map)", "n_classes_in_mean": int(present_a4.sum()),
                 "miou": mi_a4, "mdice": md_a4, "note": "tumor ignored during training AND evaluation"})
    # per-class IoU of A4 in its own space
    m = a4.sum(0).astype(float)
    tp = np.diag(m); fp = m.sum(0) - tp; fn = m.sum(1) - tp
    iou_a4 = tp / np.maximum(tp + fp + fn, 1)
    for k, nm in enumerate(["IGNORE(tumor+outside)", "stroma", "lymphocytic", "necrosis", "other"]):
        rows.append({"variant": f"A4 per-class IoU [{k}] {nm}", "n_classes_in_mean": 1,
                     "miou": float(iou_a4[k]), "mdice": float("nan"), "note": "A4's own label space"})
    # proof that A4's GT is exactly the buggy merge of the same test masks
    merged_gt = merge_mats(e2, a4_buggy, 5).sum(0).sum(1)
    print("\nA4 GT support (rows, its own space):", a4.sum(0).sum(1).astype(int).tolist())
    print("same test masks merged with A4's map:", merged_gt.astype(int).tolist())
    print("max abs difference:", int(np.abs(a4.sum(0).sum(1) - merged_gt).max()))

    df = pd.DataFrame(rows)

    # floor/ceiling context: constant majority-class predictor and the unlearnable-class ceiling
    gt_support = e2.sum(0).sum(1)
    valid = gt_support[1:].sum()
    const = np.zeros((22, 22))
    maj = 1 + int(np.argmax(gt_support[1:]))
    const[:, maj] = gt_support  # every valid pixel predicted as the majority class
    const[0, :] = 0
    mi_const, md_const = matrices_to_metrics(const, gt_support > 0)
    df = pd.concat([df, pd.DataFrame([{
        "variant": f"constant predictor (all = {FULL21_NAMES[maj]})", "n_classes_in_mean": int((gt_support > 0).sum()),
        "miou": mi_const, "mdice": md_const, "note": "metric floor with the same class set"}])], ignore_index=True)
    n_present = int((gt_support > 0).sum())
    n_unlearnable = int(sum(1 for c in range(1, 22) if gt_support[c] > 0 and tr.loc[c, "cases_present"] < 5))
    df = pd.concat([df, pd.DataFrame([{
        "variant": "oracle on learnable classes only", "n_classes_in_mean": n_present,
        "miou": (n_present - n_unlearnable) / n_present, "mdice": float("nan"),
        "note": f"{n_unlearnable} of {n_present} scored classes have <5 train cases -> can never score >0, "
                f"so 1.0 here means perfect on the rest"}])], ignore_index=True)
    df.to_csv(TAB / "merge_space_comparison.csv", index=False)
    print("\n=== check 2: label-space merge experiment ===")
    print(df.to_string(index=False))
    print(f"\nE2 pixels predicted as class 0 (never supervised): {100*col0_share:.2f}% ; "
          f"GT class 0 share on test: {100*row0_share:.2f}%")

    print("\n=== check 4: rare classes - predicted but never correct ===")
    m = e2.sum(0)
    pred_cnt = m.sum(0)
    gt_cnt = m.sum(1)
    rare = []
    for c in range(1, 22):
        if gt_cnt[c] == 0:
            continue
        iou = m[c, c] / max(m[c, :].sum() + m[:, c].sum() - m[c, c], 1)
        if iou == 0:
            rare.append({"code": c, "name": FULL21_NAMES[c], "train_cases": int(tr.loc[c, "cases_present"]),
                         "train_pixels": int(tr.loc[c, "pixels"]), "test_gt_pixels": int(gt_cnt[c]),
                         "test_predicted_pixels": int(pred_cnt[c]),
                         "top_confusion": f"gt {c} -> pred "
                                          f"{[(int(j), int(m[c, j])) for j in np.argsort(-m[c])[:3] if m[c, j] > 0]}"})
    rare_df = pd.DataFrame(rare)
    rare_df.to_csv(TAB / "rare_class_predictions.csv", index=False)
    print(rare_df.to_string(index=False))

    print("\n=== check 6: per-case / per-site error on test_final (E2) ===")
    per_case = []
    for case in np.unique(cases):
        sel = cases == case
        mats = e2[sel]
        mcase = mats.sum(0)
        present = mcase.sum(1) > 0
        mi, md = matrices_to_metrics(mcase, present)
        per_case.append({"case": case, "site": case.split("-")[1], "n_patches": int(sel.sum()),
                         "gt_pixels": int(mcase.sum()), "miou": mi, "mdice": md,
                         "n_classes_present": int(present.sum())})
    pc = pd.DataFrame(per_case).sort_values("miou")
    pc.to_csv(TAB / "per_case_test_e2.csv", index=False)
    print(f"cases={len(pc)}  mIoU min={pc.miou.min():.4f} p25={pc.miou.quantile(.25):.4f} "
          f"median={pc.miou.median():.4f} p75={pc.miou.quantile(.75):.4f} max={pc.miou.max():.4f}")
    print("worst 5 cases:"); print(pc.head(5).to_string(index=False))
    print("best 5 cases:"); print(pc.tail(5).to_string(index=False))
    print(f"share of test pixels in the worst 25% of cases: "
          f"{100*pc.head(max(1,len(pc)//4)).gt_pixels.sum()/pc.gt_pixels.sum():.1f}%")

    site_rows = []
    train_cases = {n.split("_xmin")[0].split("-DX")[0] for n in splits["train_final"]}
    tr_sites = {c.split("-")[1] for c in train_cases}
    for site, grp in pc.groupby("site"):
        mats = e2[sites == site].sum(0)
        present = mats.sum(1) > 0
        mi, md = matrices_to_metrics(mats, present)
        site_rows.append({"site": site, "in_train": site in tr_sites, "n_cases": len(grp),
                          "n_patches": int(grp.n_patches.sum()), "gt_pixels": int(grp.gt_pixels.sum()),
                          "miou": mi, "mdice": md, "n_classes_present": int(present.sum())})
    sd = pd.DataFrame(site_rows).sort_values("miou")
    sd.to_csv(TAB / "per_site_test_e2.csv", index=False)
    print("\nper site (site = tissue source site from TCGA barcode):")
    print(sd.to_string(index=False))
    print(f"test sites not present in train: {sorted(set(sd[~sd.in_train].site))}")
    sel = sites != "E2"
    mats_noe2 = e2[sel].sum(0)
    mi_noe2, md_noe2 = matrices_to_metrics(mats_noe2, mats_noe2.sum(1) > 0)
    print(f"\nE2 restricted to test sites != E2: mIoU={mi_noe2:.4f} mDice={md_noe2:.4f} "
          f"({100*sel.mean():.0f}% of patches); all sites: 0.2638")
    print(f"internal_val vs test gap per model is in outputs/tables/main_results.csv "
          f"(val_best vs test mIoU)")
    print(f"\ntest patches fully ignored: "
          f"{int(pd.read_csv(TAB/'split_summary.csv').set_index('split').loc['test_final','patches_fully_ignored'])}"
          f" / {len(test_names)}")


    print("\n=== check 3b: every stored metric reproduces from its confusion matrices ===")
    rows3 = []
    for run in sorted(RUNS.iterdir()):
        mt = run / "metrics_test.json"
        cf = run / "test_confusions.npz"
        if not (mt.exists() and cf.exists()):
            continue
        m = json.loads(mt.read_text())
        mats = np.load(cf)["mats"]
        mi, md = matrices_to_metrics(mats.sum(0))
        rows3.append({"run": run.name, "stored_miou": m["miou"], "recomputed_miou": mi,
                      "abs_diff": abs(m["miou"] - mi), "stored_mdice": m["mdice"], "recomputed_mdice": md,
                      "classes_in_mean": len(m["per_class_iou"])})
    df3 = pd.DataFrame(rows3)
    df3.to_csv(TAB / "metric_reproducibility.csv", index=False)
    print(df3.to_string(index=False))
    print(f"max |stored - recomputed| mIoU = {df3.abs_diff.max():.2e} over {len(df3)} runs")

    print("\n=== check 2b: re-ranking every full21 run on the 13 evaluable classes ===")
    few_mask = np.array([False] + [tr.loc[c, "cases_present"] >= 5 for c in range(1, 22)])
    rows4 = []
    for run in sorted(RUNS.iterdir()):
        cf = run / "test_confusions.npz"
        mt = run / "metrics_test.json"
        if not (cf.exists() and mt.exists()):
            continue
        m = json.loads(mt.read_text())
        if len(m["per_class_iou"]) < 10:      # 5-class runs have a different label set
            continue
        mats = np.load(cf)["mats"].sum(0)
        present = mats.sum(1) > 0
        mi_all, _ = matrices_to_metrics(mats, present)
        mi_few, md_few = matrices_to_metrics(mats, present & few_mask)
        rows4.append({"run": run.name, "miou_18_classes": mi_all, "miou_13_evaluable": mi_few,
                      "mdice_13_evaluable": md_few})
    df4 = pd.DataFrame(rows4).sort_values("miou_13_evaluable", ascending=False)
    df4.to_csv(TAB / "evaluable_class_ranking.csv", index=False)
    print(df4.to_string(index=False))


if __name__ == "__main__":
    main()
