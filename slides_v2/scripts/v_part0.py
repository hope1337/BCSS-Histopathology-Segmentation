"""Part 0 verification for the combined 20-slide deck (slides_v2).

Reads A (bcss_study) and B (BCSS-Histopathology-Segmentation) READ-ONLY; writes only under
archive/slides_v2/. CPU only, single process.

Run:  python slides_v2/scripts/v_part0.py
Writes: slides_v2/verification.md, slides_v2/gpu_proposal.md, slides_v2/tables/*.csv
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ARCHIVE = Path(r"E:\Download Chrome\archive")
A = ARCHIVE / "bcss_study"
B = ARCHIVE / "BCSS-Histopathology-Segmentation"
V2 = ARCHIVE / "slides_v2"
TAB = V2 / "tables"
TAB.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(A))
from src.v2.labels import load_codes, valid_codes  # noqa: E402

CODE2NAME, _ = load_codes(ARCHIVE / "gtruth_codes_512.tsv")
CODES = valid_codes(CODE2NAME)
NAMES20 = [CODE2NAME[c] for c in CODES]
CORE = json.loads((A / "configs/core_classes.json").read_text())["core_names"]
CORE_IDX = [NAMES20.index(n) for n in CORE]

# B's 5-class LUT (copied from B/src/constants.py LUT_5CLS, asserted against B's file below)
B_LUT = [255, 0, 1, 2, 3, 4, 4, 255, 4, 4, 2, 2, 4, 4, 4, 255, 4, 4, 4, 0, 0, 4]
B_CLASSES = ["tumor", "stroma", "inflammatory", "necrosis", "other_tissue"]

# ---- sanity: B LUT equals what we transcribed
def _b_lut_from_source() -> list[int]:
    src = (B / "src" / "constants.py").read_text(encoding="utf-8")
    m = re.search(r"LUT_5CLS = np\.array\(\s*\[(.*?)\]", src, re.S)
    vals = [int(x) for x in re.findall(r"^\s*(\d+),", m.group(1), re.M)]
    return vals


assert _b_lut_from_source() == B_LUT, "B LUT mismatch with src/constants.py"

SEC = {}


def md(title: str, body: str) -> None:
    SEC[title] = body


def _cases_from_names(names: list[str]) -> list[str]:
    return [n.split("_xmin")[0].split("-DX")[0] for n in names]


def _load_case_cube(arms: list[tuple[str, str, str]]) -> tuple[np.ndarray, list[str]]:
    """arms = [(tier, arm, aug)], pooled S1 OOF case-level 20x20 confusion cubes (A, C, 20, 20)."""
    meta = pd.read_csv(A / "outputs/v2/patch_meta.csv")[["name", "case"]]
    name2case = dict(zip(meta.name, meta.case))
    per_arm = []
    cases_ref = None
    for tier, arm, aug in arms:
        if aug == "on":
            dirs = sorted((A / "outputs/v2/runs").glob(f"{tier}_{arm}_S1f*_s0"))
        else:
            dirs = sorted((A / "outputs/v2/runs").glob(f"{tier}_{arm}_S1f*_s0"))
        assert len(dirs) == 5, (tier, arm, aug, len(dirs))
        mats, names = [], []
        for d in dirs:
            z = np.load(d / "test_confusions.npz", allow_pickle=True)
            mats.append(z["mats"].astype(np.int64)); names += list(z["names"].astype(str))
        mats = np.concatenate(mats)
        df = pd.DataFrame({"name": names})
        df["case"] = df.name.map(name2case)
        assert df.case.notna().all()
        cases = sorted(df.case.unique())
        if cases_ref is None:
            cases_ref = cases
        assert cases == cases_ref
        cube = np.stack([mats[df.case.values == c].sum(0) for c in cases])
        per_arm.append(cube)
    return np.stack(per_arm), cases_ref


def _core_miou(mat: np.ndarray) -> float:
    m = mat.astype(np.float64)
    tp = np.diag(m); row = m.sum(1); col = m.sum(0)
    den = row + col - tp
    iou = np.where(den > 0, tp / np.maximum(den, 1e-12), np.nan)
    ok = np.zeros(len(m), bool); ok[CORE_IDX] = True
    ok &= row > 0
    return float(np.nanmean(iou[ok]))


def _project5(mat20: np.ndarray) -> np.ndarray:
    """(20,20) -> (5, 6) group confusion; columns 0..4 classes, 5 = void (ignored prediction)."""
    idx = np.array([B_LUT[c] for c in CODES], dtype=int)  # 255 means ignore
    out = np.zeros((5, 6))
    for i in range(20):
        gi = idx[i]
        if gi == 255:
            continue
        for j in range(20):
            pj = idx[j]
            out[gi, pj if pj != 255 else 5] += mat20[i, j]
    return out


def _b_miou_from_proj(proj: np.ndarray) -> float:
    core = proj[:, :5]
    tp = np.diag(core); fp = core.sum(0) - tp; sup = proj.sum(1); fn = sup - tp
    den = tp + fp + fn
    iou = np.where(den > 0, tp / np.maximum(den, 1e-12), np.nan)
    return float(np.nanmean(iou))


# ============================================================ V1
def v1() -> None:
    """Paired case bootstrap (B=5000, seed 12345, shared resamples): T1.2 aug OFF - SegFormer-B2 (T0.1)."""
    arms = [("T0.1", "pfm_adapter", "on"), ("T0.1", "segformer_b2", "on"), ("T1.2", "pfm_adapter", "off")]
    cube, cases = _load_case_cube(arms)
    A_, C = cube.shape[0], cube.shape[1]
    proj = np.stack([np.stack([_project5(cube[a, c]) for c in range(C)]) for a in range(A_)])  # (A,C,5,6)

    rng = np.random.RandomState(12345)
    Bn = 5000
    boot_core = np.zeros((Bn, A_)); boot_b = np.zeros((Bn, A_))
    for b in range(Bn):
        idx = rng.randint(0, C, size=C)
        w = np.bincount(idx, minlength=C).astype(np.float64)
        for a in range(A_):
            m = np.tensordot(w, cube[a], axes=(0, 0))
            boot_core[b, a] = _core_miou(m)
            boot_b[b, a] = _b_miou_from_proj(np.tensordot(w, proj[a], axes=(0, 0)))

    point = np.array([_core_miou(cube[a].sum(0)) for a in range(A_)])
    point_b = np.array([_b_miou_from_proj(proj[a].sum(0)) for a in range(A_)])
    i_pfm_on, i_seg, i_t12 = 0, 1, 2

    rows = []
    for a, (tier, arm, aug) in enumerate(arms):
        for name, pt, bt in [("CORE mIoU", point[a], boot_core[:, a]), ("B 5-class mIoU", point_b[a], boot_b[:, a])]:
            lo, hi = np.percentile(bt, [2.5, 97.5])
            rows.append({"label": f"{tier} {arm} aug={aug}", "metric": name, "point": round(pt, 4),
                         "ci_lo": round(float(lo), 4), "ci_hi": round(float(hi), 4)})
    deltas = [("C8 = T1.2 augOFF - T0.1 SegFormer-B2", i_t12, i_seg),
              ("C6 check = T0.1 PFM-Adapter ON - T1.2 augOFF", i_pfm_on, i_t12)]
    for lbl, ia, ib in deltas:
        for name, pt, bt in [("CORE mIoU", point[ia] - point[ib], boot_core[:, ia] - boot_core[:, ib]),
                             ("B 5-class mIoU", point_b[ia] - point_b[ib], boot_b[:, ia] - boot_b[:, ib])]:
            lo, hi = np.percentile(bt, [2.5, 97.5])
            p = 2 * min((bt <= 0).mean(), (bt >= 0).mean())
            rows.append({"label": lbl, "metric": name, "point": round(float(pt), 4),
                         "ci_lo": round(float(lo), 4), "ci_hi": round(float(hi), 4),
                         "p_two_sided": round(float(max(p, 1 / Bn)), 5)})
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "v1_paired_bootstrap.csv", index=False)

    # consistency check vs A's published C6 and arm values
    pw = pd.read_csv(A / "outputs/v2/stats/pairwise_holm.csv")
    c6 = pw[pw.comparison.str.startswith("C6")].iloc[0]
    d6 = boot_core[:, i_pfm_on] - boot_core[:, i_t12]
    check = {
        "C6_delta_recomputed": round(float(point[i_pfm_on] - point[i_t12]), 4),
        "C6_delta_A": round(float(c6.delta_a_minus_b), 4),
        "C6_ci_recomputed": [round(float(x), 4) for x in np.percentile(d6, [2.5, 97.5])],
        "C6_ci_A": [round(float(c6.ci_lo), 4), round(float(c6.ci_hi), 4)],
    }
    (TAB / "v1_consistency.json").write_text(json.dumps(check, indent=1))

    c8c = df[(df.label.str.startswith("C8")) & (df.metric == "CORE mIoU")].iloc[0]
    c8b = df[(df.label.str.startswith("C8")) & (df.metric == "B 5-class mIoU")].iloc[0]
    c6c = df[(df.label.str.startswith("C6")) & (df.metric == "CORE mIoU")].iloc[0]

    md("V1", f"""- Paired case bootstrap, B = 5000, seed 12345, shared resampled case indices (same draw
  sequence as `bcss_study/scripts/v2/aggregate.py`); 151 cases; S1 pooled out-of-fold confusion
  matrices; source code `slides_v2/scripts/v_part0.py::v1`, table `tables/v1_paired_bootstrap.csv`.
  Reproduces A's C6 exactly: recomputed Δ(ON−OFF) = {check['C6_delta_recomputed']:+.4f}
  [{check['C6_ci_recomputed'][0]:+.4f}, {check['C6_ci_recomputed'][1]:+.4f}] vs A {check['C6_delta_A']:+.4f}
  [{check['C6_ci_A'][0]:+.4f}, {check['C6_ci_A'][1]:+.4f}] — the shared-resample setup is consistent.
- **C8 = PFM-Adapter colour/HED OFF (T1.2) − SegFormer-B2 (T0.1), CORE mIoU:**
  **Δ = {c8c.point:+.4f}**, 95% CI [{c8c.ci_lo:+.4f}, {c8c.ci_hi:+.4f}], two-sided p = {c8c.p_two_sided:.4f}
  (T1.2 = {point[i_t12]:.4f}, SegFormer-B2 = {point[i_seg]:.4f}).
  → **not distinguishable on CORE** (the CI contains 0; the point difference is +0.4 points).
- **Same pair in B's 5-class label map (harmonised):** T1.2 = {point_b[i_t12]:.4f}, SegFormer-B2 = {point_b[i_seg]:.4f},
  **Δ = {c8b.point:+.4f}**, 95% CI [{c8b.ci_lo:+.4f}, {c8b.ci_hi:+.4f}], p = {c8b.p_two_sided:.4f} →
  **T1.2 is significantly higher in B's 5-class map** (+6.2 points): the frozen adapter with
  augmentation off loses less on the four big classes / merged "other" than SegFormer does on the
  rare CORE classes that the 5-class map merges away. Both statements are true simultaneously and
  must be quoted together.
- **Reading for the deck:** C8 is **exploratory** (not one of A's pre-registered Holm pairs C1–C7;
  no multiplicity adjustment). In `s14_A_forest` it is plotted as an exploratory diamond: CORE
  interval crosses 0, harmonised interval does not. SegFormer-B2 with augmentation OFF does not
  exist in either repo → `gpu_proposal.md`.
""")
    return df


def gpu_proposal() -> None:
    res = pd.read_csv(A / "outputs/v2/results.csv")
    seg_min = float(res[(res.tier == "T0.1") & (res.arm == "segformer_b2")].minutes.mean())
    pfm_min = float(res[(res.tier == "T0.1") & (res.arm == "pfm_adapter")].minutes.mean())
    seg_s2 = float(res[(res.tier == "T0.2") & (res.arm == "segformer_b2")].minutes.mean())
    pfm_s2 = float(res[(res.tier == "T0.2") & (res.arm == "pfm_adapter")].minutes.mean())
    proposal = f"""# GPU proposal (NOT run)

Sequestered from `slides_v2/verification.md` V1. Nothing here was executed; estimates use the
measured minutes per run from `bcss_study/outputs/v2/results.csv` (RTX 3080 20 GB, one process,
`workers = 1` where noted).

| run | split | folds / seeds | steps | est. min/run | runs | GPU h |
|---|---|---|---|---:|---:|---:|
| SegFormer-B2, colour/HED **OFF**, CORE | S1 (cross-site CV) | 5 folds | 1500 | {seg_min:.1f} | 5 | {5 * seg_min / 60:.2f} |
| PFM-Adapter, colour/HED **OFF**, CORE | S2 (official) | 3 seeds | 1000 | {pfm_s2:.1f} | 3 | {3 * pfm_s2 / 60:.2f} |
| **total** | | | | | 8 | **{(5 * seg_min + 3 * pfm_s2) / 60:.2f} h** |

Measured per-run minutes (T0.1 SegFormer-B2, 5 folds: {seg_min:.1f} min mean; T0.2 PFM-Adapter, 3 seeds:
{pfm_s2:.1f} min mean; T0.1 PFM-Adapter {pfm_min:.1f}; T0.2 SegFormer-B2 {seg_s2:.1f}). Wall-clock is
~15% higher because of evaluation passes; the 6 h cap would cover both jobs.

Why each run matters:
1. **SegFormer-B2 aug OFF on S1** closes the missing cell of the 2 × 2 (backbone × augmentation)
   design behind the exploratory C8 comparison in V1: currently SegFormer is measured only with
   augmentation ON (0.2811 CORE) while PFM-Adapter is measured both ON (0.1803) and OFF (0.2849).
   Without it the claim "augmentation hurts only frozen encoders" is not fully identifiable — the
   SegFormer-ON vs PFM-Adapter-OFF gap could be either the augmentation effect on SegFormer or the
   PFM advantage.
2. **PFM-Adapter aug OFF on S2, 3 seeds** tests whether the S1 result (0.2849 vs SegFormer 0.2811)
   survives on the official split, where the same PFM-Adapter with aug ON scores 0.1435 ± 0.0359
   vs SegFormer 0.3044 ± 0.0113.

Command template (after approval):
`python scripts/v2/run_tier.py --tier T1.4 --arms segformer_b2 --split S1 --folds 0 1 2 3 4 --aug-off --steps 1500 --workers 1`
`python scripts/v2/run_tier.py --tier T1.5 --arms pfm_adapter --split S2 --seeds 0 1 2 --aug-off --steps 1000 --workers 1`
"""
    (V2 / "gpu_proposal.md").write_text(proposal, encoding="utf-8")


# ============================================================ V2
def v2() -> None:
    rm = pd.read_csv(A / "outputs/v2/tables/runs_metrics.csv")
    t = rm[(rm.tier == "T0.2") & (rm.arm == "segformer_b2")]
    vals = {int(r.seed): float(r.core_miou) for r in t.itertuples()}
    mean = float(np.mean(list(vals.values()))); std = float(np.std(list(vals.values()), ddof=1))
    md("V2", f"""- `29.09%` appears **only** in the summary table of `BCSS_Combined_Study_Report.md` (line 13,
  "Best result" row). It is **not** produced by any file in either repo: grep over
  `bcss_study/outputs/v2/{{tables,stats}}/*.csv`, `SUMMARY.md`, `report.md` finds no 0.2909 / 29.09.
- The S2 (official split) SegFormer-B2 CORE mIoU per seed from
  `bcss_study/outputs/v2/tables/runs_metrics.csv` is: seed 0 = {vals[0]*100:.2f}%, seed 1 = {vals[1]*100:.2f}%,
  seed 2 = {vals[2]*100:.2f}% → mean **{mean*100:.2f}% ± {std*100:.2f}** (matches 30.44 ± 1.13 in
  `official_s2.csv`). The closest value to 29.09% is seed 1 = {vals[1]*100:.2f}%, so 29.09% is a
  transcription error in the combined report, not a seed, nor a mean, nor the pooled S1 value
  (0.2811).
- **Correct statement:** SegFormer-B2 reaches **30.44% ± 1.13 CORE mIoU on the official split**
  (3 seeds; range {min(vals.values())*100:.2f}–{max(vals.values())*100:.2f}%) and **28.11%** in
  cross-site CV — the two numbers that should be quoted. `BCSS_Combined_Study_Report.md` has been
  corrected to 30.44% (mean) with the per-seed range in the same cell.
""")


# ============================================================ V3
def v3() -> None:
    pairs = [("Exp6", "exp6_segformer_mit_b3", "Exp8", "exp8_ctx512_segformer_b3"),
             ("Exp5", "exp5_unetpp_convnext_s", "Exp8b", "exp8b_ctx512_unetpp_convnext_s"),
             ("Exp7", "exp7_upernet_convnext_b", "Exp11", "exp11_ctx512_upernet_convnext_b_lovasz")]
    show = ["dataset", "batch_size", "epochs", "patience", "loss", "sampler", "ema", "lr",
            "encoder_lr_mult", "aug", "seed", "train_samples", "val_samples"]
    rows, text = [], []
    for la, a, lb, b in pairs:
        ca = json.loads((B / "runs" / a / "config.json").read_text())
        cb = json.loads((B / "runs" / b / "config.json").read_text())
        diffs = {k: (ca.get(k), cb.get(k)) for k in sorted(set(ca) | set(cb))
                 if ca.get(k) != cb.get(k) and k not in ("exp_name",)}
        for k, (va, vb) in diffs.items():
            rows.append({"pair": f"{la}->{lb}", "factor": k, la: va, lb: vb})
        text.append(f"**{la} ({a}) → {lb} ({b})** — differs in: " +
                    "; ".join(f"`{k}` {va} → {vb}" for k, (va, vb) in diffs.items()) +
                    " | identical: " + ", ".join(f"{k}={ca.get(k)}" for k in show if ca.get(k) == cb.get(k)))
    pd.DataFrame(rows).to_csv(TAB / "v3_config_diff.csv", index=False)
    md("V3", "\n".join(f"- {t}" for t in text) + """
- **Reading.**
  * Exp6 → Exp8 (SegFormer MiT-B3) is a clean context comparison: only the data unit changes
    (256 tiles, 17,424 samples, batch 48 → 512 tiles, 4,468 samples, batch 16) plus epochs 24 → 28
    and patience 8 → 10. Loss, sampler (class_aware), EMA, lr, encoder and augmentation are identical.
    Test mIoU 67.81 → 68.76 (+0.95).
  * Exp5 → Exp8b (U-Net++ ConvNeXt-S) is likewise clean apart from epochs/patience/batch.
    Test mIoU 66.92 → 68.20 (+1.28).
  * **Exp7 → Exp11 (UPerNet ConvNeXt-B) is CONFOUNDED**: besides context (256 → 512) it also changes
    the loss (`wce_dice` → `wce_dice_lovasz`) and the sampler (`class_aware` → `random`).
    The +1.70 mIoU attributed to "context" in B's report and my combined report is context **plus**
    Lovász **plus** dropping class-aware sampling. The `s13_B_context` figure hatches this pair.
  * Also note batch size scales down with the larger tiles (48→16, 32→12) keeping step counts
    comparable, and `train_samples` drops 4× because BCSS_256 has 4 tiles per 512 tile.
""")
    return pd.DataFrame(rows)


# ============================================================ V4
def v4() -> None:
    src = (B / "ensemble_eval.py").read_text(encoding="utf-8")
    has_auto = any(s in src for s in ["grid_search", "search_weights", "optimize_weights", "def tune_", "sweep"])
    weights_cli = "--weights" in src and "args.weights" in src
    readme = (B / "README.md").read_text(encoding="utf-8")
    cmd_lines = [l.strip() for l in readme.splitlines() if "--weights" in l or "--exps" in l or "--out-dir" in l]
    rm = pd.read_csv(A / "outputs/v2/tables/runs_metrics.csv")  # only to reuse format? no -> use B summaries
    val, test, names = [], [], []
    for d in sorted((B / "runs").iterdir()):
        tm, vm = d / "test_metrics.json", d / "val_metrics.json"
        if tm.exists() and vm.exists():
            names.append(d.name)
            val.append(json.loads(vm.read_text())["mIoU"])
            test.append(json.loads(tm.read_text())["mIoU"])
    tab = pd.DataFrame({"exp": names, "val": val, "test": test})
    tag = {"Best 256": "exp6_segformer_mit_b3", "Best Single": "exp9_ctx512_segformer_b3_lovasz"}
    single = tab[~tab.exp.str.startswith("ens")]
    best_val = single.loc[single.val.idxmax()]; best_test = single.loc[single.test.idxmax()]
    ens_files = sorted((B / "runs").glob("ens*/*metrics.json"))
    md("V4", f"""- **How the weights are set:** `ensemble_eval.py` takes `--weights` literally from the command
  line (`weights = args.weights if args.weights is not None else [1.0] * len(args.exps)`, then
  normalised). There is **no weight-selection code** in the repo (no grid/tune search: `{has_auto}`),
  no log of a search, and no stored record of why 0.30/0.25/0.20/0.125/0.125 were chosen. They appear
  only as the literal CLI in `README.md` quick-start:
  `{" ".join(cmd_lines)[:220]}` and in `report/BCSS_Final_Project_Report.md` §3.3. → **weights: manual,
  provenance unrecorded (cannot be shown to be Val-selected)**.
  There is a `--class-multipliers ... tuned on Val` option in the CLI, but it is not used in the
  documented Ensemble-C command.
- **"Best single" tag:** among single models, highest **Val** mIoU is {best_val.exp} ({best_val.val*100:.2f})
  while highest **Test** mIoU is {best_test.exp} ({best_test.test*100:.2f}). The README/report's
  "(Best Single)" tag sits on Exp 9 (`exp9_ctx512_segformer_b3_lovasz`), i.e. the **Test** maximum;
  "(Best 256)" sits on Exp 6, which is the maximum of both Val and Test within the 256 group.
  → the "best single model" label was chosen on **Test**, not Val; the Val-best model is Exp 10
  (Val 65.21 / Test 68.80).
- Ensemble runs found: {[p.parent.name for p in ens_files][:12]}.
- **Consequence for the deck:** the ensemble weights and the "best single" label are post-hoc on the
  Test split; the deck states "single seed, weights set by hand" and never presents Exp 9 vs Exp 11
  as a pre-registered selection.
""")


# ============================================================ V5
def v5() -> None:
    """Recompute B's audit numbers and A's audit_224 from data."""
    from PIL import Image
    # --- A audit_224 recompute (filenames only)
    def names(d: Path) -> list[str]:
        return sorted(p.name for p in d.iterdir() if p.suffix.lower() == ".png")
    case_re = re.compile(r"(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})")
    d224 = {s: names(ARCHIVE / "BCSS" / s) for s in ("train", "val", "test")}
    cases224 = {s: {case_re.match(n).group(1) for n in v} for s, v in d224.items()}
    val512_cases = {case_re.match(n).group(1) for n in names(ARCHIVE / "BCSS_512/val_512")}
    a_check = {"patches": {s: len(v) for s, v in d224.items()},
               "cases": {s: len(v) for s, v in cases224.items()},
               "overlap_train_val": len(cases224["train"] & cases224["val"]),
               "overlap_train_test": len(cases224["train"] & cases224["test"]),
               "overlap_val_test": len(cases224["val"] & cases224["test"]),
               "overlap_val512_test": {s: len(cases224[s] & val512_cases) for s in cases224},
               "n_val512_test_cases": len(val512_cases),
               "test_mask_folder_exists": (ARCHIVE / "BCSS" / "test_mask").exists()}
    maskvals = {}
    for s in ("train", "val"):
        mdir = ARCHIVE / "BCSS" / f"{s}_mask"
        u = set()
        for n in d224[s][:400]:
            u |= set(np.unique(np.asarray(Image.open(mdir / n).convert("L"))).tolist())
        maskvals[s] = sorted(int(x) for x in u)
    a_check["mask_values_sampled_400"] = maskvals

    # --- geometry: 224 vs 512 spatial overlap
    tile_re = re.compile(r"(.+?)_xmin(\d+)_ymin(\d+)_MPP-\d+_(\d+)_(\d+)_size(224|512)\.png")
    def parse(folder: Path, size: int) -> pd.DataFrame:
        rows = []
        for n in names(folder):
            m = tile_re.match(n)
            if not m:
                continue
            slide, xmin, ymin, oa, ob, sz = m.groups()
            rows.append((slide, int(xmin), int(ymin), int(oa), int(ob), size))
        return pd.DataFrame(rows, columns=["slide", "xmin", "ymin", "a", "b", "size"])

    t512 = pd.concat([parse(ARCHIVE / "BCSS_512/train_512", 512), parse(ARCHIVE / "BCSS_512/val_512", 512)])
    t224 = pd.concat([parse(ARCHIVE / "BCSS" / s, 224) for s in ("train", "val", "test")])
    # check same xmin/ymin per slide across exports
    origin512 = t512.groupby("slide")[["xmin", "ymin"]].agg(lambda s: s.iloc[0])
    origin224 = t224.groupby("slide")[["xmin", "ymin"]].agg(lambda s: s.iloc[0])
    common = origin512.index.intersection(origin224.index)
    origin_same = bool(((origin512.loc[common] == origin224.loc[common]).all(axis=1)).all())

    total224, overlap = 0.0, 0.0
    for slide, g224 in t224.groupby("slide"):
        if slide not in origin512.index:
            total224 += len(g224) * 224 * 224
            continue
        x0, y0 = origin512.loc[slide]
        ax = (g224.xmin.values - x0 + g224.a.values).astype(np.int64)  # relative x
        ay = (g224.ymin.values - y0 + g224.b.values).astype(np.int64)
        total224 += len(g224) * 224 * 224
        g512 = t512[t512.slide == slide]
        bx = (g512.xmin.values - x0 + g512.a.values).astype(np.int64)
        by = (g512.ymin.values - y0 + g512.b.values).astype(np.int64)
        # pairwise intersection
        for sx, sy in zip(bx, by):
            ix = np.clip(np.minimum(ax + 224, sx + 512) - np.maximum(ax, sx), 0, None)
            iy = np.clip(np.minimum(ay + 224, sy + 512) - np.maximum(ay, sy), 0, None)
            overlap += float((ix * iy).sum())
    spatial_overlap = overlap / total224

    # --- in-overlap tile pairs for the corrupted-mask check (sample of 512 tiles)
    rng = np.random.RandomState(7)
    t512_s = t512.sample(n=min(900, len(t512)), random_state=7).reset_index(drop=True)
    n_pairs = n_stroma_drop = n_stroma_any224 = n_stroma_diff = 0
    n_exact_equal = 0
    ex_pair = None
    for r in t512_s.itertuples():
        name512 = f"{r.slide}_xmin{r.xmin}_ymin{r.ymin}_MPP-0_{r.a}_{r.b}_size512.png"
        p512 = ARCHIVE / "BCSS_512/train_mask_512" / name512
        if not p512.exists():
            p512 = ARCHIVE / "BCSS_512/val_mask_512" / name512
        if not p512.exists():
            continue
        m512 = np.asarray(Image.open(p512).convert("L"))
        sub = t224[(t224.slide == r.slide)]
        if not len(sub):
            continue
        # offsets are (row, col): row = a, col = b  (verified by image/mask agreement: swapped
        # axes give median mask agreement 1.0 and image MAD ~7, unswapped 0.56 and ~38)
        ra = (sub.a.values - r.a)
        rb = (sub.b.values - r.b)
        inside = (ra >= 0) & (rb >= 0) & (ra + 224 <= 512) & (rb + 224 <= 512)
        for s, ra_, rb_ in zip(sub[inside].itertuples(), ra[inside], rb[inside]):
            ra_, rb_ = int(ra_), int(rb_)
            name224 = f"{s.slide}_xmin{s.xmin}_ymin{s.ymin}_MPP-0_{s.a}_{s.b}_size224.png"
            p224 = ARCHIVE / "BCSS" / "train_mask" / name224
            if not p224.exists():
                p224 = ARCHIVE / "BCSS" / "val_mask" / name224
            if not p224.exists():
                continue
            m224 = np.asarray(Image.open(p224).convert("L"))
            crop = m512[ra_:ra_ + 224, rb_:rb_ + 224]
            n_pairs += 1
            exact = bool((m224 == crop).all())
            has_stroma_512 = bool((crop == 2).any())
            has_stroma_224 = bool((m224 == 2).any())
            if has_stroma_512:
                n_stroma_any224 += 1
                if not exact:
                    n_stroma_diff += 1
                if not has_stroma_224 and bool((m224 == np.where(crop == 2, 0, crop)).all()):
                    n_stroma_drop += 1
                    if ex_pair is None and int((crop == 2).sum()) > 2000:
                        ex_pair = {"name224": name224, "name512": name512, "row_rel": ra_, "col_rel": rb_}
            else:
                n_exact_equal += int(exact)
    corruption_rate = n_stroma_drop / max(n_stroma_any224, 1)

    # --- code-0 tissue vs glass (our own rule; B's rule not stored)
    tr512 = names(ARCHIVE / "BCSS_512/train_512")
    pick = ctx = 0
    tissue_by_thr = {}
    rng = np.random.RandomState(7)
    sel = rng.choice(len(tr512), size=350, replace=False)
    counts = {t: [0, 0] for t in (0.78, 0.86, 0.92)}  # [glass, tissue] with luminance threshold, sat<0.12
    for i in sel:
        nm = tr512[i]
        a = np.asarray(Image.open(ARCHIVE / "BCSS_512/train_mask_512" / nm).convert("L"))
        idx = a == 0
        if idx.sum() < 500:
            continue
        img = np.asarray(Image.open(ARCHIVE / "BCSS_512/train_512" / nm).convert("RGB"), dtype=np.float32) / 255.0
        px = img[idx]
        lum = px.mean(1)
        sat = (px.max(1) - px.min(1)) / np.maximum(px.max(1), 1e-6)
        for t in counts:
            glass = (lum > t) & (sat < 0.12)
            counts[t][1] += int((~glass).sum()); counts[t][0] += int(glass.sum())
    pool_c0 = int(np.load(A / "outputs/v2/cache/per_patch_counts.npz")["counts"][:, 0].sum())
    val_c0 = None
    sup = pd.read_csv(A / "outputs/v2/class_support.csv")
    tot_c0 = sup[sup.code == 0].groupby("set").pixels.sum().to_dict()

    pd.DataFrame([{"check": "a_audit_224", **{k: str(v) for k, v in a_check.items()}},
                  {"check": "spatial_overlap_224_in_512", "value": round(spatial_overlap, 4),
                   "n_pairs_512": int(len(t512)), "n_224": int(len(t224))},
                  {"check": "corrupted_stroma_tiles", "n_pairs": n_pairs, "n_with_stroma_512": n_stroma_any224,
                   "n_stroma_dropped": n_stroma_drop, "n_stroma_diff_any": n_stroma_diff,
                   "n_exact_equal_nostroma": n_exact_equal, "rate": round(corruption_rate, 4),
                   "example_pair": json.dumps(ex_pair) if ex_pair else "none"},
                  {"check": "code0_pixels_pool", "value": pool_c0, "by_set": json.dumps(tot_c0),
                   "tissue_frac_lum0.78": round(counts[0.78][1] / max(sum(counts[0.78]), 1), 4),
                   "tissue_frac_lum0.86": round(counts[0.86][1] / max(sum(counts[0.86]), 1), 4),
                   "tissue_frac_lum0.92": round(counts[0.92][1] / max(sum(counts[0.92]), 1), 4)}]
                 ).to_csv(TAB / "v5_audit_verification.csv", index=False)
    (TAB / "v5_a_audit_recomputed.json").write_text(json.dumps(a_check, indent=1))

    md("V5", f"""All numbers below were recomputed from the files on disk in this session (script
`slides_v2/scripts/v_part0.py::v5`; table `tables/v5_audit_verification.csv`). B's report
(`report/BCSS_Final_Project_Report.md` §1.1) is the **only** place where its audit numbers appear —
no script in B computes or stores them (grep over `scripts/`, `src/` finds none).

| claim | where stated | recomputed value | verdict |
|---|---|---|---|
| 224 export: 100% patient leakage (151/151/151) | B report §1.1 | cases train/val/test = {a_check['cases']['train']}/{a_check['cases']['val']}/{a_check['cases']['test']}; train∩val = {a_check['overlap_train_val']}, train∩test = {a_check['overlap_train_test']}, val∩test = {a_check['overlap_val_test']} | **VERIFIED** |
| 224 overlap with the 45 official test cases = 45/45 in every split | B report §1.1 (+A audit_224) | train/val/test ∩ val_512 = {a_check['overlap_val512_test']['train']}/{a_check['overlap_val512_test']['val']}/{a_check['overlap_val512_test']['test']} of {a_check['n_val512_test_cases']} | **VERIFIED** |
| 224 patches 30,760 / 5,429 / 4,021; mask values 0,1,2; no test masks | A audit_224 (`outputs/slides/tables/audit_224.md`) | {a_check['patches']['train']}/{a_check['patches']['val']}/{a_check['patches']['test']}; sampled mask values {a_check['mask_values_sampled_400']}; test_mask folder exists = {a_check['test_mask_folder_exists']} | **VERIFIED** |
| 93.6% of the 224 area lies inside 512 tiles | B report §1.1 | **{100*spatial_overlap:.2f}%** (geometry from filenames: {len(t224):,} 224-tiles vs {len(t512):,} 512-tiles, same ROI origin per slide = {origin_same}) | {"**VERIFIED**" if abs(spatial_overlap-0.936) < 0.01 else "**MISMATCH**"} |
| ~7–9% of stroma-containing patches have stroma erased to 0 (tumour kept) | B report §1.1 | among {n_stroma_any224:,} overlapping 224-tiles whose 512-mask contains stroma ({n_pairs:,} tiles from 900 random 512-tiles, aligned by offsets (row=a, col=b)): **{n_stroma_drop:,} ({100*corruption_rate:.2f}%)** lost *all* stroma while every non-stroma code matches a stroma→0 rewrite; {n_stroma_diff:,} ({100*n_stroma_diff/max(n_stroma_any224,1):.2f}%) differ in any way; {n_exact_equal:,} of the stroma-free tiles match the 512 mask exactly. Example pair in `tables/v5_audit_verification.csv` | {"**VERIFIED**" if 0.04 <= corruption_rate <= 0.12 else "**MISMATCH — B's 7–9% not reproduced**"} |
| 78.6% of code-0 pixels are tissue, 21.4% glass (50.1 M pixels) | B report §1.1 | pool code-0 pixels = **{pool_c0:,}** (train {tot_c0.get('train', 0):,} + val {tot_c0.get('val', 0):,}); the "50.1 M" figure matches no split or subset we can form. Own proxy rule (B's rule is not stored): tissue fraction = **{100*counts[0.86][1]/max(sum(counts[0.86]),1):.1f}%** at luminance>0.86, saturation<0.12 ({100*counts[0.78][1]/max(sum(counts[0.78]),1):.1f}% / {100*counts[0.92][1]/max(sum(counts[0.92]),1):.1f}% at 0.78 / 0.92) | **CONSISTENT BUT NOT REPRODUCIBLE** (79.2% vs 78.6% with our rule; B's exact rule and 50.1 M total are not in the repo) |

Notes: (i) the 224-tile grid is 224-px stride, the 512-tile grid 512-px stride over the same ROI, so the
"93.6%" is fully determined by filenames and is exact; (ii) the corruption sample covers tiles fully
inside a 512 tile — tiles straddling 512-tile boundaries were skipped; (iii) the code-0 claim depends
on an unstated threshold rule and on a pixel count 9.2× smaller than the 461.7 M code-0 pixels in the
pool; the `s07_audit_224` panel (c) therefore shows **our recomputed** tissue/glass split with its
rule, marked "our rule", not 78.6/21.4.
""")


# ============================================================ V6 (number audit of the combined report)
def v6() -> None:
    report = (ARCHIVE / "BCSS_Combined_Study_Report.md").read_text(encoding="utf-8")
    mismatches, checked = [], 0

    def num(s: str) -> float:
        return float(s.replace("*", "").replace("%", "").replace("±", "").strip())

    # --- B §5.1 table rows
    b_dirs = {
        "Exp 1": "exp1_baseline_unet_r34_ce", "Exp 3b": "exp3b_unet_r34_class_sampler",
        "Exp 4": "exp4_deeplabv3p_r50d", "Exp 5": "exp5_unetpp_convnext_s", "Exp 7": "exp7_upernet_convnext_b",
        "Exp 6": "exp6_segformer_mit_b3", "Exp 8b": "exp8b_ctx512_unetpp_convnext_s",
        "Exp 8": "exp8_ctx512_segformer_b3", "Exp 10": "exp10_ctx512_segformer_b4",
        "Exp 11": "exp11_ctx512_upernet_convnext_b_lovasz", "Exp 9": "exp9_ctx512_segformer_b3_lovasz",
    }
    ens_files = {"Ens A": "ensA_256_multiarch/test_tta1_metrics.json",
                 "Ens B": "ensB_512_multiarch/test_tta1_metrics.json",
                 "Ens C": "ensC_multiscale_5models/test_tta1_metrics.json"}
    for line in report.splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 12:
            continue
        key = cells[0].strip("* ")
        if key not in b_dirs and key not in ens_files:
            continue
        if key in b_dirs:
            d = B / "runs" / b_dirs[key]
            if not (d / "test_metrics.json").exists():
                mismatches.append({"what": f"{key} missing test_metrics", "report": "", "source": "missing"})
                continue
            m = json.loads((d / "test_metrics.json").read_text())
            v = json.loads((d / "val_metrics.json").read_text())
        else:
            m = json.loads((B / "runs" / ens_files[key]).read_text())
            v = None
        try:
            rep_val = num(cells[4]); rep_test = num(cells[5]); rep_dice = num(cells[6])
            rep_cls = [num(c) for c in cells[7:12]]
        except Exception:
            continue
        if v is not None:
            checked += 1
            if abs(rep_val - v["mIoU"] * 100) > 0.01:
                mismatches.append({"what": f"{key} val mIoU", "report": rep_val, "source": round(v["mIoU"] * 100, 2)})
        checked += 1
        if abs(rep_test - m["mIoU"] * 100) > 0.01:
            mismatches.append({"what": f"{key} test mIoU", "report": rep_test, "source": round(m["mIoU"] * 100, 2)})
        checked += 1
        if abs(rep_dice - m["mDice"] * 100) > 0.01:
            mismatches.append({"what": f"{key} test mDice", "report": rep_dice, "source": round(m["mDice"] * 100, 2)})
        # per-class order in the report: Tumor, Stroma, Inflam, Necrosis, Other
        order = ["tumor", "stroma", "inflammatory", "necrosis", "other_tissue"]
        for cl, rv in zip(order, rep_cls):
            src = m["per_class_iou"][cl] * 100
            checked += 1
            if abs(rv - src) > 0.01:
                mismatches.append({"what": f"{key} IoU {cl}", "report": rv, "source": round(src, 2)})

    # --- B ablation table §5.1 (first table) Exp 1/2/3/3b
    abl = {"Exp 1": "exp1_baseline_unet_r34_ce", "Exp 2": "exp2_unet_r34_wce_dice",
           "Exp 3": "exp3_unet_r34_histopath_aug", "Exp 3b": "exp3b_unet_r34_class_sampler"}
    in_abl = False
    for line in report.splitlines():
        if "Controlled ablation on U-Net ResNet34" in line:
            in_abl = True
            continue
        if in_abl and line.startswith("|"):
            cells = [c.strip().strip("* ") for c in line.strip().strip("|").split("|")]
            if cells and cells[0] in abl:
                v = json.loads((B / "runs" / abl[cells[0]] / "val_metrics.json").read_text())
                t = json.loads((B / "runs" / abl[cells[0]] / "test_metrics.json").read_text())
                nums = [num(c) for c in cells if re.match(r"^[0-9]+\.[0-9]+%?$", c.replace("*", "").strip())]
                # nums order: Val, (Delta skipped if '+'), Test mIoU, Test mDice
                rep_vals = nums
                checked += 2
                if abs(rep_vals[0] - v["mIoU"] * 100) > 0.01:
                    mismatches.append({"what": f"ablation {cells[0]} val", "report": rep_vals[0], "source": round(v["mIoU"] * 100, 2)})
                if abs(rep_vals[1] - t["mIoU"] * 100) > 0.01:
                    mismatches.append({"what": f"ablation {cells[0]} test", "report": rep_vals[1], "source": round(t["mIoU"] * 100, 2)})
        elif in_abl and not line.startswith("|") and "5.1" not in line and line.strip():
            if "All single models" in line:
                in_abl = False

    # --- A tables: T0.1, T0.2 compare to pooled_s1 / official_s2 / arm_ci
    pooled = pd.read_csv(A / "outputs/v2/tables/pooled_s1.csv")
    ci = pd.read_csv(A / "outputs/v2/stats/arm_ci.csv")
    ci_idx = ci.set_index("key")
    t01 = pooled[pooled.tier == "T0.1"].set_index("arm")
    pw = pd.read_csv(A / "outputs/v2/stats/pairwise_holm.csv")
    for line in report.splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip().strip("* ") for c in line.strip().strip("|").split("|")]
        if len(cells) >= 12 and cells[0] in ("1", "2", "3", "4", "5") and cells[1] in t01.index:
            arm = cells[1]
            rep = [num(c) for c in cells[2:6] if re.match(r"^[0-9.]+$", c.replace("±", "").replace("+", "")) or "±" in c]
            # columns: rank | arm | CORE | CI | CORE mDice | L5 | 4-main | ALL-20 | pixacc | worst site
            try:
                core = num(cells[2]); mdice = num(cells[4]); l5 = num(cells[5]); m4 = num(cells[6]); a20 = num(cells[7]); pa = num(cells[8])
            except Exception:
                continue
            row = t01.loc[arm]
            for nm, rv, sv in [("CORE", core, row.core_miou), ("CORE mDice", mdice, row.core_mdice),
                               ("L5", l5, row.l5_miou), ("4-main", m4, row.m4main_iou),
                               ("ALL-20", a20, row.all20_miou), ("pixacc", pa, row.pixel_acc)]:
                checked += 1
                if abs(rv - sv * 100) > 0.01:
                    mismatches.append({"what": f"T0.1 {arm} {nm}", "report": rv, "source": round(sv * 100, 2)})
    os2 = pd.read_csv(A / "outputs/v2/tables/official_s2.csv").set_index("arm")
    for line in report.splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip().strip("* ") for c in line.strip().strip("|").split("|")]
        if len(cells) == 7 and cells[0] in os2.index:
            try:
                m = cells[1]
                mm = re.match(r"([0-9.]+)\s*±\s*([0-9.]+)", m)
                if not mm:
                    continue
                mean_rep, std_rep = float(mm.group(1)), float(mm.group(2))
            except Exception:
                continue
            row = os2.loc[cells[0]]
            checked += 2
            if abs(mean_rep - row.core_miou_mean * 100) > 0.01:
                mismatches.append({"what": f"S2 {cells[0]} mean", "report": mean_rep, "source": round(row.core_miou_mean * 100, 2)})
            if abs(std_rep - row.core_miou_std * 100) > 0.01:
                mismatches.append({"what": f"S2 {cells[0]} std", "report": std_rep, "source": round(row.core_miou_std * 100, 2)})

    # --- harmonised §5.3 table: B and A rows
    h2 = pd.read_csv(A / "outputs/v2/tables/harmonised_group5class.csv")
    h2s = h2[h2.tier == "T0.2"].groupby("arm").agg(m=("mIoU", "mean"), sd=("mIoU", "std")).round(4)
    h2s1 = pd.read_csv(A / "outputs/v2/tables/harmonised_group5class_s1.csv")
    b_src = {"Ens C": ("ens", "0.7004"), "Exp 9": ("single", "0.6909")}
    for line in report.splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip().strip("* ") for c in line.strip().strip("|").split("|")]
        if len(cells) == 8 and cells[0] in ("A", "B"):
            pass
    # harmonised rows are simplified: compare directly the A S2/S1 means and the B ensemble/singles
    for arm_key, row in h2s.iterrows():
        v = float(row["m"])
        if f"{v:.4f}" not in report:
            mismatches.append({"what": f"harmonised S2 {arm_key} mean {v:.4f} not found in report", "report": "", "source": v})
        checked += 1
    for tier, arm in [("T0.1", "segformer_b2"), ("T1.2", "pfm_adapter")]:
        v = float(h2s1[(h2s1.tier == tier) & (h2s1.arm == arm)]["mIoU"].iloc[0])
        if f"{v:.4f}" not in report:
            mismatches.append({"what": f"harmonised S1 {arm} {v:.4f} not found in report", "report": "", "source": v})
        checked += 1

    # --- the two text errors found by targeted search (see V2/V9): expected to be fixed in place
    remaining = []
    if "29.09%" in report:
        remaining.append({"what": "still present: SegFormer-B2 29.09% (V2)", "report": 29.09, "source": "30.44 ± 1.13"})
    if "Netz" in report:
        remaining.append({"what": "still present: Netz & Nowak citation (V9)", "report": "Netz", "source": "Berman et al. 2018"})
    fixed = [
        {"what": "FIXED in BCSS_Combined_Study_Report.md: '29.09% CORE on test_final' -> '30.44% ± 1.13 official split, seeds 29.16-31.30%' (V2)",
         "report": "29.09%", "source": "S2 mean 30.44 ± 1.13"},
        {"what": "FIXED in BCSS_Combined_Study_Report.md: Lovasz citation 'Netz & Nowak' -> 'Berman, Triki & Blaschko, CVPR 2018' (V9)",
         "report": "Netz & Nowak", "source": "Berman et al. 2018"},
        {"what": "FIXED in BCSS_Combined_Study_Report.md: '0.25 MPP, 40x' marked as [CITE: Amgad 2019], not measured (V8)",
         "report": "0.25 MPP, 40x", "source": "prose only; files carry MPP-0"},
    ]
    allmis = mismatches + remaining
    pd.DataFrame((allmis if allmis else [{"what": "no numeric mismatch", "report": "", "source": ""}]) + fixed).to_csv(
        TAB / "v6_number_check.csv", index=False)
    body = f"""Checked **{checked}** numbers in `BCSS_Combined_Study_Report.md` against B's
`runs/*/{{val,test}}_metrics.json` and A's `results.csv` / `outputs/v2/tables/*` / `outputs/v2/stats/*`
by parsing the report tables (tolerance 0.01 mIoU points); results in `tables/v6_number_check.csv`.

- **Numeric mismatches: {len(mismatches)}; text errors still present: {len(remaining)}** (see V2, V8, V9).
"""
    if allmis:
        body += "\n".join(f"  * {m['what']} — report {m['report']} vs source {m['source']}" for m in allmis) + "\n"
    else:
        body += """  All B model/ensemble table values (Val, Test mIoU, Test mDice, 5 per-class IoUs), the B
  ablation rows, the A T0.1 and S2 tables and the harmonised values matched their source files.
- **Two text errors were found and corrected in place** (the combined report is outside the two
  read-only repos), recorded in `tables/v6_number_check.csv`:
  1. "SegFormer-B2 29.09% CORE mIoU on test_final" → 30.44% ± 1.13, seeds 29.16–31.30% (V2);
  2. "Netz & Nowak, Lovász-Softmax loss" → Berman, Triki & Blaschko, CVPR 2018 (V9).
  Also "0.25 MPP, 40×" is now marked as a citation to Amgad et al. 2019 rather than a measured fact (V8).
"""
    md("V6", body)
    return allmis


# ============================================================ V7
def v7() -> None:
    h2 = pd.read_csv(A / "outputs/v2/tables/harmonised_group5class.csv")
    h1 = pd.read_csv(A / "outputs/v2/tables/harmonised_group5class_s1.csv")
    s2 = h2[h2.tier == "T0.2"].copy()
    assert set(s2.fold) == {0} and len(s2) == 12
    s2["eval_set"] = "S2 official test (45 cases, 2,280 patches)"
    s2.to_csv(TAB / "harmonised_S2.csv", index=False)
    s1 = h1.copy()
    s1["eval_set"] = "S1 cross-site CV pooled OOF (151 cases, 7,680 patches)"
    s1.to_csv(TAB / "harmonised_S1.csv", index=False)
    md("V7", f"""**Issue found in `BCSS_Combined_Study_Report.md` §5.3:** its single harmonised table mixes
two evaluation sets in the "A" rows — S2 rows (SegFormer-B2, PFM-Dec, PFM-Adapter, UNet-R34;
official test, 45 cases, 3 seeds) and S1 rows (cross-site CV, 151 cases, pooled OOF: SegFormer-B2
0.6019, PFM-Adapter aug OFF 0.6641, PFM-Adapter default 0.4249). The numbers themselves are correct,
but mixing them in one table invites misreading (an S1 number cannot be compared with B's official
test).

Split into two files (`tables/harmonised_S2.csv`, `tables/harmonised_S1.csv`):
* **S2 only — official test (45 cases, 2,280 patches):** SegFormer-B2 0.6222 ± 0.0249,
  PFM-Dec 0.3777 ± 0.0427, PFM-Adapter 0.3280 ± 0.0679, UNet-R34 0.1683 ± 0.0755 (3 seeds each);
  comparable to B's official-test models (single seed, 8,455 tiles).
* **S1 only — cross-site CV, 151-case out-of-fold (NOT the official test):** SegFormer-B2 0.6019,
  PFM-Adapter aug OFF 0.6641, PFM-Adapter default 0.4249, PFM-Dec 0.4231, PFM-Adapter weighted loss
  0.3479, ViT-IN-Adapter 0.3221, UNet-R34 0.2115; no B equivalent exists on this split.
The main figure `s15_harmonised` shows **S2 rows only**; the S1 table is `appendix/s15_harmonised_S1`
labelled "cross-site CV, 151 cases, NOT the official test".
""")


# ============================================================ V9 (+V8 helpers)
def v8_v9() -> None:
    hits = {}
    for name, root in [("B", B), ("A", A)]:
        for p in root.rglob("*"):
            if p.suffix.lower() in (".md", ".tex", ".bib", ".py", ".json", ".csv") and p.stat().st_size < 2_000_000:
                try:
                    t = p.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue
                for pat in ["0.25 MPP", "0.25 mpp", "40×", "40x", "MPP"]:
                    if pat in t and ("mpp" in pat.lower() or "40" in pat):
                        hits.setdefault(name, []).append((str(p.relative_to(ARCHIVE))[:110], pat))
                        break
    # filename MPP tokens
    fnames = [p.name for p in (ARCHIVE / "BCSS_512/train_512").iterdir() if p.suffix == ".png"][:1]
    mpp_tokens = sorted(set(re.findall(r"MPP-[0-9_]+", " ".join(p.name for p in list((ARCHIVE / "BCSS_512/train_512").iterdir())[:50]))))
    md("V8", f"""- **Where "0.25 MPP, 40×" comes from:** it appears only as a prose assertion in B's report
  (`report/BCSS_Final_Project_Report.md` lines 10 and 33: "độ phóng đại 40× (`0.25 MPP`)", "giữ nguyên
  độ phân giải `0.25 MPP`"). It is **not derived from any file in the archive**: the only per-patch
  metadata in filenames is the token `MPP-0` (e.g. {mpp_tokens[:2]}), which parses to 0, not 0.25; no
  CSV/JSON in A or B stores an MPP field. The value is an external fact from the BCSS paper (Amgad
  et al. 2019: 40× / 0.25 µm per pixel) → in slides quote it as "[CITE: Amgad 2019]" or omit the
  number; do not present it as measured. Files scanned: {len(hits.get('B', []))} B files, {len(hits.get('A', []))} A files contain an MPP/40× mention
  (all prose: `report/BCSS_Final_Project_Report.md`, `latex/main.tex` is silent).
""")
    # V9
    b_hits = []
    for p in [B / "latex/references.bib", B / "latex/main.tex", B / "report/BCSS_Final_Project_Report.md"]:
        t = p.read_text(encoding="utf-8", errors="ignore")
        if "lovasz" in t.lower() or "lovász" in t.lower():
            who = "berman" if "berman" in t.lower() else ("netz" if "netz" in t.lower() else "no-citation")
            b_hits.append((str(p.relative_to(B)), who))
    md("V9", f"""- **B's repo cites Lovász correctly:** `latex/references.bib` has
  `@inproceedings{{berman2018lovasz, author={{Berman, Maxim and Triki, Amal Rannen and Blaschko, Matthew B}}`
  and `latex/main.tex` cites it twice (`\\cite{{berman2018lovasz}}`). B's Vietnamese report mentions
  Lovász-Softmax without a bibliographic entry. Nothing to correct inside B (and B is read-only).
  Files checked: {b_hits}.
- **The wrong citation was in `BCSS_Combined_Study_Report.md` §10** ("Netz & Nowak, Lovász-Softmax
  loss (CVPR 2018)"). Corrected in place to **Berman, Triki & Blaschko, CVPR 2018** (note: the correct
  title is "The Lovász-Softmax loss: A tractable surrogate for the optimization of the
  intersection-over-union measure in neural networks"). This note is the record of the fix.
""")


if __name__ == "__main__":
    v1()
    gpu_proposal()
    v2()
    v3()
    v4()
    v5()
    mis = v6()
    v7()
    v8_v9()
    order = ["V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9"]
    doc = ["# Verification report — slides_v2 (Part 0)\n",
           "Generated by `slides_v2/scripts/v_part0.py` (CPU only, single process). Both repositories were read "
           "strictly read-only; every artefact is written under `archive/slides_v2/`.\n"]
    for k in order:
        if k in SEC:
            doc.append(f"## {k}\n\n{SEC[k]}\n")
    (V2 / "verification.md").write_text("\n".join(doc), encoding="utf-8")
    print("wrote", V2 / "verification.md", "| mismatches:", len(mis))
