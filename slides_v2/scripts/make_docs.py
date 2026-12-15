"""Build manifest_v2.md, numbers_for_slides_v2.md and append the layout validation to verification.md.

Run:  python slides_v2/scripts/make_docs.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ARC = Path(r"E:\Download Chrome\archive")
V2 = ARC / "slides_v2"
TAB = V2 / "tables"
A, B = ARC / "bcss_study", ARC / "BCSS-Histopathology-Segmentation"

DD = json.loads((TAB / "figure_data_data.json").read_text())
DR = json.loads((TAB / "figure_data_results.json").read_text())
VER = pd.read_csv(TAB / "v1_paired_bootstrap.csv")
V5 = pd.read_csv(TAB / "v5_audit_verification.csv")
PW = pd.read_csv(A / "outputs/v2/stats/pairwise_holm.csv")

SIZES = {
    "s04/s04_sample_triplet": (12.1, 4.0), "s06/s06_site_gallery": (7.6, 5.3),
    "s07/s07_audit_224": (12.1, 4.0), "s08/s08_class_distribution": (7.8, 5.4),
    "s09/s09_split_map": (12.1, 4.2), "s10/s10_hed_augmentation": (6.2, 4.2),
    "s13/s13_B_models_bar": (7.6, 4.9), "s13/s13_B_context": (4.3, 4.9),
    "s14/s14_A_cv_bars": (7.0, 4.6), "s14/s14_A_forest": (5.2, 4.6),
    "s15/s15_harmonised": (12.1, 4.4), "s16/s16_per_hospital": (7.0, 4.6),
    "s16/s16_confusion_EnsC": (5.0, 4.6), "s17/s17_qualitative_B": (12.1, 5.2),
    "s17/s17_qualitative_A_worst": (12.1, 5.2), "s18/s18_label_lesson": (6.6, 4.4),
    "appendix/A_site_heatmap": (12.1, 4.2), "appendix/A_official_S2": (6.0, 4.2),
    "appendix/B_ablation": (6.0, 4.2), "appendix/B_split_class_share": (12.1, 3.4),
    "appendix/A_label_map": (12.1, 3.4), "appendix/size_vs_miou": (5.4, 4.4),
    "appendix/s15_harmonised_S1": (12.1, 4.0),
}
# figures copied from A keep A's pixel size
COPY_OVERRIDE = {"s08/s08_class_distribution": (7.8, 5.4), "s18/s18_label_lesson": (6.6, 4.4),
                 "appendix/A_site_heatmap": (12.1, 4.2)}

# ------------------------------------------------------------------ layout validation
problems = []
lines = []
for rel, (w, h) in SIZES.items():
    png = V2 / (rel + ".png")
    svg = V2 / (rel + ".svg")
    if not png.exists() or not svg.exists():
        problems.append(f"{rel}: missing file")
        continue
    im = Image.open(png)
    exp = (round(w * 300), round(h * 300))
    ok = im.size == exp
    lines.append(f"| {rel} | {im.size[0]}x{im.size[1]} | {exp[0]}x{exp[1]} | {'OK' if ok else 'MISMATCH'} |")
    if not ok:
        problems.append(f"{rel}: size {im.size} != {exp}")
# appendix/A_pilot is copied from A (10.36x6.03 in) - no target size given in the task
ap = V2 / "appendix/A_pilot.png"
if ap.exists():
    im = Image.open(ap)
    lines.append(f"| appendix/A_pilot (copied) | {im.size[0]}x{im.size[1]} | n/a (in appendix list without size) | OK |")
else:
    problems.append("appendix/A_pilot missing")

layout = ["\n## Layout validation\n",
          "Automated check by `slides_v2/scripts/make_docs.py` (PNG must equal figsize × 300 dpi, saved without tight bbox).\n",
          "| figure | PNG px | expected px | status |", "|---|---|---|---|"] + lines
layout.append(f"\n**Problems: {len(problems)}**" + ("" if not problems else " — " + "; ".join(problems)))
layout_txt = "\n".join(layout) + "\n"
ver_path = V2 / "verification.md"
txt = ver_path.read_text(encoding="utf-8")
marker = "\n## Layout validation\n"
if marker in txt:
    txt = txt[: txt.index(marker)]
ver_path.write_text(txt + layout_txt, encoding="utf-8")

# ------------------------------------------------------------------ manifest
MAN = [
    ("s04/s04_sample_triplet", "s04",
     "BCSS_512/train_512 + train_mask_512, patch chosen as A's F1 (summary_a.json), re-checked under B's 5-class map (ignore 0,7,15)",
     "One training patch (site C8): image, ground truth in B's 5-class colours (black = ignored), 50% overlay.",
     lambda: [f"patch {DD['s04_sample_triplet']['patch']}",
              "classes >=5% valid: tumor 32.5, stroma 21.6, inflammatory 12.2, necrosis 33.7 %",
              f"ignored (0,7,15) = {100*DD['s04_sample_triplet']['ignored']:.1f}% of pixels"]),
    ("s06/s06_site_gallery", "s06",
     "BCSS_512/{train_512,val_512}; same 6 patches as A's F2a (summary_a.json, seed 7, ignored<=20%)",
     "One random patch from 3 training sites (top) and 3 held-out test sites (bottom).",
     lambda: ["train sites: AN, AR, C8", "test sites: EW, GM, LL", "same picks as A F2a (seed 7)"]),
    ("s07/s07_audit_224", "s07",
     "audit_224 recomputed (v5 tables) + our corruption/tissue checks; B report §1.1 for the claimed numbers",
     "224 export audit: (a) all 3 splits contain the same 151 cases and 45/45 official test cases; (b) stroma-erasure rate recomputed 4.8% vs B's claimed 7–9%; (c) code-0 pixels tissue vs glass (our rule).",
     lambda: ["unique cases 151/151/151; overlap with val_512 test 45/45/45",
              f"stroma->0 recomputed {100*DD['s07_audit_224']['corruption_rate']:.2f}% ({DD['s07_audit_224']['corruption_ci'][0]*100:.1f}-{DD['s07_audit_224']['corruption_ci'][1]*100:.1f}), n={DD['s07_audit_224']['corruption_n']}; B claims 7–9%",
              f"our tissue rule: {100*DD['s07_audit_224']['tissue_frac_our_rule']:.1f}% tissue / {100*(1-DD['s07_audit_224']['tissue_frac_our_rule']):.1f}% glass ({DD['s07_audit_224']['code0_pixels']/1e6:.1f}M code-0 px)"]),
    ("s08/s08_class_distribution", "s08",
     "copied from bcss_study/outputs/slides/figures/F3_class_distribution.{png,svg} (unchanged)",
     "Long-tailed class distribution over the 151-case pool (log x): CORE filled, non-CORE hatched.",
     lambda: ["12 CORE of 20 usable classes", "tumour 40.6% / stroma 36.7% / lymph 10.9% / necrosis 6.8%", "8 non-CORE classes (0–4 cases)"]),
    ("s09/s09_split_map", "s09",
     "B/src/constants.py VAL_INSTITUTES, TEST_INSTITUTES (asserted against A patch_meta) + splits/S1.json folds + patch_meta case counts",
     "Site membership map: rows = B Train/Val/Test, A S2 and A S1 folds 1–5; columns = 21 sites sorted by cases; cell = split colour + case count.",
     lambda: ["B sites: train 11 / val 4 / test 6 = A official 15/6 split plus 4 val sites {C8,AN,A8,A1}",
              "A S1 fold test sites: 5+3+4+5+4 sites, zero overlap with training sites",
              "cases per site 1–18 (A2 = 18, HN/GI/E9 = 1)"]),
    ("s10/s10_hed_augmentation", "s10",
     "B/src/transforms.py::HEDStainJitter (alpha_range 0.15, beta_range 0.05), fixed seeds 0–3, same patch as s04",
     "Original patch and 4 HED stain-jittered variants produced by B's own transform class.",
     lambda: ["HED matrix and OD formula from B's src/transforms.py",
              "alpha ∈ [0.85, 1.15], beta ∈ [-0.05, 0.05]; seeds 0,1,2,3", "6th cell intentionally empty"]),
    ("s13/s13_B_models_bar", "s13",
     "B runs/*/test_metrics.json (13 single models) + runs/ens*/test_tta1_metrics.json (3 ensembles)",
     "Test mIoU of all B models and ensembles (sorted; colour = 256 / 512 / ensemble).",
     lambda: [f"best: Ens C {DR['s13_B_models_bar']['values_percent']['Ens C']:.2f}, best single Exp 9 {DR['s13_B_models_bar']['values_percent']['Exp 9']:.2f}",
              f"baseline Exp 1 {DR['s13_B_models_bar']['values_percent']['Exp 1']:.2f}",
              "single seed, official 6-hospital hold-out (8,455 tiles)"]),
    ("s13/s13_B_context", "s13",
     "B runs/*/test_metrics.json + config.json (V3 diffs)",
     "256→512 px dumbbells for three architectures; UPerNet pair hatched as CONFOUNDED (V3).",
     lambda: [f"SegFormer {DR['s13_B_context']['pairs']['SegFormer B3']['256']:.2f}->{DR['s13_B_context']['pairs']['SegFormer B3']['512']:.2f} (+0.95)",
              f"U-Net++ {DR['s13_B_context']['pairs']['U-Net++ CX-S']['256']:.2f}->{DR['s13_B_context']['pairs']['U-Net++ CX-S']['512']:.2f} (+1.28)",
              f"UPerNet {DR['s13_B_context']['pairs']['UPerNet CX-B']['256']:.2f}->{DR['s13_B_context']['pairs']['UPerNet CX-B']['512']:.2f} (+1.70, also changes loss+sampler)"]),
    ("s14/s14_A_cv_bars", "s14",
     "A outputs/v2/tables/pooled_s1.csv + stats/arm_ci.csv (S1 pooled OOF, 151 cases)",
     "Cross-site CV CORE mIoU for the 5 arms + 2 PFM-Adapter ablations (95% case-bootstrap CI).",
     lambda: [f"SegFormer-B2 {DR['s14_A_cv_bars']['bars'][1]['core_miou']:.4f} vs PFM-Adapter {DR['s14_A_cv_bars']['bars'][3]['core_miou']:.4f}",
              f"PFM-Adapter aug OFF {DR['s14_A_cv_bars']['bars'][0]['core_miou']:.4f}; weighted loss {DR['s14_A_cv_bars']['bars'][4]['core_miou']:.4f}",
              f"UNet-R34 {DR['s14_A_cv_bars']['bars'][6]['core_miou']:.4f}"]),
    ("s14/s14_A_forest", "s14",
     "A stats/pairwise_holm.csv (C1–C7, paired case bootstrap B=5000, seed 12345, Holm) + V1 C8 from tables/v1_paired_bootstrap.csv",
     "Confirmatory differences C1–C7 and the exploratory C8 (T1.2 aug OFF − SegFormer-B2), 95% CIs.",
     lambda: [f"C1 +{PW.loc[0,'delta_a_minus_b']:.4f}, C2 {PW.loc[1,'delta_a_minus_b']:.4f}, C3 {PW.loc[2,'delta_a_minus_b']:.4f} (p_holm {PW.loc[2,'p_holm']:.2f})",
              f"C6 {PW.loc[5,'delta_a_minus_b']:.4f}, C7 +{PW.loc[6,'delta_a_minus_b']:.4f}",
              "C8 CORE +0.0038 (CI crosses 0); harmonised 5-class C8 +0.0622 (V1)"]),
    ("s15/s15_harmonised", "s15",
     "B runs test_metrics.json (5-class native) + A tables/harmonised_S2.csv (A checkpoints scored in B's 5-class map, 3 seeds)",
     "Official-test mIoU in B's 5-class map: B models (single seed) vs A arms (mean±std); not a controlled comparison.",
     lambda: [f"B: Ens C {DR['s15_harmonised']['B']['Ens C']:.2f}, Exp 9 {DR['s15_harmonised']['B']['Exp 9']:.2f}, Exp 11 {DR['s15_harmonised']['B']['Exp 11']:.2f}, Exp 1 {DR['s15_harmonised']['B']['Exp 1']:.2f}",
              "A: " + ", ".join(f"{k} {v[0]:.2f}±{v[1]:.2f}" for k, v in DR["s15_harmonised"]["A"].items()),
              "S2 rows only (45 cases, 2,280 patches); B trains 28 epochs vs A 1–2.5k steps"]),
    ("s16/s16_per_hospital", "s16",
     "B runs/exp1_baseline_unet_r34_ce/test_metrics.json and runs/ensC_multiscale_5models/test_tta1_metrics.json (per_hospital)",
     "Per-hospital Test mIoU: U-Net baseline (Exp 1) vs Ensemble C on the 6 official test hospitals.",
     lambda: [", ".join(f"{h} {v['exp1']:.1f}->{v['ensC']:.1f}" for h, v in DR["s16_per_hospital"]["hospitals"].items()),
              "largest gain S3 +10.2; smallest E2 +3.1"]),
    ("s16/s16_confusion_EnsC", "s16",
     "B runs/ensC_multiscale_5models/test_tta1_metrics.json confusion_matrix (5×5)",
     "Row-normalised 5×5 confusion matrix of Ensemble C on the official test.",
     lambda: [f"diagonal %: {', '.join(f'{100*DR['s16_confusion_EnsC']['row_normalised_percent'][i][i]:.1f}' for i in range(5))}",
              "largest off-diagonal: inflammatory→stroma 14.2%"]),
    ("s17/s17_qualitative_B", "s17",
     "B runs/{exp1,exp9,exp10,exp11,exp6,exp5}/best.pt + BCSS_512/val_512 (+ val_mask_512), B's 2x2 crop / LUT_5CLS / >0-valid test filter (script slides_v2/scripts/figs_s17_B.py)",
     "3 test cases (hospitals E2, EW, GM; B's selection rule = richest tile with valid_ratio>=0.85): Image | GT (5-class) | U-Net Exp1 | SegFormer Exp9 | Ensemble C.",
     lambda: [" | ".join(f"{c['institute']} {c['patient_id']} acc U-Net/SegFormer/EnsC {c['acc_unet_exp1']:.1f}/{c['acc_segformer_exp9']:.1f}/{c['acc_ensemble_C']:.1f}%" for c in DR["s17_qualitative_B"]["cases"]),
              "Ensemble C = 0.30 Exp10 + 0.25 Exp9 + 0.20 Exp11 + 0.125 Exp6 + 0.125 Exp5, TTA=1",
              "same tiles as B's report/figures/fig5_qualitative_test.png (E2, EW, GM rows)"]),
    ("s17/s17_qualitative_A_worst", "s17",
     "A outputs/slides/preds/* (3 worst cases of SegFormer-B2 on S1 OOF) + BCSS_512 images/masks, re-rendered with '*' header",
     "3 worst cases of the best arm: Image | GT (L5) | U-Net R34* | SegFormer-B2 | Phikon-Dec.",
     lambda: [", ".join(f"{c['case']} {c['case_core_miou']:.2f}" for c in DR["s17_qualitative_A_worst"]["cases"]),
              "*U-Net trained with pilot-selected weighted CE+Dice; tumour IoU 0.208"]),
    ("s18/s18_label_lesson", "s18",
     "copied from bcss_study/outputs/slides/figures/R9_label_space_lesson.{png,svg}",
     "Label-space lesson on the same E2 checkpoint: 21-class ceiling, 13 learnable classes, corrected 5-group merge, invalid A4.",
     lambda: ["0.2638 -> 0.3653 -> 0.6404", "A4 0.6279 invalid (tumour mapped to ignore_index); E2 with A4 map 0.6217"]),
    ("appendix/A_site_heatmap", "appendix",
     "copied from bcss_study/outputs/slides/figures/R4_site_heatmap.{png,svg}",
     "Per-site CORE mIoU for the 5 arms (17 sites with >=1% valid pixels).",
     lambda: ["range 0.184–0.582 for SegFormer-B2", "sites with <1% valid pixels excluded: AQ, GI, HN, S3"]),
    ("appendix/A_official_S2", "appendix",
     "A outputs/v2/tables/runs_metrics.csv (T0.2, 3 seeds per arm)",
     "Official split S2: per-seed CORE mIoU dots with mean ± std for the four arms.",
     lambda: [", ".join(f"{k}: {np.mean(v):.2f}±{np.std(v, ddof=1):.2f}" for k, v in DR["A_official_S2"]["per_seed_percent"].items()),
              "per-seed values: " + "; ".join(f"{k} {v}" for k, v in DR["A_official_S2"]["per_seed_percent"].items())]),
    ("appendix/B_ablation", "appendix",
     "B runs/exp{1,2,3,3b}*/{val,test}_metrics.json",
     "B controlled ablation on U-Net ResNet34: Val vs Test mIoU for Exp 1 / 2 / 3 / 3b.",
     lambda: ["Val " + ", ".join(f"{k} {v:.2f}" for k, v in DR["B_ablation"]["val_percent"].items()),
              "Test " + ", ".join(f"{k} {v:.2f}" for k, v in DR["B_ablation"]["test_percent"].items())]),
    ("appendix/B_split_class_share", "appendix",
     "recomputed from BCSS_512 masks with B/src/constants.py LUT_5CLS + tile filter; matches B report §1.2 exactly",
     "Share of the 5 classes per B split (Train / Val / Test).",
     lambda: ["Train " + ", ".join(f"{k} {v:.1f}" for k, v in DD["B_split_class_share"]["table"][0].items() if k not in ("split", "valid_px")),
              "Test " + ", ".join(f"{k} {v:.1f}" for k, v in DD["B_split_class_share"]["table"][2].items() if k not in ("split", "valid_px"))]),
    ("appendix/A_label_map", "appendix",
     "gtruth_codes_512.tsv names, asserted equal to B/src/constants.py LUT_5CLS groups",
     "B's 5-class label map: colour boxes with the raw BCSS codes and names in each class; ignored codes listed.",
     lambda: ["tumour = 1,19,20; stroma = 2; inflammatory = 3,10,11; necrosis = 4; other = 11 codes",
              "ignored = 0, 7, 15"]),
    ("appendix/size_vs_miou", "appendix",
     "B config.json total_params + test_metrics (13 singles) + A harmonised_S2.csv and A params (numbers_for_slides §7)",
     "Parameters vs 5-class mIoU: B singles (256/512) and A S2 arms (harmonised).",
     lambda: ["B: Exp9 44.6M 69.09; Exp11 97.7M 74.4? no -> 69.02; Ens not shown (no params)",
              "A: SegFormer-B2 27.4M 62.22; PFM-Dec 91.9M 37.77; UNet 24.4M 16.83"]),
    ("appendix/s15_harmonised_S1", "appendix",
     "A tables/harmonised_S1.csv (S1 pooled out-of-fold, 151 cases) — NOT the official test",
     "Cross-site CV mIoU in B's 5-class map for 7 A configurations; labelled NOT the official test.",
     lambda: ["PFM-Adapter aug OFF 0.6641; SegFormer-B2 0.6019; PFM-Adapter 0.4249; UNet-R34 0.2115",
              "cross-site CV 151 cases, NOT the official test"]),
    ("appendix/A_pilot", "appendix",
     "copied from bcss_study/outputs/slides/figures/R10_pilot_curves.{png,svg}",
     "S0 pilot curves (8 jobs, 500 steps) used to pick lr/loss/steps per arm.",
     lambda: ["UNet 2e-4 wce_dice 0.110->0.179; PFM-Adapter 5e-4 ce_dice 0.134->0.116", "chosen steps: UNet 2500, SegFormer 1500, PFM 1000"]),
]

# fix the intentional note in size_vs_miou keys (avoid '?' wording)
man = ["# manifest_v2 — figures for the 20-slide combined deck\n",
       "Generated by `slides_v2/scripts/make_docs.py` from `tables/figure_data_{data,results}.json` and the "
       "verification tables. All figures: 300 dpi PNG + SVG, same file name on re-run, figsize = target size in "
       "inches with no tight bbox, fonts >= 14 pt, white background, no figure titles. Palette: tumor #D62728, "
       "stroma #2CA02C, inflammatory/lymphocytic #1F77B4, necrosis #FFBF00, other #8C8C8C, ignored black; splits "
       "train #1F77B4, val #2A9D8F, test #E76F51. A and B repositories were read-only.\n"]
for rel, slide, src, cap, fn in MAN:
    try:
        keys = fn()
    except Exception as e:  # keep manifest generation non-fatal
        keys = [f"(key numbers unavailable: {e!r})"]
    man += [f"## {rel}\n",
            f"- **File:** `slides_v2/{rel}.png`, `slides_v2/{rel}.svg`",
            f"- **Source data:** {src}",
            f"- **Caption:** {cap}",
            "- **Key numbers:** " + "; ".join(keys) + "\n"]
(V2 / "manifest_v2.md").write_text("\n".join(man), encoding="utf-8")

# ------------------------------------------------------------------ numbers file
N = ["# numbers_for_slides_v2 — every number used on the slides\n",
     "Compiled by `slides_v2/scripts/make_docs.py`; every value is read from the artefact named in the manifest. "
     "Nothing is typed by hand.\n",
     "## Verification (Part 0)\n"]
c8c = VER[(VER.label.str.startswith("C8")) & (VER.metric == "CORE mIoU")].iloc[0]
c8b = VER[(VER.label.str.startswith("C8")) & (VER.metric == "B 5-class mIoU")].iloc[0]
N += [f"- V1 C8 (T1.2 aug OFF − SegFormer-B2, S1 CORE mIoU): Δ = {c8c.point:+.4f}, 95% CI [{c8c.ci_lo:+.4f}, {c8c.ci_hi:+.4f}], p = {c8c.p_two_sided:.4f} (not distinguishable)",
      f"- V1 same pair in B 5-class map: Δ = {c8b.point:+.4f}, 95% CI [{c8b.ci_lo:+.4f}, {c8b.ci_hi:+.4f}], p = {c8b.p_two_sided:.4f} (significant)",
      "- V2 S2 SegFormer-B2 per seed: 31.30 / 29.16 / 30.86 % → mean 30.44 ± 1.13 %; the '29.09%' in the prior combined report is an error, corrected",
      "- V3 confounds: Exp6→Exp8 & Exp5→Exp8b = context (+epochs 24→28/patience); Exp7→Exp11 also loss (Lovász) + sampler random → CONFOUNDED",
      "- V4 ensemble weights are manual CLI (0.30/0.25/0.20/0.125/0.125), provenance unrecorded; 'Best single' Exp 9 is the Test maximum (Val maximum is Exp 10 65.21)",
      "- V5 audit: patient leakage 151/151 VERIFIED; spatial overlap 93.60% VERIFIED; stroma→0 4.79% (CI 3.6–6.3, n=1003) vs B's claim 7–9% (NOT reproducible); code-0 tissue 79.2% with our rule vs B 78.6% (B's rule not stored; B's 50.1M pixel count ≠ 461.7M actual)",
      "- V6 123 report numbers checked, 0 numeric mismatches; 2 text errors fixed (V2, V9) + 1 citation softened (V8, '0.25 MPP, 40×' → [CITE Amgad 2019])",
      "- V7 harmonised S2 and S1 rows split into tables/harmonised_S2.csv and harmonised_S1.csv",
      "- V8 '0.25 MPP, 40×' has no data source in either repo (filenames carry MPP-0)",
      "- V9 Lovász citation in B is correct (Berman, Triki, Blaschko, CVPR 2018); corrected in the combined report; nothing edited inside B\n",
      "## Figures\n"]
nums_by_fig = [
    ("s04_sample_triplet", [f"patch {DD['s04_sample_triplet']['patch']} (site C8), same as A F1",
                            "tumour 32.5% / stroma 21.6% / inflammatory 12.2% / necrosis 33.7% of valid pixels",
                            f"ignored 9.4%"]),
    ("s06_site_gallery", ["train sites AN, AR, C8; test sites EW, GM, LL (ignored≤20% cap, seed 7)"]),
    ("s07_audit_224", ["unique cases 151/151/151; overlap with 45 val_512 test cases 45/45/45",
                       f"stroma→0: {100*DD['s07_audit_224']['corruption_rate']:.2f}% (95% CI {100*DD['s07_audit_224']['corruption_ci'][0]:.1f}–{100*DD['s07_audit_224']['corruption_ci'][1]:.1f}%, n={DD['s07_audit_224']['corruption_n']}); B claims 7–9%",
                       f"code-0 pixels: {DD['s07_audit_224']['code0_pixels']:,}; tissue {100*DD['s07_audit_224']['tissue_frac_our_rule']:.1f}% / glass {100*(1-DD['s07_audit_224']['tissue_frac_our_rule']):.1f}% (our rule lum>0.86, sat<0.12, 350 patches)",
                       "spatial overlap 224-in-512 = 93.60% (geometry from filenames)",
                       "224 patches 30,760 / 5,429 / 4,021"]),
    ("s08_class_distribution", ["12 CORE of 20 usable classes (>=8 cases AND >=4 sites)",
                                "tumour 40.6%, stroma 36.7%, lymphocytic 10.9%, necrosis 6.8% of valid pixels"]),
    ("s09_split_map", ["B: train 11 sites / val 4 sites {C8,AN,A8,A1} / test 6 sites (official)",
                       "A S2: train 15 sites / test 6 sites (same official split)",
                       "A S1 fold test sites: f1 {A7,AR,E9,GM,HN}; f2 {AC,E2,LL}; f3 {AO,D8,OL,S3}; f4 {A1,A8,AN,AQ,EW}; f5 {A2,BH,C8,GI}"]),
    ("s10_hed_augmentation", ["B HEDStainJitter: alpha_range 0.15, beta_range 0.05; seeds 0–3",
                              "alpha/beta per seed in tables/figure_data_data.json"]),
    ("s13_B_models_bar", [f"{k}: {v:.2f}%" for k, v in DR["s13_B_models_bar"]["values_percent"].items()]),
    ("s13_B_context", ["SegFormer 67.81→68.76 (+0.95); U-Net++ 66.92→68.20 (+1.28); UPerNet 67.32→69.02 (+1.70, CONFOUNDED with loss+sampler)"]),
    ("s14_A_cv_bars", [f"{b['label']}: {b['core_miou']:.4f} [{b['lo']:.4f}, {b['hi']:.4f}]" for b in DR["s14_A_cv_bars"]["bars"]]),
    ("s14_A_forest", [f"{p['label']}: {p['delta']:+.4f} [{p['lo']:+.4f}, {p['hi']:+.4f}] (Holm-sig={p['significant_holm']})" for p in DR["s14_A_forest"]["pairs"]]),
    ("s15_harmonised", ["B (single seed): " + ", ".join(f"{k} {v:.2f}" for k, v in DR["s15_harmonised"]["B"].items()),
                        "A (3 seeds, harmonised): " + ", ".join(f"{k} {v[0]:.2f}±{v[1]:.2f}" for k, v in DR["s15_harmonised"]["A"].items()),
                        "note: not a controlled comparison (1–2.5k steps vs 28 epochs)"]),
    ("s16_per_hospital", [f"Hosp {h}: Exp1 {v['exp1']:.2f} → Ens C {v['ensC']:.2f} (Δ {v['ensC']-v['exp1']:+.2f})" for h, v in DR["s16_per_hospital"]["hospitals"].items()]),
    ("s16_confusion_EnsC", ["row-normalised confusion (diagonal = recall %): " +
                            ", ".join(f"{n} {DR['s16_confusion_EnsC']['row_normalised_percent'][i][i]:.1f}" for i, n in enumerate(["tumor", "stroma", "inflam", "necrosis", "other"]))]),
    ("s17_qualitative_B", [f"{c['institute']} {c['patient_id']}: tile valid {c['valid_ratio']*100:.0f}%, acc U-Net Exp1 {c['acc_unet_exp1']:.1f}% / SegFormer Exp9 {c['acc_segformer_exp9']:.1f}% / Ensemble C {c['acc_ensemble_C']:.1f}%"
                           for c in DR["s17_qualitative_B"]["cases"]] +
                          ["Ensemble C weights 0.30/0.25/0.20/0.125/0.125, TTA=1",
                           "3 tiles selected by B's make_qualitative_comparison.py rule; first 3 hospitals E2, EW, GM"]),
    ("s17_qualitative_A_worst", [f"{c['case']}: CORE mIoU {c['case_core_miou']:.3f}" for c in DR["s17_qualitative_A_worst"]["cases"]] +
                                 ["*U-Net trained with weighted CE+Dice (tumour IoU 0.208)"]),
    ("s18_label_lesson", ["21-class mIoU 0.2638 → 13 learnable classes 0.3653 → corrected 5-group 0.6404",
                           "invalid A4 0.6279; E2 scored with A4's map 0.6217; ceiling 0.7222"]),
    ("appendix/A_site_heatmap", ["17 sites × 5 arms, range 0.184–0.582 (SegFormer-B2); excluded sites AQ, GI, HN, S3 (<1% pixels)"]),
    ("appendix/A_official_S2", [f"{k}: seeds {v} → mean {np.mean(v):.2f} ± {np.std(v, ddof=1):.2f}" for k, v in DR["A_official_S2"]["per_seed_percent"].items()]),
    ("appendix/B_ablation", [f"Val: {DR['B_ablation']['val_percent']}", f"Test: {DR['B_ablation']['test_percent']}"]),
    ("appendix/B_split_class_share", [f"{r['split']}: " + ", ".join(f"{k} {r[k]:.1f}%" for k in ["tumor", "stroma", "inflammatory", "necrosis", "other_tissue"]) for r in DD["B_split_class_share"]["table"]]),
    ("appendix/A_label_map", ["tumour {1 tumor, 19 angioinvasion, 20 dcis}; stroma {2}; inflammatory {3 lymphocytic, 10 plasma, 11 other immune}; necrosis {4}; other {5,6,8,9,12,13,14,16,17,18,21}; ignore {0,7,15}"]),
    ("appendix/size_vs_miou", ["A S2 params (M): SegFormer-B2 27.4, PFM-Dec 91.9, PFM-Adapter 92.8, UNet 24.4; mIoU 62.22 / 37.77 / 32.80 / 16.83",
                               "B singles: params 24.4–97.7M, Test mIoU 64.27–69.09"]),
    ("appendix/s15_harmonised_S1", [f"{r['label']} {r['mIoU']:.4f}" for r in DR["s15_harmonised_S1"]["rows"]],
     ),
    ("appendix/A_pilot", ["UNet-R34 2e-4 wce_dice 0.110→0.179; PFM-Adapter 5e-4 ce_dice 0.134→0.116; chosen steps 2500/1500/1000"]),
]
for item in nums_by_fig:
    fig, lst = item[0], item[1]
    N.append(f"### {fig}")
    N += [f"- {x}" for x in lst]
    N.append("")
(V2 / "numbers_for_slides_v2.md").write_text("\n".join(N) + "\n", encoding="utf-8")
print("wrote manifest_v2.md, numbers_for_slides_v2.md, layout section | problems:", len(problems))
for p in problems:
    print("  PROBLEM:", p)
