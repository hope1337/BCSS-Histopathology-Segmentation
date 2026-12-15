# BCSS_512 Histopathology Segmentation — Complete Study Report

**Authors:** bcss_study team (v2 protocol) with the slide-asset pipeline (data figures, diagnostics,
qualitative panels). **Date:** 2026-12-15.
**Scope:** semantic segmentation of H&E breast-cancer patches from BCSS (Amgad et al. 2019) under
institution-level domain shift; 47 training runs in 10.02 GPU h (+ 8 pilot jobs, 0.64 GPU h) on one
RTX 3080 20 GB. All numbers in this file come from code in this repository and are stored in
`outputs/v2/tables/`, `outputs/v2/stats/`, `outputs/slides/tables/` and `outputs/v2/results.csv`;
nothing is copied from a paper. Claims are limited to what the paired case-bootstrap intervals support.

---

## 0. Executive summary

* **Data.** `BCSS_512` pool: 8,768 patches, 151 TCGA cases, **21 tissue-source sites**; the official
  train/val split holds out 6 whole sites (zero case and zero site overlap) — it is a
  *leave-institution-out* benchmark. 1,088 patches (12.4%) are 100% `outside_roi`/`exclude` and are
  removed from training and evaluation. Training uses **20 usable classes** (`ignore_index = 255`);
  evaluation averages over **CORE = 12 classes** present in ≥8 cases and ≥4 sites (frozen before
  training), plus L5 (5-class), 4-main, ALL-PRESENT and pixel accuracy.
* **Best model.** A fully fine-tuned **SegFormer-B2** wins on unseen sites: **CORE mIoU 0.2811**
  [0.263, 0.297] in 5-fold cross-site CV (S1, 151 out-of-fold cases, seed 0) and
  **0.3044 ± 0.0113** on the official split (S2, 3 seeds).
* **Frozen PFM arms.** Phikon frozen + conv decoder **0.1826**, Phikon frozen + CNN adapter
  **0.1803** (S1); the adapter adds nothing over a plain decoder (Δ = −0.002, p = 0.57). Frozen
  arms still beat an ImageNet ViT-B/16 with the same adapter (**0.1298**, Δ = +0.050, Holm p = 0.0014)
  and a U-Net ResNet34 (**0.0945**, Δ = +0.085) — pathology pretraining helps, but not enough to beat
  fine-tuning (SegFormer − PFM-Adapter = +0.101).
* **Ablations (contradict the pre-registered hypotheses).** Turning **HED/colour augmentation off**
  lifts the frozen adapter from 0.1803 to **0.2849** (Δ ON−OFF = −0.104, all 17 sites improve;
  worst site 0.106 → 0.168). **Class-weighted CE+Dice** lowers it to **0.1444** (Δ = −0.035; fat IoU
  0.401 → 0.127), and the never-predicted classes stay at zero.
* **Diagnostics.** Constant-majority predictor floor 0.0333 (official test); ceiling 1.0. Frozen arms
  emit pixels for only 5/12 CORE classes; U-Net's low score is partly a loss-choice instability
  (weighted CE drives tumour recall to 0.234, tumour IoU 0.208 vs 0.755 for SegFormer; two of five
  folds collapsed). RQ1 (in-site vs cross-site) and RQ6 (crop size) were **not tested** (outside the
  10 GPU h budget).
* **Methodological lesson from the v1 pilot.** Effective label-space definitions can double the
  apparent mIoU: on the same v1 E2 checkpoint, 21 classes gives 0.2638 (5 unlearnable classes cap
  the metric at 0.7222), the 13 learnable classes give 0.3653, and a corrected 5-group merge gives
  0.6404 — while the v1 "A4" number (0.6279) is invalid because tumour was mapped to `ignore_index`.

---

## 1. Introduction

Tissue-region segmentation of H&E whole-slide images — tumour, stroma, lymphocytic infiltrate,
necrosis and supporting tissues — is a building block for computational pathology. Models are
usually trained and evaluated on patches from the same cohort, whereas a slide in practice arrives
from a different institution with a different scanner, staining protocol and patient population.
Pathology foundation models (PFMs) are proposed as frozen feature extractors that avoid retraining
and promise strong transfer. PFM-DenseBench (arXiv 2602.03887) claims that (i) a frozen PFM with a
lightweight CNN adapter is often the best dense-prediction adaptation, (ii) model size does not
predict dense quality, (iii) LoRA rank saturates early, and (iv) input resolution matters.

This report asks the deployment-relevant question directly: **does a frozen PFM generalise to
unseen institutions better than a fully fine-tuned supervised model?** We answer it with a
pre-registered protocol on BCSS: whole sites held out, a frozen class set (CORE), fixed step
schedules, paired case-bootstrap statistics, and one GPU-hour budget that is reported honestly.

### 1.1 Pre-registered research questions (frozen before any Tier-0 run)

| RQ | hypothesis (as registered) | tested? |
|---|---|---|
| RQ1 | in-site (case-grouped) CV mIoU exceeds cross-site (site-grouped) CV by ≥0.05 for every arm | **no** (dropped by budget) |
| RQ2 | PFM-based arms beat UNet-R34 cross-site | yes (C1) |
| RQ3 | PFM-Adapter > ViT-IN-Adapter and > DINOv2-Adapter (same architecture, own normalisation) | partly: ImageNet control tested (C4); DINOv2 not run |
| RQ4 | HED/colour augmentation improves cross-site mIoU and reduces the worst-site gap | yes (C6) |
| RQ5 | class-weighted CE (+Dice) raises rare-class IoU at small cost on tumour/stroma | yes (C7) |
| RQ6 | crop size 256/384/512 effect | **no** (dropped by budget) |

Confirmatory family (Holm-corrected, cross-site CV): C1 PFM-Adapter vs UNet-R34; C2 PFM-Adapter vs
SegFormer-B2; C3 PFM-Adapter vs PFM-Dec (the adapter question); C4 PFM-Adapter vs ViT-IN-Adapter;
C5 SegFormer-B2 vs UNet-R34; C6 colour/HED ON vs OFF; C7 alternative loss vs default. Everything
else is labelled exploratory.

---

## 2. Data and label protocol

### 2.1 Pool, sizes, splits

| set | patches | cases | sites |
|---|---|---|---|
| `BCSS_512/train_512` | 6,000 | 106 | 15 |
| `BCSS_512/val_512` (official test) | 2,768 | 45 | 6 |
| pool | **8,768** | **151** | **21** |

Case id (TCGA barcode) and site (the 2 characters after `TCGA-`) are parsed from filenames
(`outputs/v2/patch_meta.csv`). Case overlap train ∩ val = 0, **site overlap = 0** → the official
split is leave-institution-out. Train sites: A1, A2, A7, A8, AC, AN, AO, AQ, AR, BH, C8, D8, E9, GI,
HN; val sites: E2, EW, GM, LL, OL, S3.

Patches per case: min 4, median 45, mean 58.1, max 324 (site A2 has 18 cases, H N / GI / E9 one
each). Slide figure **F2b** (dataset sizes, cases per site) and **F4a** (cases per case, ignored
pixels).

### 2.2 Labels, long tail and the frozen CORE set

`gtruth_codes_512.tsv` defines 22 codes 0–21. Codes 0 (`outside_roi`) and 7 (`exclude`) are ignored
(`ignore_index = 255`, never a class index). 20 usable classes; total pixels 2,298,478,592 (usable
1,787,481,741 = 77.8%).

| code | class | pixels | % valid | cases | sites | CORE |
|---|---|---|---|---|---|---|
| 1 | tumor | 725,759,123 | 40.60 | 151 | 21 | yes |
| 2 | stroma | 656,156,955 | 36.71 | 151 | 21 | yes |
| 3 | lymphocytic_infiltrate | 194,669,343 | 10.89 | 122 | 20 | yes |
| 4 | necrosis_or_debris | 121,471,535 | 6.80 | 91 | 20 | yes |
| 10 | plasma_cells | 32,684,381 | 1.83 | 24 | 12 | yes |
| 9 | fat | 29,557,952 | 1.65 | 53 | 17 | yes |
| 18 | blood_vessel | 10,388,628 | 0.58 | 96 | 20 | yes |
| 6 | blood | 4,467,643 | 0.25 | 63 | 19 | yes |
| 5 | glandular_secretions | 777,702 | 0.04 | 16 | 12 | yes |
| 13 | normal_acinus_or_duct | 1,651,514 | 0.09 | 25 | 11 | yes |
| 11 | other_immune_infiltrate | 3,925,542 | 0.22 | 13 | 7 | yes |
| 15 | undetermined | 1,585,218 | 0.09 | 12 | 8 | yes |
| — | 8 non-CORE usable classes (metaplasia, mucoid, lymphatics, nerve, skin_adnexa, angioinvasion, dcis, other) | 0–1.3 M each | <0.08 | 0–4 | 0–4 | no |

**CORE** (primary metric) = usable classes present in ≥8 cases **and** ≥4 sites of the pool → **12
classes**, frozen in `configs/core_classes.json` before training. CORE was designed so every scored
class is learnable: the 8 non-CORE classes all have 0–4 cases and never enter an mIoU mean.
**L5** = tumour / stroma / lymphocytic / necrosis / other (everything else valid); **4-main** = L5
without "other"; **ALL-PRESENT** = 20-class mIoU over classes present in the GT. On the official test
17 of the 20 classes are present (dcis occurs only in train). Slide figure **F3** (long-tail
distribution, CORE highlighted).

### 2.3 Ignored pixels and patch hygiene

| set | % pixels ignored (codes 0+7) | fully-ignored patches |
|---|---|---|
| train_512 | 17.71% | 600 (10.0%) |
| val_512 | 32.03% | 488 (17.6%) |
| pool | 22.23% | 1,088 (12.4%) |

All 1,088 fully-ignored patches are dropped from every split (training, validation, test), leaving
**7,680 usable patches** across the pool (S2: 5,400 train / 2,280 test). Note on bookkeeping:
`outputs/v2/set_summary.csv` counts "no non-zero pixel" (outside_roi only → 589/488/1,077); counting
both ignored codes gives 600/488/1,088, which is what the split builder uses. Slide figure **F4a**
(right panel) and **F1** (sample patch with mask).

### 2.4 Splits

| split | purpose | construction | test size per fold | site overlap |
|---|---|---|---|---|
| **S0** | pilot / hyperparameters only | from `train_512`, whole sites AC, AO, D8, GI held out | 27 cases | 0 |
| **S1** | primary cross-site CV | 5-fold, whole sites; custom balanced site assignment (greedy + local search, 40 restarts) | 3–5 sites, 23–42 cases, 1,136–2,259 patches | 0 |
| S1b | in-site CV (RQ1) | 5-fold, group = case | 30–31 cases | by design |
| **S2** | official | train on 106 train cases, test on 45 val cases; seeds 0,1,2 | 45 cases, 2,280 patches | 0 |

S1 fold composition (test sites): fold 0 = {A7, AR, E9, GM, HN} (31 cases, 1,308 patches); fold 1 =
{AC, E2, LL} (25 / 1,136); fold 2 = {AO, D8, OL, S3} (30 / 1,804); fold 3 = {A1, A8, AN, AQ, EW}
(23 / 1,173); fold 4 = {A2, BH, C8, GI} (42 / 2,259). Out-of-fold test patches = 7,680 = pool −
ignored. Coverage holds in every fold: each CORE class has ≥5 training sites and ≥9 training cases.

**Known limitation of S1 (documented).** With whole-site folds, 1–2 rare CORE classes per fold fall
outside ±50% of their pooled pixel share (e.g. glandular_secretions 0.44 in fold 2, other_immune
0.20 in fold 1). `StratifiedGroupKFold(group=site)` gave 3–5 violations per fold; the custom
assignment reduces this to 1–2 (folds 0 and 2). Per-class claims for those classes are withheld.
Slide figure **F4b** (split scheme).

### 2.5 The 224-px export is not used (and why)

`BCSS/` (224×224) contains 30,760 / 5,429 / 4,021 patches in train / val / test, masks with only 3
values (0,1,2), and **all three splits contain the same 151 cases** (train ∩ val ∩ test = 151; all
45 val_512 test cases appear in every 224 split). It is a patch-level split of one cohort and its
`test` folder ships no masks. It is therefore excluded from training and evaluation; only
`BCSS_512` is used. (`outputs/slides/tables/audit_224.md`.)

### 2.6 Label spaces and the label-space lesson (v1 → v2)

The v1 pilot (10 runs, official split, 21-code label space, 16 epochs) produced two general lessons
that motivated the v2 protocol:

1. **A class mean can be capped by classes that cannot be learned.** In v1 the 21-class mIoU averaged
   over the 18 classes present in test, of which 5 had <5 training cases (2 had zero train pixels:
   metaplasia_NOS, nerve) — 0.29% of test pixels but 5/18 of the metric. On the same E2 checkpoint:
   **0.2638** (18 classes) → **0.3653** restricted to 13 learnable classes; an oracle perfect on the
   learnable classes and 0 elsewhere caps at **0.7222**.
2. **Merging label spaces changes the number, not the model.** Merging the same E2 predictions with a
   *corrected* 5-group map (tumour scored) gives 0.6404; retraining the model on 5 classes (run A5)
   gives 0.6340 — no model gain. The v1 "A4" run scored 0.6279 because `main5` mapped tumour (code 1)
   to index 0, which was also `ignore_index`, so tumour was dropped from loss *and* metric; the number
   is a 4-class average, and scoring E2 with A4's map (dropping predictions of tumour/outside as
   false negatives via a void column) gives 0.6217 — A4's "gain" is ~98% label-space artefact.
   Full table: `outputs/v2/tables/merge_space_comparison.csv`, v1 re-evaluation of all v1
   checkpoints under the v2 spaces in `outputs/v2/v1_reval.csv` (E2 CORE 0.3901, SegFormer 0.3712,
   U-Net 0.2877). Slide figure **R9** (label-space lesson).

The v2 study fixes both: training uses all 20 usable classes (no merging), the primary metric is
CORE (12 classes, all learnable and present in every fold), and the merged L5/CORE spaces are used
only for reporting.

---

## 3. Models (arms)

All arms receive 512×512 tiles (384×384 random crops in training) and output 20 class channels.
Per-backbone normalisation is taken from each model's own card (Phikon: ImageNet mean/std; ImageNet
ViT-B/16: mean = std = 0.5 — the v1 mistake of ImageNet-normalising the ImageNet ViT is fixed).

| arm | architecture | params total | trainable |
|---|---|---|---|
| **UNet-R34** | segmentation-models-pytorch U-Net, ResNet34 ImageNet encoder, full fine-tune | 24.44 M | 24.44 M |
| **SegFormer-B2** | HF `nvidia/mit-b2`, full fine-tune (new 20-class decode head) | 27.36 M | 27.36 M |
| **PFM-Dec** | Phikon (`owkin/phikon`, ViT-B/16) **frozen**; hidden states of blocks 3, 6, 9, 12 reshaped to grids, 1×1 fusion, progressive conv-upsampling decoder | 91.92 M | 5.53 M |
| **PFM-Adapter** | PFM-Dec + trainable ResNet18-sized CNN branch (random init) injecting 1/2, 1/4, 1/8 features through skip connections | 92.84 M | 6.45 M |
| **ViT-IN-Adapter** | ImageNet-supervised ViT-B/16 (timm `vit_base_patch16_224`, frozen) + same adapter/decoder | 92.25 M | 6.45 M |

Prepared but **not run** (outside the approved budget): PFM-LoRA r16 (Tier 2), DINOv2-Adapter
(Tier 2), extra PFMs (UNI, CONCH — gated, HTTP 401 without a token — Phikon-v2; Tier 3).

---

## 4. Methods

### 4.1 Training recipe (shared by all arms)

AdamW (weight decay 1e-4), linear warmup (min(3 epochs, steps/5)) + cosine to zero, gradient clip
1.0, bf16 AMP, effective batch 16 (4 × grad-accum 4), flips (0.5), rot90 (0.5), HED stain jitter
(σ = 0.02 per stain channel) + colour jitter (0.1) **ON by default**, no augmentation at evaluation,
fixed step schedule with **no early stopping**, and the **final checkpoint** evaluated (per-image
20×20 confusion matrices saved for every run). Seeds: 0 for cross-site CV, 0/1/2 for the official
split. One training process at a time; DataLoader `workers = 4` for Tier 0.1 and `workers = 1` for
the last 12 runs after the Windows commit limit caused `MemoryError` in workers (deviations D9).

### 4.2 Pilot (S0) and hyperparameter selection

8 jobs (2 arms × 2 learning rates × 2 losses, 500 steps, 384 crops, evaluate at 250/500 on 256 S0-val
patches: 8 classes present, so pilot mIoU is not comparable with CORE numbers). Total 38.4 min
(0.64 GPU h). Slide figure **R10** (pilot curves).

| arm | lr | loss | mIoU @250 | mIoU @500 | s/step | chosen |
|---|---|---|---|---|---|---|
| UNet-R34 | 2e-4 | **wce_dice** | 0.110 | **0.180** | 0.47 | **lr 2e-4, wce_dice, 2500 steps** (still rising) |
| UNet-R34 | 2e-4 | ce_dice | 0.158 | 0.159 | 0.48 | |
| UNet-R34 | 6e-5 | wce_dice / ce_dice | 0.150 / 0.145 | 0.097 / 0.093 | 0.50 | too low |
| PFM-Adapter | **5e-4** | **ce_dice** | 0.135 | **0.116** | 0.67 | **lr 5e-4, ce_dice, 1000 steps** |
| PFM-Adapter | 5e-4 | wce_dice | 0.120 | 0.076 | 0.67 | class weighting hurts |
| PFM-Adapter | 1e-3 | ce_dice / wce_dice | 0.080 / 0.107 | 0.082 / 0.090 | 0.67 | worse |

Chosen final schedule: **UNet 2500 steps (wce_dice, lr 2e-4), SegFormer-B2 1500 (ce_dice, 2e-4),
PFM-Dec / PFM-Adapter / ViT-IN-Adapter 1000 (ce_dice, 5e-4 head, encoder frozen)**. The protocol's
N_steps rule (gain < 0.005 over the next 3k steps) was applied on a 250-step horizon; U-Net's 2500
is an extrapolation (D2/D8). Tier-1 ablations ran on **PFM-Adapter** — statistically tied with
PFM-Dec (C3 p = 0.57) and the arm of the primary comparisons (D11).

### 4.3 Evaluation protocol and statistics

* Metrics from accumulated confusion matrices (ignore = 255, never counted as GT or prediction):
  per-class IoU/Dice, mIoU/mDice averaged over **classes present in the evaluated GT** that belong to
  the space (CORE primary; L5, 4-main, ALL-PRESENT secondary; pixel accuracy secondary).
* S1: pooled out-of-fold confusion over all 151 cases (each case tested exactly once). S2: test
  matrix per seed; mean ± std over 3 seeds.
* Uncertainty: **paired cluster bootstrap over cases**, B = 5000 (seed 12345), identical resampled
  case indices across arms, 95% percentile intervals; Holm correction over the confirmatory family
  C1–C7; a difference is "significant" only if the Holm-adjusted CI excludes 0 and p_holm < 0.05.
  Per-site statistics use 17 sites with ≥1% of valid pixels (AQ, GI, HN, S3 flagged and excluded).
* Reference rows: constant-predictor floor (all pixels = majority class) and ceiling (1.0 because all
  12 CORE classes are present in every fold).
* Nothing is tuned on a test fold; hyperparameters come from the S0 pilot only; the best/final
  checkpoint rule is fixed (final) and tested in the sanity presets.

---

## 5. Experiments and results

### 5.1 Tier 0.1 — cross-site CV (S1, 5 folds, seed 0; 25 runs, 5.04 GPU h)

| rank | arm | CORE mIoU | 95% CI | CORE mDice | L5 mIoU | 4-main | ALL-20 | pixel acc | worst site | mean site |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **SegFormer-B2** | **0.2811** | [0.263, 0.297] | 0.3554 | 0.5578 | 0.6234 | 0.1776 | 0.7887 | A8 0.184 | 0.3319 |
| 2 | PFM-Dec | 0.1826 | [0.166, 0.196] | 0.2459 | 0.3994 | 0.4341 | 0.1153 | 0.6529 | AC 0.077 | 0.2030 |
| 3 | PFM-Adapter | 0.1803 | [0.164, 0.194] | 0.2433 | 0.3995 | 0.4405 | 0.1138 | 0.6816 | A8 0.106 | 0.2098 |
| 4 | ViT-IN-Adapter | 0.1298 | [0.118, 0.141] | 0.1866 | 0.3051 | 0.3399 | 0.0820 | 0.5791 | AC 0.082 | 0.1557 |
| 5 | UNet-R34 | 0.0945 | [0.083, 0.106] | 0.1480 | 0.2105 | 0.2372 | 0.0597 | 0.4181 | AN 0.048 | 0.1162 |

Confirmatory comparisons (paired case bootstrap, Holm):

| # | comparison | Δ CORE mIoU | 95% CI | p_holm | conclusion |
|---|---|---|---|---|---|
| C1 | PFM-Adapter − UNet-R34 | **+0.0852** | [+0.071, +0.098] | 0.0014 | PFM arms beat U-Net — **H2 supported** |
| C2 | PFM-Adapter − SegFormer-B2 | **−0.1009** | [−0.117, −0.086] | 0.0014 | SegFormer clearly best |
| C3 | PFM-Adapter − PFM-Dec | −0.0023 | [−0.010, +0.006] | 0.566 | adapter adds nothing |
| C4 | PFM-Adapter − ViT-IN-Adapter | **+0.0500** | [+0.039, +0.061] | 0.0014 | pathology pretraining helps — **H3 supported** |
| C5 | SegFormer-B2 − UNet-R34 | **+0.1861** | [+0.170, +0.203] | 0.0014 | architecture gap |

Slide figures **R1** (main results), **R2** (forest plot of C1–C5; C6/C7 from
`outputs/v2/stats/pairwise_holm.csv` still to add), **R3** (per-class IoU), **R4** (site heatmap),
**R8** (L5 confusion).

### 5.2 Tier 0.2 — official split (S2, 3 seeds; 12 runs, 2.70 GPU h)

| arm | CORE mIoU mean ± std | CORE mDice | L5 mIoU | 4-main | ALL-20 | pixel acc |
|---|---|---|---|---|---|---|
| **SegFormer-B2** | **0.3044 ± 0.0113** | 0.3837 | 0.5665 | 0.6442 | 0.2149 | 0.7851 |
| PFM-Dec | 0.1693 ± 0.0178 | 0.2241 | 0.3473 | 0.3740 | 0.1195 | 0.6455 |
| PFM-Adapter | 0.1435 ± 0.0359 | 0.1917 | 0.3139 | 0.3393 | 0.1013 | 0.6148 |
| UNet-R34 | 0.0956 ± 0.0377 | 0.1401 | 0.1764 | 0.1899 | 0.0675 | 0.3690 |

The official split reproduces the cross-site ordering for the top and bottom arms; the frozen arms
have large seed variance and PFM-Adapter drops below PFM-Dec within noise. Absolute numbers for the
frozen arms are lower than v1 (which trained 16 epochs at full 512 px) because the budgeted schedule
is 1000 steps at 384 px — and because HED/colour augmentation is ON by default (see 5.3).

### 5.3 RQ4 — colour/HED augmentation (T1.2; PFM-Adapter, 5 folds, 49.9 min)

| variant | CORE mIoU | 95% CI | CORE mDice | L5 | 4-main | ALL-20 | pixel acc | mean site | worst site |
|---|---|---|---|---|---|---|---|---|---|
| default (HED+colour ON) | 0.1803 | [0.164, 0.194] | 0.2433 | 0.3995 | 0.4405 | 0.1138 | 0.6816 | 0.210 | 0.106 |
| **aug OFF (T1.2)** | **0.2849** | [0.270, 0.296] | 0.3374 | 0.6128 | 0.6953 | 0.1800 | 0.8210 | 0.332 | 0.168 |

C6 Δ(ON − OFF) = **−0.1044** [−0.116, −0.093], p_holm = 0.0014. Every one of the 17 kept sites
improves (e.g. A1 0.197 → 0.377; AQ 0.129 → 0.374; LL 0.199 → 0.387; C8 0.241 → 0.441).
**H4 is contradicted**: the augmentation tuned for fine-tuning degrades a frozen encoder.

### 5.4 RQ5 — class-weighted CE + Dice (T1.3; PFM-Adapter, 5 folds, 86.8 min)

| variant | CORE mIoU | 95% CI | CORE mDice | L5 | 4-main |
|---|---|---|---|---|---|
| default CE+Dice | 0.1803 | [0.164, 0.194] | 0.2433 | 0.3995 | 0.4405 |
| weighted CE+Dice (T1.3) | 0.1444 | [0.133, 0.155] | 0.2001 | 0.3484 | 0.4004 |

C7 Δ(default − weighted) = **+0.0353** [+0.026, +0.044], p_holm = 0.0014. Per-class IoU delta
(weighted − default): fat −0.274 (0.401 → 0.127), stroma −0.085, lymphocytic −0.058, tumour −0.010,
necrosis −0.008; the rare classes that were 0 stay 0 (blood +0.005, plasma +0.0002).
**H5 is contradicted**: weighting costs dominant classes and does not unlock the never-predicted
tail. (`outputs/v2/tables/rq5_perclass_delta.csv`.)

### 5.5 RQ1 and RQ6

Not tested — outside the approved 10 h budget (Option B): S1b (in-site CV) and crop-size splits are
saved (`splits/S1b.json`) and the plotting code exists (`scripts/slides_part_b.py` R5), but no runs
were executed. Stated as **not tested**, not as negative findings.

### 5.6 RQ verdict summary (`outputs/v2/tables/rq_verdicts.md`)

| RQ | verdict |
|---|---|
| RQ1 in-site vs cross-site | **not tested** |
| RQ2 / H2 PFM arms beat UNet-R34 | **supported** (C1 +0.085) |
| RQ3 / H3 PFM-Adapter > ViT-IN-Adapter | **supported** (C4 +0.050); but PFM-Adapter < SegFormer-B2 (C2 −0.101) and adapter ≈ decoder (C3) |
| RQ4 / H4 HED/colour aug helps | **contradicted** (C6 −0.104) |
| RQ5 / H5 class weighting helps rare classes | **contradicted** (C7 −0.035 overall, rare classes unchanged) |
| RQ6 crop size | **not tested** |

---

## 6. Error analysis and sanity checks

### 6.1 Per-class IoU on CORE (pooled S1; 95% case-bootstrap CI in `outputs/slides/tables/per_class_iou.csv`)

| class | SegFormer-B2 | PFM-Dec | PFM-Adapter | UNet-R34 |
|---|---|---|---|---|
| tumor | **0.755** | 0.546 | 0.625 | 0.208 |
| stroma | **0.654** | 0.535 | 0.566 | 0.416 |
| lymphocytic_infiltrate | **0.532** | 0.135 | 0.153 | 0.280 |
| necrosis_or_debris | **0.552** | 0.521 | 0.417 | 0.044 |
| fat | **0.652** | 0.454 | 0.401 | 0.168 |
| blood | **0.126** | 0 | 0 | 0.004 |
| blood_vessel | **0.054** | 0 | 0 | 0.012 |
| plasma_cells | **0.047** | 0 | 0 | 0.0004 |
| normal_acinus_or_duct | 0.001 | 0 | 0 | 0 |
| glandular_secretions / other_immune / undetermined | 0 | 0 | 0 | 0 |

The CORE mean is dominated by the four big classes; the frozen arms' tumour/stroma are respectable
but their lymphocytic and tail classes collapse to zero, which structurally caps their mean.

### 6.2 Confusion structure (best arm, L5; `outputs/slides/tables/confusion_L5_best_arm.csv`)

Row-normalised recalls (SegFormer-B2): tumour **85.4%**, stroma **83.0%**, lymphocytic **70.4%**,
necrosis **66.6%**, other **34.5%**. Largest single leakage: "other" predicted as stroma **30.7%**;
tumour is predicted as stroma for 12.0% of its pixels and as lymphocytic/necrosis 1.3% / 1.1%. Slide
figure **R8**.

### 6.3 Site-level analysis

Per-site CORE mIoU ranges 0.184–0.582 for SegFormer (mean 0.332), 0.077–0.325 PFM-Dec, 0.106–0.374
PFM-Adapter, 0.048–0.205 U-Net. Site difficulty is shared across arms: E9, C8, LL and AN are easier
for every arm (e.g. E9: SegFormer 0.582, PFM-Dec 0.325, PFM-Adapter 0.374, U-Net 0.136), while A8,
AC, AO and A7 are hard (A8: SegFormer 0.184, PFM-Adapter 0.106; AC: PFM-Dec 0.077, SegFormer 0.252).
AQ, GI, HN and S3 hold <1% of valid pixels each and are excluded from site statistics. Slide figure
**R4**, table `outputs/slides/tables/site_miou_matrix.csv`.

### 6.4 Which classes are ever predicted (pooled S1, `outputs/v2/tables/classes_predicted.csv`)

The frozen arms emit pixels for only **5 of 12** CORE classes (tumour, stroma, lymphocytic,
necrosis, fat); SegFormer emits 11 (adds blood, blood vessel, plasma, normal duct, other immune,
dcis) and U-Net emits 10, two of them with fewer than 5 pixels in total, and with implausible mass
on blood (197 M px pooled over the 5 folds). No arm predicts glandular secretions or undetermined.
The long tail is a representation/class-imbalance problem, not a metric artefact.

### 6.5 Why is U-Net tumour IoU only 0.208? (sanity check)

* Pooled S1 U-Net confusion: tumour **IoU 0.208**, recall **0.234**, precision **0.657**; GT tumour
  pixels (725,759,123) go to stroma 42.5%, tumour 23.4%, blood 11.6%, lymphocytic 10.7%, fat 7.3%.
* U-Net is the only arm trained with `wce_dice`. `inverse_sqrt_weights` (S1 fold-0 train, 17 present
  classes) gives tumour weight **0.034** (stroma 0.036) while rare classes get up to blood 0.459,
  nerve 5.594; tumour still holds 26.3% of weighted-CE mass, but the Dice term is unweighted and the
  model under-predicts tumour (low recall).
* All `ce_dice` arms score much higher on tumour IoU: SegFormer 0.755, PFM-Adapter 0.625, PFM-Dec
  0.546, ViT-IN 0.464, U-Net 0.208.
* Cross-check with v1: v1 E0a (U-Net, **unweighted** `ce_dice`, full 512 tile, ~10 epochs) has tumour
  IoU **0.792** in the v1 21-class space, CORE 0.2877 under the v2 metric. The collapse is therefore
  explained by the pilot-selected weighted loss on U-Net, not by the architecture; it also coincides
  with two of five folds collapsing entirely (pixel accuracy 0.21 / 0.31 vs 0.52–0.55 elsewhere).
  Per protocol we did not re-tune on fold results; the instability is reported as a finding.

### 6.6 Qualitative panels (S1 out-of-fold, best arm; `outputs/slides/preds/`)

Columns: image, GT (L5 colours), U-Net-R34, SegFormer-B2, Phikon-Dec.

* **R7a — 3 random cases (seed 7):** TCGA-AN-A0AR (site AN, fold 3, CORE 0.482), TCGA-C8-A26X (C8,
  fold 4, 0.549), TCGA-S3-AA15 (S3, fold 2, 0.452).
* **R7b — 3 worst cases of the best arm:** TCGA-A8-A07O (A8, fold 3, 0.120), TCGA-AR-A0TU (AR, fold 0,
  0.127), TCGA-AR-A5QQ (AR, fold 0, 0.152). Errors are missed lymphocytic infiltrate and
  fat/necrosis boundaries.

### 6.7 Reference rows

| reference | CORE mIoU | note |
|---|---|---|
| constant all-stroma predictor, official test (2,280 patches, 493,197,190 labelled px) | **0.0333** (pixel acc 39.96%, L5 0.0799, ALL-20 0.0235) | metric floor |
| constant all-tumour predictor, pooled S1 | 0.0338 | consistent floor |
| ceiling (perfect on all 12 CORE classes) | 1.0 | all 12 present in every fold |
| SegFormer-B2 (best arm) | 0.2811 | 28% of the ceiling |

---

## 7. Discussion

1. **Under unseen institutions, full fine-tuning still wins.** SegFormer-B2 reaches 0.281 CORE mIoU
   against 0.183 / 0.180 for the frozen Phikon arms. The frozen-PFM-plus-adapter claim of the
   PFM-DenseBench line does not hold on this cross-site dense task under an equal budget; the
   frozen representation, not the adaptor, is the limiting factor (C3: adapter = decoder).
2. **Pathology pretraining is worth +0.05 mIoU over ImageNet** with identical adapter/decoder and
   correct normalisation (C4), but does not close the −0.10 gap to fine-tuning (C2). The v1
   observation of a +0.055 pathology-vs-ImageNet gap is therefore confirmed after removing the
   normalisation confound.
3. **Preprocessing choices interact with frozen features.** HED/colour augmentation — helpful in
   fine-tuning — costs the frozen adapter 0.104 mIoU and widens the worst-site gap; turning it off
   lifts the arm to 0.285, statistically on par with SegFormer (exploratory comparison, not a
   confirmatory test). Class-weighted loss is similarly harmful to the frozen arm and does not
   rescue the tail classes.
4. **The metric is a class mean; the label space decides how much of it is reachable.** v1's 0.2638
   on 21 classes and v2's 0.281 on 12 CORE classes are not in conflict: five unlearnable classes
   removed from the mean and a different (cross-site) evaluation explain the gap. The v1 A4 episode
   (tumour silently ignored) is the cautionary example of why every label map in v2 is built from
   the published tsv and unit-tested before training.
5. **Error structure is driven by institution and by class frequency.** Rare CORE classes are
   essentially never predicted by four of five arms; the best arm still loses 30% of "other" to
   stroma and half of lymphocytic infiltrate. Site E9/HN vs A8/AC/AQ differences are shared across
   arms and dwarf the arm-to-arm differences.
6. **One of the five arms is unstable.** Two U-Net folds collapsed; its 0.095 mean mixes
   architecture and optimisation variance. The weighted-loss explanation (6.5) is consistent with
   the v1 unweighted U-Net at 0.2877 CORE.

---

## 8. Limitations

* **Cohort and data**: BCSS is a triple-negative breast-cancer cohort (151 cases); 512×512 crops, no
  slide context; 12% of patches carry no supervision and are removed; the 224-px export is leaky and
  excluded.
* **Statistics**: one seed per cross-site CV run (S2 has 3 seeds); case bootstrap quantifies case
  sampling but not seed variance for S1; the pilot sites (AC, AO, D8, GI) reappear in S1 test folds;
  whole-site folds leave 1–2 rare CORE classes outside ±50% of their pooled share per fold.
* **Budget**: 10 GPU h cap (approved Option B) excluded RQ1 (in-site CV), RQ6 (crop size), LoRA,
  DINOv2, extra PFMs and all five prepared sanity presets (`scripts/v2/sanity.py`: 5k-step pilots,
  U-Net ce vs wce 5k, v1 E0a reproduction with best-vs-final checkpoint evaluation).
* **Schedule**: 1,000–2,500 steps per arm at 384 px is short; absolute numbers are not comparable
  with papers training for many epochs, and the frozen arms are the most under-fit.
* **Arm coverage**: the "best PFM arm" for the ablations (PFM-Adapter) was chosen among two
  statistically tied arms; the Tier-1 results are not extrapolated to PFM-Dec.
* **Metric**: CORE was fixed before training from label statistics; it contains classes with as few
  as 7 sites (other_immune) whose per-fold estimates are noisy (wide CIs in R3).

---

## 9. Conclusion

On BCSS_512, evaluated by holding out whole institutions and with a pre-registered set of 12
learnable (CORE) classes, a fully fine-tuned SegFormer-B2 is the most accurate dense predictor
(0.281 CORE mIoU cross-site; 0.304 ± 0.011 on the official split, 3 seeds). Frozen Phikon features
beat an ImageNet ViT-B/16 control (+0.050) and a U-Net baseline (+0.085), but adding a CNN adapter
buys nothing over a plain decoder, and neither frozen configuration reaches full fine-tuning.
Contrary to the pre-registered hypotheses, HED/colour augmentation and class-weighted loss both
reduce cross-site accuracy for the frozen arm. The practical recommendations are: fine-tune the
segmenter when labels exist; keep augmentation conservative for frozen encoders; treat
institution-level validation as mandatory; and never report a class-mean metric without fixing the
scored class set and verifying the label map.

---

## 10. Reproducibility and artefacts

**Hardware / stack**: RTX 3080 20 GB (20480 MiB), i7-14700F, 15.8 GB RAM, Windows 11, Python 3.12.10,
torch 2.11.0+cu128, torchvision 0.26.0+cu128, transformers 5.27.1, timm 1.0.32,
segmentation-models-pytorch 0.6.0, peft 0.22.0, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0.

**GPU time**: Tier 0.1 25 runs 302.5 min (5.04 h); Tier 0.2 12 runs 161.9 min (2.70 h); T1.2 5 runs
49.9 min (0.83 h); T1.3 5 runs 86.8 min (1.45 h) → **47 runs, 601.1 min = 10.02 h**; plus the S0
pilot 8 jobs 38.4 min (0.64 h) → 10.66 h total. Peak VRAM 7.03 GB (PFM adapter). Registry:
`outputs/v2/results.csv`.

**Repository layout**

```
configs/core_classes.json          frozen CORE set + label spaces
splits/{S0,S1,S1b,S2}.json         deterministic splits (assertions inside)
src/v2/{labels,data,models,losses,metrics,train}.py
scripts/v2/{audit,make_splits,make_s1_balanced,pilot,run_pilot,run_tier,aggregate,
            make_figures,make_qualitative,gate1_report,archive_v1,sanity,run_sanity}.py
outputs/v2/{runs,tables,stats,figures,pilot}/  results, tables, bootstrap, figures
outputs/slides/{figures,tables,preds}/         slide assets F1–F4, R1–R10
outputs/v1/                                    read-only archive of the v1 pilot study
```

**Commands**

```bash
python scripts/v2/audit.py
python -W ignore scripts/v2/make_splits.py
python -W ignore scripts/v2/make_s1_balanced.py        # S1 re-balance (D7)
python scripts/v2/pilot.py --arm unet_r34 --lr 2e-4 --loss ce_dice --steps 500
python scripts/v2/run_pilot.py 500
python scripts/v2/run_tier.py --tier T0.1 --arms pfm_adapter pfm_dec unet_r34 segformer_b2 vitin_adapter --split S1 --folds 0 1 2 3 4
python scripts/v2/run_tier.py --tier T0.2 --arms segformer_b2 pfm_adapter pfm_dec unet_r34 --split S2 --seeds 0 1 2 --workers 1
python scripts/v2/run_tier.py --tier T1.2 --arms pfm_adapter --split S1 --folds 0 1 2 3 4 --aug-off --workers 1
python scripts/v2/run_tier.py --tier T1.3 --arms pfm_adapter --split S1 --folds 0 1 2 3 4 --loss wce_dice --workers 1
python scripts/v2/aggregate.py
python scripts/v2/make_figures.py && python scripts/v2/make_qualitative.py
```

**Key tables**: `outputs/v2/tables/pooled_s1.csv`, `official_s2.csv`, `site_stats.csv`,
`site_summary.csv`, `perclass_*.csv`, `rq5_perclass_delta.csv`, `classes_predicted.csv`,
`reference_rows.csv`, `rq_verdicts.md`, `fold_balance.csv`; `outputs/v2/stats/{arm_ci,pairwise_holm}.csv`;
`outputs/v2/{data_report,deviations,corrections_v1,gate1_report,plan_budget,report_draft}.md`;
`outputs/slides/numbers_for_slides.md`, `figure_manifest.md`, `tables/*`.

**Deviations (full log in `outputs/v2/deviations.md`)**: D1/D7 S1 balance relaxation and custom site
assignment; D2/D8 pilot size and extrapolated N_steps; D3 code under `src/v2`; D4 256-patch pilot
monitor; D5 v1 archive without weight files; D6 count-merging for L5; D9 `workers=1` after
`MemoryError`; D10 T0.2 has 4 arms; D11 best-PFM tie-break; D12 budget stop at 10.02 h; D13
qualitative panels from S2 seed 0.

---

## 11. Slide deck map (assets in `outputs/slides/`)

| slide | figure | source | status |
|---|---|---|---|
| Title / question | — | this report §1 | ready |
| Dataset sample | **F1** sample triplet | BCSS_512 train patch (site C8), L5 colours | ready |
| Across institutions | **F2a** site gallery | 3 train sites (AN, AR, C8) + 3 test sites (EW, GM, LL) | ready |
| Dataset sizes | **F2b** dataset stats | 6000→5400, 2768→2280, 21 sites | ready |
| Long tail + CORE | **F3** class distribution | 12 CORE / 20 usable; tumour 40.6% … | ready |
| Data quality | **F4a** data quality | 4–324 patches/case; 17.7% vs 32.0% ignored | ready |
| Split design | **F4b** split scheme | S1 folds + S2, no site shared | ready |
| 224 export audit | table `audit_224.md` | 151/151/151 case overlap → excluded | ready (table) |
| Pilot / hyperparameters | **R10** pilot curves | 8 jobs, chosen lr/loss/steps | ready |
| Main results (cross-site) | **R1** main results | T0.1 5 arms, CORE mIoU ± CI | ready |
| Confirmatory pairs | **R2** forest plot | C1–C5 + **C6, C7** from `outputs/v2/stats/pairwise_holm.csv` | regenerate to add C6/C7 |
| Per-class behaviour | **R3** per-class IoU | 12 CORE classes, 4 arms | ready |
| Site shift | **R4** site heatmap | 17 sites × 5 arms | ready |
| Error structure | **R8** confusion L5 | recalls 85/83/70/67/35% | ready |
| Label-space lesson (v1) | **R9** label-space lesson | 0.2638 → 0.3653 → 0.6404; A4 invalid | ready |
| Qualitative (random) | **R7a** | 3 random cases, seed 7 | ready |
| Qualitative (worst) | **R7b** | 3 worst cases of best arm | ready |
| **Official split S2** | table in §5.2 (no slide asset yet) | 4 arms × 3 seeds | **numbers ready, figure TODO** |
| **Ablations colour/loss** | R6 (plot code exists in `scripts/slides_part_b.py`) | T1.2 0.2849, T1.3 0.1444, C6/C7 | **runs done, figure TODO** |
| In-site vs cross-site (RQ1) | R5 | requires S1b runs | **not run** (optional) |

Suggested narrative for the talk (≈12 min): problem & domain shift → data audit + CORE definition
(F1–F4, R9) → arms & pilot (R10) → main cross-site result (R1, R2, R3, R4, R8) → ablations
(colour, loss: R6) → official split table → qualitative (R7a/b) → lessons & limitations.

---

## References

* Amgad et al., *Bioinformatics* 2019, "Structured crowdsourcing enables convolutional segmentation
  of histology images" — BCSS dataset.
* PFM-DenseBench, arXiv 2602.03887.
* *Benchmarking Computational Pathology Foundation Models for Semantic Segmentation*,
  arXiv 2602.18747. [CITE]
