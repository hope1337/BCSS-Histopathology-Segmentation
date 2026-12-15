# SUMMARY — BCSS_512 v2 study (pre-registered protocol, Option B: 10 GPU h)

**What ran.** 47 training runs in **10.02 GPU h** on one RTX 3080 20 GB: Tier 0.1 — 5 arms × 5
cross-site folds (S1, whole sites held out, seed 0); Tier 0.2 — top-3 arms + UNet × 3 seeds on the
official split (S2); Tier 1 — colour/HED augmentation off (T1.2) and class-weighted loss (T1.3) on
the frozen PFM-Adapter arm (5 folds). **Not run** (outside Option B): RQ1 in-site vs cross-site CV,
RQ6 crop size, LoRA/DINOv2/extra-PFM tiers, multi-seed CV.

**Protocol.** Pool `BCSS_512`: 8768 patches, 151 TCGA cases, 21 sites; train 106 cases/15 sites and
val 45 cases/6 sites with zero case/site overlap (official split = leave-institution-out). 1088
all-`outside_roi` patches dropped everywhere; 20 usable classes, `ignore_index=255`. Primary metric:
**CORE mIoU** over 12 classes present in ≥8 cases and ≥4 sites (frozen before training); secondary:
CORE mDice, L5 (5-class) mIoU, 4-main, ALL-PRESENT (20-class), pixel accuracy. Uncertainty: paired
case bootstrap B=5000, 95% percentile CI; confirmatory C1–C7 Holm-corrected. Constant-predictor
floor 0.034; ceiling 1.0 (all 12 CORE classes present in every fold).

## Main table — pooled cross-site CV (S1, 151 cases, seed 0)

| arm | CORE mIoU | 95% CI | CORE mDice | L5 | 4-main | ALL-20 | pix acc |
|---|---|---|---|---|---|---|---|
| **SegFormer-B2** | **0.2811** | [0.263, 0.297] | 0.355 | 0.558 | 0.623 | 0.178 | 0.789 |
| PFM-Dec (Phikon frozen) | 0.1826 | [0.166, 0.196] | 0.246 | 0.399 | 0.434 | 0.115 | 0.653 |
| PFM-Adapter (+CNN adapter) | 0.1803 | [0.165, 0.194] | 0.243 | 0.400 | 0.441 | 0.114 | 0.682 |
| ViT-IN-Adapter (ImageNet) | 0.1298 | [0.118, 0.141] | 0.187 | 0.305 | 0.340 | 0.082 | 0.579 |
| UNet-R34 | 0.0945 | [0.083, 0.106] | 0.148 | 0.211 | 0.237 | 0.060 | 0.418 |
| **PFM-Adapter, aug OFF** (T1.2) | **0.2849** | [0.270, 0.296] | 0.337 | 0.613 | 0.695 | 0.180 | 0.821 |
| PFM-Adapter, weighted loss (T1.3) | 0.1444 | [0.133, 0.155] | 0.200 | 0.348 | 0.400 | 0.091 | 0.612 |

Official split S2 (3 seeds, mean ± std CORE mIoU): SegFormer **0.3044 ± 0.0113**, PFM-Dec
0.1693 ± 0.0178, PFM-Adapter 0.1435 ± 0.0359, UNet 0.0956 ± 0.0377.

Confirmatory comparisons (paired case bootstrap, Holm over C1–C7): C1 PFM-Adapter − UNet **+0.085**
[+0.071, +0.098] p=0.0014; C2 PFM-Adapter − SegFormer **−0.101** [−0.117, −0.086] p=0.0014;
C3 PFM-Adapter − PFM-Dec −0.002 [−0.010, +0.006] p=0.57; C4 PFM-Adapter − ViT-IN **+0.050**
[+0.039, +0.061] p=0.0014; C5 SegFormer − UNet **+0.186**; C6 aug ON − OFF **−0.104**
[−0.116, −0.093] p=0.0014; C7 default − weighted loss **+0.035** [+0.026, +0.044] p=0.0014.

## RQ verdicts (pre-registered)

| RQ | hypothesis | verdict |
|---|---|---|
| RQ1 | in-site CV exceeds cross-site CV by ≥0.05 | **not tested** (outside budget) |
| RQ2/H2 | PFM arms beat UNet-R34 cross-site | **supported** (C1 +0.085) |
| RQ3/H3 | PFM-Adapter > ViT-IN-Adapter | **supported** (C4 +0.050); but PFM-Adapter < SegFormer-B2 (C2 −0.101) |
| RQ4/H4 | HED/colour augmentation improves cross-site mIoU and worst-site | **contradicted** (C6 −0.104; worst site 0.106→0.168 without aug) |
| RQ5/H5 | class-weighted CE+Dice raises rare-class IoU at small cost | **contradicted** (C7: −0.035 overall; fat −0.274, stroma −0.085; unanswered rare classes stay 0) |
| RQ6 | crop size 256/384/512 | **not tested** (outside budget) |

## Key findings

1. **Full fine-tuning wins on unseen institutions.** SegFormer-B2 0.281 CORE mIoU beats every
   frozen arm; the adapter adds nothing over a plain decoder (C3 p=0.57); the frozen PFM arms emit
   pixels for only 5 of 12 CORE classes, which structurally caps their mean.
2. **Pathology pretraining helps over ImageNet but does not close the gap.** Same architecture and
   correct normalisation: Phikon-Adapter 0.180 vs ImageNet-ViT-Adapter 0.130 (+0.050, C4).
3. **Augmentation and loss choices interact with frozen features — both pre-registered "helpful"
   choices hurt.** Removing HED/colour jitter recovers +0.104 CORE mIoU on the frozen arm and
   improves all 17 sites; class-weighted loss costs −0.035 and makes dominant classes worse.
4. **Institution shift dominates the error structure.** Per-site mIoU ranges 0.18–0.58 for the best
   arm (mean 0.332, worst 0.184); the same sites rank the same way for every arm.
5. **The pilot-selected UNet recipe is unstable** (2/5 folds collapsed, pixel acc 0.21/0.31 vs
   0.52–0.55); its low mean mixes architecture and optimisation variance and is flagged, not
   re-tuned (hyperparameters come from the pilot only).

## Limitations

One seed per CV run (S1); official split has 3 seeds. Short schedules (1000–2500 steps, 384 crops).
Whole-site folds leave 3–5 test sites and 1–2 rare CORE classes outside ±50% of their pooled pixel
share per fold. Rare classes are never predicted by most arms. BCSS is a triple-negative cohort and
patches are 512×512 crops, not slides. Pilot sites (AC, AO, D8, GI) appear in S1 test folds. 10 GPU h
budget removed RQ1, RQ6 and all Tier 2/3 arms. Nothing was tuned on a test fold; every number comes
from `outputs/v2/results.csv` and the tables in `outputs/v2/tables/`, `outputs/v2/stats/`.
