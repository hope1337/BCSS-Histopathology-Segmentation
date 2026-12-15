# Gate 1 report — Phase 0 + Phase 1 (pilot) — STOP POINT

Nothing beyond the pilot has run. This document asks for a decision on the tier plan
(`plan_budget.md`) before Tier 0 starts.

Everything here comes from `scripts/v2/*.py`; tables in `outputs/v2/tables/`, figures in
`outputs/v2/figures/`. v1 is archived read-only in `outputs/v1/`.

## 1. Phase 0 in one paragraph

8768 patches, 151 cases, 21 sites; `train_512` 6000/106/15 and `val_512` 2768/45/6 with **zero case
and zero site overlap** → the official split is leave-institution-out. 1088 patches (12.3%) are 100%
`outside_roi` and are dropped from every split. Valid codes = 20 (all codes except `outside_roi` and
`exclude`), `ignore_index=255`; **CORE = 12 classes** present in ≥8 cases and ≥4 sites, frozen in
`configs/core_classes.json` before training. All six label-space unit tests pass, and every v1
checkpoint was re-scored under the new spaces (`v1_reval.csv`: E2 0.3901 CORE, SegFormer 0.3712,
UNet 0.2877, ranking unchanged). One factual correction: `dcis` (code 20) is **not** absent — it
occurs in one val case. Details: `outputs/v2/data_report.md`, `deviations.md`, `corrections_v1.md`.

## 2. Splits

| split | method | folds | test cases/fold | test sites/fold | site overlap |
|---|---|---|---|---|---|
| S0 | site holdout from `train_512` (sites AC, AO, D8, GI) | 1 | 27 | 4 | 0 |
| S1 | custom assignment of 21 sites to 5 folds (greedy + local search, 40 restarts) | 5 | 23–42 | 3–5 | 0 |
| S1b | `StratifiedGroupKFold(group=case)`, seed 0 | 5 | 30–31 | 10–17 | by design |
| S2 | official train/val | 1 | 45 | 6 | 0 |

S1 fold composition (whole sites):

| fold | test sites | test cases | test patches |
|---|---|---|---|
| 0 | A7, AR, E9, GM, HN | 31 | 1308 |
| 1 | AC, E2, LL | 25 | 1136 |
| 2 | AO, D8, OL, S3 | 30 | 1804 |
| 3 | A1, A8, AN, AQ, EW | 23 | 1173 |
| 4 | A2, BH, C8, GI | 42 | 2259 |

**Coverage holds everywhere**: every CORE class has ≥5 training sites and ≥9 training cases in
every fold (floors were 2 sites / 4 cases), so no class is unlearnable in any fold.

**Pixel-share balance does not fully hold (honest limitation).** After the protocol's relaxation
cascade (min sites 3→2, tolerance ±50%→±100%, then a share waiver for classes with pooled share
<0.5%), the best assignment still puts 1–2 rare CORE classes per fold outside ±50% of the pooled
share: `glandular_secretions` (0.44/1.91/0.39 in folds 0/2/3), `other_immune_infiltrate`
(2.03/0.20/0.41), `undetermined` (0.03), `normal_acinus_or_duct` (0.43/1.54). All violations are
classes with ≤1.7% of pool pixels; the four dominant classes (tumour, stroma, lymphocytic, necrosis)
are within 0.85–1.14 in every fold. This is a property of the data (rare classes live in 1–3 sites),
not of the search: sklearn's `StratifiedGroupKFold` gave 3–5 violations per fold, this custom
assignment gives 1–2. Consequence for the analysis: per-class IoU of those rare classes will be
fold-noisy, so the plan reports per-class CIs and never makes a claim about a single rare class.
Full table: `outputs/v2/tables/fold_balance.csv`.

## 3. Pilot (S0) results

8 jobs, 500 steps each, 384 crop, batch 4 × accum 4, bf16, eval at 250/500 on 256 S0-val patches
(8 classes present → **pilot mIoU is not comparable with CORE numbers**).

| arm | lr | loss | mIoU @250 | mIoU @500 | gain 250→500 | s/step | peak GB |
|---|---|---|---|---|---|---|---|
| unet_r34 | 2e-4 | **wce_dice** | 0.1104 | **0.1795** | **+0.069** | 0.474 | 2.28 |
| unet_r34 | 2e-4 | ce_dice | 0.1582 | 0.1589 | +0.001 | 0.479 | 2.28 |
| unet_r34 | 6e-5 | wce_dice | 0.1499 | 0.0965 | −0.053 | 0.473 | 2.28 |
| unet_r34 | 6e-5 | ce_dice | 0.1448 | 0.0932 | −0.052 | 0.502 | 2.28 |
| pfm_adapter | **5e-4** | **ce_dice** | 0.1345 | **0.1161** | −0.018 | 0.673 | 6.30 |
| pfm_adapter | 5e-4 | wce_dice | 0.1204 | 0.0764 | −0.044 | 0.673 | 6.30 |
| pfm_adapter | 1e-3 | wce_dice | 0.1070 | 0.0898 | −0.017 | 0.670 | 6.30 |
| pfm_adapter | 1e-3 | ce_dice | 0.0803 | 0.0815 | +0.001 | 0.672 | 6.30 |

Reading (`outputs/v2/figures/pilot_curves.png`):

* **UNet-R34 is not converged at 500 steps** (gains +0.069 between 250 and 500 with the best
  setting); 6e-5 is clearly too low (−0.05 after 250). → lr **2e-4**, loss **wce_dice**.
* **PFM-Adapter peaks at 250 and decays**: 1e-3 is worse than 5e-4 at both points, and class
  weighting *hurts* the frozen arm (−0.044). → lr **5e-4**, loss **ce_dice**.
* Peak memory 6.3 GB (PFM-Adapter) and 2.3 GB (UNet) — both fit comfortably; batch 4 × accum 4 is
  not memory-limited.

Chosen hyperparameters (written to `configs/`):

| arm | lr (head / encoder) | loss | N_steps | basis |
|---|---|---|---|---|
| UNet-R34 | 2e-4 / 2e-4 | wce_dice | **2500** | still rising at 500; extrapolated, capped by budget |
| SegFormer-B2 | 2e-4 / 2e-4 | ce_dice | **1500** | same family as UNet; not piloted (budget) — flagged |
| PFM-Dec | 5e-4 / frozen | ce_dice | **1000** | inherits PFM-Adapter family |
| PFM-Adapter | 5e-4 / frozen | ce_dice | **1000** | measured peak at 250, rounded up to 1k per rule |
| ViT-IN-Adapter | 5e-4 / frozen | ce_dice | **1000** | inherits PFM-Adapter family |
| PFM-LoRA (T2) | 5e-4 head / 2e-4 LoRA | ce_dice | 1000 | assumption, not piloted |
| DINOv2-Adapter (T2) | 5e-4 / frozen | ce_dice | 1000 | assumption, not piloted |

N_steps caveat: the protocol's rule ("3-point-smoothed gain <0.005 over the next 3k steps") cannot
be evaluated on a 500-step pilot; it was applied with a 250-step horizon and extrapolated. Every
tier run keeps the fixed schedule (no early stopping) and evaluates the final checkpoint.

## 4. Projected GPU hours (measured s/step; assumed for un-piloted arms)

| tier | runs | steps | h |
|---|---|---|---|
| T0.1 S1, 5 arms × 5 folds | 25 | 2500/1500/1000/1000/1000 | **5.5** (+~10% eval) |
| T0.2 S2, 3 arms × 3 seeds | 9 | as above | **2.3** |
| T1.1 S1b, 3 arms × 5 folds | 15 | 2500/1500/1000 | 3.8 |
| T1.2 colour-off S1 | 5 | 1000 | 0.9 |
| T1.3 alt-loss S1 | 5 | 1000 | 0.9 |
| T1.4 seed variance, 2 folds × 3 seeds | 6 | 1000 | 1.1 |
| T2 LoRA + DINOv2 + crop + label + Macenko | 5+5+6+3+3 | 1000 | 4.8 |
| T3 extra PFMs (3 seeds, S2) | 12 | 1000 | 2.3 |
| **total** | **92** | | **≈22** |

The stated budget is **4 GPU hours**, so the full plan needs ~5.5× the budget. Three options:

* **Option A — stay at 4 h**: T0.1 at UNet 1200 / others 800 steps (3.6 h) + T0.2 with 1 seed
  (0.4 h). Yields RQ2/RQ3 at ~2–3 epochs, no RQ1/RQ4/RQ5, single seed, no CIs on seed noise.
* **Option B — 10 h (recommended)**: T0.1 as designed (5.5 h) + T0.2 with 3 seeds (2.3 h) + the two
  cheap Tier-1 A/Bs (colour 0.9 h, loss 0.9 h) ≈ 10.3 h. Covers RQ2, RQ3, RQ4 (partly), RQ5
  (partly) with real steps; RQ1 (in-site vs cross-site) and RQ6 dropped.
* **Option C — 22 h**: everything, including RQ1 and the extra PFMs.

Cut order if Option B is approved but runs over: T1.3 → T1.2 → (T0.2 seeds 3→2) — never T0.1 folds
or T0.2 seeds below 2.

## 5. Deviations applied so far

See `outputs/v2/deviations.md` (D1 fold acceptance cascade, D2 pilot size, D3 code layout under
`src/v2`, D4 256-patch pilot monitoring, D5 archive without weights, D6 count-merging).
Added after this report was drafted: **D7** — S1 was rebuilt with a custom site-assignment search
because sklearn's `StratifiedGroupKFold` could not satisfy the balance criterion; residual violations
are listed in §2 and accepted with the documented rationale.

## 6. Decision needed

1. Which budget option (A, B, or C)?
2. Any change to the arm list before Tier 0 (e.g. drop ViT-IN-Adapter to buy steps)?

Nothing will be trained until this is answered.
