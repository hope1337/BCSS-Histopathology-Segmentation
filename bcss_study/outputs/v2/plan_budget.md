# Tier plan and GPU budget

Assumes Option B (10 h) from `gate1_report.md` §4; Option A (4 h) is the fallback in §5.
Rules kept: one training process at a time, `num_workers <= 4`, resume from `last.pt`, skip finished
runs, never tune on a test fold, statistics from the training fold only.

## 1. Schedule (Option B, in execution order)

| order | id | split | arms | folds | seeds | steps | est. h |
|---|---|---|---|---|---|---|---|
| 1 | T0.1a | S1 | UNet-R34 | 5 | 0 | 2500 | 1.65 |
| 2 | T0.1b | S1 | SegFormer-B2 | 5 | 0 | 1500 | 1.25 |
| 3 | T0.1c | S1 | PFM-Dec | 5 | 0 | 1000 | 0.76 |
| 4 | T0.1d | S1 | PFM-Adapter | 5 | 0 | 1000 | 0.93 |
| 5 | T0.1e | S1 | ViT-IN-Adapter | 5 | 0 | 1000 | 0.93 |
| 6 | T0.2 | S2 | top-3 arms of T0.1 (+UNet if absent) | 1 | 0,1,2 | as above | 2.3 |
| 7 | T1.2 | S1 | best PFM arm, colour/HED **off** | 5 | 0 | 1000 | 0.9 |
| 8 | T1.3 | S1 | best PFM arm, alternative loss | 5 | 0 | 1000 | 0.9 |

Command shape (one run at a time, resumable):

```bash
python scripts/v2/run_tier.py --tier T0.1 --arm pfm_adapter --split S1 --folds 0 1 2 3 4 --steps 1000
```

`run_tier.py` (to be added before Phase 2) writes one `outputs/v2/runs/<tier>_<arm>_<split>f<fold>_s<seed>/`
per run, appends a row to `outputs/v2/results.csv`, and skips runs whose `metrics.json` exists.

## 2. What each tier buys

| tier | RQ | what it answers | statistical unit |
|---|---|---|---|
| T0.1 | RQ2, RQ3 | arm ranking on unseen sites; pathology vs ImageNet vs SSL pretraining | pooled out-of-fold confusion, cluster bootstrap over cases (paired) |
| T0.2 | RQ2, RQ3 | official-split numbers, exact reproduction of the published protocol | test confusion, seed mean ± std, case bootstrap |
| T1.2 | RQ4 | does colour/HED augmentation help cross-site? | paired case bootstrap on the 5 folds |
| T1.3 | RQ5 | does class-weighted CE + Dice help rare CORE classes? | per-class IoU deltas + paired bootstrap |

## 3. Statistical plan (fixed before any tier run)

* Primary metric: CORE mIoU on the **pooled out-of-fold** confusion matrix of S1 (S1b for RQ1,
  S2 test matrix for official numbers). Secondary: mDice, L5 mIoU, 4-main mIoU, ALL-PRESENT mIoU,
  per-class IoU/Dice with support, pixel accuracy.
* Uncertainty: cluster bootstrap over **cases**, B=5000, identical resampled case indices for all
  arms (paired); 95% percentile CI; Holm over C1–C7; per-case Wilcoxon as sensitivity; site-level
  bootstrap as sensitivity for the site-shift claim. "Significant" only if the Holm-adjusted CI
  excludes 0; otherwise "not distinguishable".
* RQ1 delta (in-site − cross-site) is computed on the same 151 cases with a paired case bootstrap.
* Site statistics: per-site mIoU for every arm; sites with <1% of valid pixels excluded (flagged).

## 4. Cut order if runs overrun

1. T1.3 (alternative loss) → 2. T1.2 (colour A/B) → 3. T0.2 seeds 3→2 → 4. T0.1 steps −20% for the
two frozen arms. Never: T0.1 folds, T0.2 below 2 seeds, or any tuning on a test fold.

## 5. Option A fallback (hard 4 h cap)

| order | id | split | arms | folds | seeds | steps | est. h |
|---|---|---|---|---|---|---|---|
| 1 | T0.1 | S1 | all 5 arms | 5 | 0 | UNet 1200, others 800 | 3.6 |
| 2 | T0.2 | S2 | top-3 | 1 | 0 | same | 0.4 |
| — | T1.* | — | — | — | — | — | dropped |

Consequence to state in the report: ~2–3 epochs per run, single seed, RQ1/RQ4/RQ5 "not tested",
and all CIs come from the case bootstrap only (no seed variance).

## 6. Reporting artefacts each tier must produce

`outputs/v2/results.csv` (one row per run: arm, split, fold, seed, steps, lr, loss, CORE mIoU/mDice,
L5, 4-main, ALL-PRESENT, minutes, peak GB, git hash), `outputs/v2/tables/*.csv` per comparison,
`outputs/v2/figures/*.png` (learning curves, per-site bars, confusion, qualitative panels), and
`outputs/v2/stats/{ci,holm}.csv` for the paired bootstraps.
