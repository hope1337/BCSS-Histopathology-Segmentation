# BCSS semantic segmentation study

Reproducible pipeline for a semantic-segmentation study on the Kaggle **BCSS** patches
(`whats2000/breast-cancer-semantic-segmentation-bcss`, derived from Amgad et al. 2019),
testing four claims of the PFM-DenseBench line of work on H&E breast-cancer tissue:

1. a CNN adapter on a frozen pathology foundation model (PFM) is often the best adaptation,
2. model size is not predictive of dense-prediction quality,
3. LoRA rank saturates early,
4. input resolution matters.

Everything reported in `outputs/tables` and `outputs/figures` comes from runs executed by this
code; no number is copied from a paper.

## Data

Expected layout (``$BCSS_ROOT`` defaults to the folder containing this repo's parent):

```
<root>/BCSS_512/{train_512, train_mask_512, val_512, val_mask_512}
<root>/BCSS/{train, val, test, train_mask, val_mask}      # optional 224 sanity set
<root>/gtruth_codes_512.tsv
```

Verified facts (see `outputs/data_report.md`): 6000 train / 2768 val 512x512 RGB patches,
single-channel masks with codes 0-21, code 0 = `outside_roi` (ignored), 106 / 45 TCGA cases,
zero case overlap. `BCSS_512` has **no** test split, so the provided val split is used as
`test_final` and an internal validation split is carved out of `train_512`.

## Setup

```bash
python -m pip install -r requirements.txt
# optional: export HF_TOKEN=...   (not needed for Phikon; CONCH/UNI are gated)
export BCSS_ROOT="E:/Download Chrome/archive"     # Windows: set BCSS_ROOT=...
```

## Reproduce

```bash
python scripts/inspect_data.py --root "$BCSS_ROOT"   # Phase 0 -> outputs/data_report.md
python scripts/make_splits.py                        # -> outputs/splits.json (grouped by TCGA case)
python scripts/smoke_test.py                         # metric unit tests + 1 tiny epoch per architecture
python scripts/run_all.py --all                      # all configs x seeds, skips finished runs
python scripts/aggregate.py                          # -> outputs/tables/*.csv, *.md
python scripts/make_figures.py                       # -> outputs/figures/*.png
```

Single run:

```bash
python scripts/run_all.py --configs e2_phikon_cnn --seeds 0 --max-minutes 150
```

Resume is automatic (`outputs/runs/<exp>_s<seed>/last.pt`); a run with `metrics.json` is skipped.
Re-evaluate a checkpoint with bootstrap CI:

```bash
python -m src.eval outputs/runs/e2_phikon_cnn_s0
```

## Structure

```
configs/            one YAML per experiment (paths only via --data-root / $BCSS_ROOT)
src/data.py         label spaces (full21 / main5), dataset, augmentation
src/models.py       U-Net, SegFormer, frozen-PFM + decoder / CNN adapter / LoRA
src/losses.py       CE, soft Dice, inverse-sqrt class weights
src/metrics.py      confusion matrix, per-class IoU/Dice, bootstrap CI
src/train.py        training loop, early stopping, resume, test evaluation
src/eval.py         standalone evaluation of a finished run
scripts/            inspect_data, make_splits, smoke_test, run_all, aggregate, make_figures
outputs/runs/       <exp>_s<seed>/{config,metrics.json,metrics_test.json,test_confusions.npz,best.pt,train.log}
outputs/tables/     main_results.csv/md, per_class_iou_top3.csv/md, bootstrap_ci.csv, runs_all.csv
outputs/figures/    qualitative_predictions.png, learning_curves.png, params_vs_miou.png
```

## Protocol summary

* Loss CE+Dice with `ignore_index=0`, AdamW (wd 1e-4), cosine schedule + 3-epoch warmup,
  AMP bf16, gradient accumulation to an effective batch of 16, z-score ImageNet norm,
  flips / rot90 / mild colour jitter, no augmentation at eval.
* Model selection: best checkpoint by **internal_val** mIoU (never test), early stopping.
* Metrics: per-class IoU/Dice from an accumulated confusion matrix ignoring code 0, mIoU/mDice
  averaged over classes present in the ground truth of the evaluated set, per-image confusion
  matrices stored for a 1000x bootstrap CI.
* Splits grouped by TCGA case (`splits.json`), 15% of train cases held out for early stopping.

## Executed on this machine

10 configurations trained on the local RTX 3080 20 GB, one seed each, 17–64 min per run:
E0a, E0b, E1, E2, E3, E4, A1 at 224/448/512 px, A2 (LoRA r64), A4 (main5). `SUMMARY.md` is the
one-page report with the main table and findings, `outputs/tables/main_results.md` the comparison
table, `outputs/deviations.md` the exact deviations from the protocol (gated CONCH/UNI, single
seed, A3 not run).

## v2 study (outputs/v2, splits/)

**Status: complete (47 runs, 10.02 GPU h, Phase 0–2).** Results: `SUMMARY.md` (2 pages) and
`outputs/v2/report_draft.md`; registry `outputs/v2/results.csv`; tables `outputs/v2/tables/`,
`outputs/v2/stats/`; figures `outputs/v2/figures/`. Run order:
`audit.py` → `make_splits.py` → `pilot.py`/`run_pilot.py` → `run_tier.py --tier T0.1|T0.2|T1.2|T1.3` →
`aggregate.py` → `make_figures.py` → `make_qualitative.py`.

The v2 protocol (pre-registered RQ1-RQ6, splits S0/S1/S1b/S2, arms, tiered plan) lives in
`outputs/v2`; code is in `src/v2/` and `scripts/v2/`. v1 outputs are archived read-only in
`outputs/v1/` and the v1 modules in `src/` are untouched so v1 stays reproducible.

```bash
python scripts/v2/audit.py                              # Phase 0: support, CORE, unit tests, v1 re-eval
python -W ignore scripts/v2/make_splits.py              # S0/S1/S1b/S2 -> splits/*.json
python scripts/v2/pilot.py --arm unet_r34 --lr 2e-4 --loss ce_dice --steps 500
python scripts/v2/run_pilot.py 500                      # all pilot jobs sequentially, skips finished
```

v2 layout: `src/v2/{labels,data,models,losses,train}.py`, `scripts/v2/*.py`, `splits/*.json`,
`configs/core_classes.json`, `outputs/v2/{runs,pilot,tables,figures}` and the reports
`outputs/v2/{data_report,deviations,corrections_v1,gate1_report,plan_budget}.md`.
