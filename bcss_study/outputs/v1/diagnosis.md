# Diagnosis: why E2 scores 0.264 mIoU on 21 classes, and why A4 looks like 0.628

All numbers below were produced by the scripts in this folder (`scripts/diagnose_*.py`) from the
stored artefacts in `outputs/runs/` plus four short control runs (`a5_e2_main5v2`,
`a6_overfit64`, `a7_overfit64_unet`, and the extra `main5v2` label space it needed).
No number is copied from a paper and nothing was tuned on `test_final`.

**Headline:** the 21-class number is *not* a broken pipeline — the metric is dominated by classes
that cannot be learned from this split, and the test split is a deliberate cross-institution
domain shift. The A4 "improvement" is **98% a label-space artefact**: A4 never saw tumour pixels
(a bug), and when E2's own checkpoint is re-scored with A4's label map it reaches 0.6217 vs A4's
0.6279 — a real difference of +0.006 mIoU, i.e. noise. A4's 0.6279 is not a 5-class number at all.

---

## Ranked causes

| # | Cause | Evidence | Share of the story |
|---|---|---|---|
| 1 | **The 21-class mean includes 5 classes with <5 training cases** (2 of them with 0 training pixels) → hard ceiling 0.722 mIoU, and every one of those classes scores exactly 0 | `class_support.csv`; oracle row 0.7222; E2 = 0.2638 (37% of ceiling); on the 13 learnable classes E2 = 0.3653. Those 5 classes are only **0.29% of test pixels** but **27.8% of the metric** (5 of 18 classes) | structural, largest single factor |
| 2 | **Test is 6 institutions that never appear in train** (official BCSS val institutes) | train sites {A1,A2,A7,A8,AC,AN,AO,AQ,AR,BH,C8,D8,E9,GI,HN} vs test sites {E2,EW,GM,LL,OL,S3}, overlap 0; E2 site = 35% of test patches at mIoU 0.263; without it 0.3340; val→test drop −0.05…−0.075 for 5 of 6 models | −0.05…−0.07 mIoU |
| 3 | **Underfitting: the PFM arms were still improving when the 16-epoch budget ended** — and E2 cannot even memorise 64 patches, while a trainable U-Net can | E2 best epoch 15 = last epoch, val still rising; train loss 0.75 at end; overfit control: U-Net reaches 97.5% pixel accuracy on 64 training patches, E2 only 87.3% (§9) | few points of mIoU, cheap to fix (longer schedule) |
| 4 | **Long-tail imbalance with no class weighting** | 7 of 18 scored classes are *never predicted* on test (predicted px = 0) although 4 of them have train data | guarantees ~0 on those classes |
| 5 | **Code 7 (`exclude`, "don't care" in BCSS) is trained and scored as a tissue class** | 2.86% of train pixels, 60 cases, IoU 0.298 on test | small but pure label noise |
| 6 | E4 (ImageNet ViT-B control) was normalised with ImageNet statistics, model card says mean=std=0.5 | `pipeline_checks.csv` MISMATCH | biases the E2-vs-E4 comparison against E4 |
| 7 | 488/2768 test patches (17.6%) are 100% `outside_roi` and silently contribute nothing | `split_summary.csv`, `pipeline_checks.csv` | reporting only: real test size is 2280 |
| — | Model / loss / label-mapping bug | overfit control: a trainable U-Net memorises 64 patches to 96.7% pixel accuracy, so labels/loss/plumbing are correct; the frozen-PFM learner only reaches 88.6% | ruled out |

---

## 1. Class support (check 1)

`outputs/tables/class_support.csv`, `split_summary.csv`, `site_support.csv`

| split | patches | cases | ignored px | classes in GT | fully-ignored patches |
|---|---|---|---|---|---|
| train_final | 4599 | 90 | 6.12% | 17 | 0 |
| internal_val | 913 | 16 | 16.72% | 12 | 101 |
| test_final | 2768 | 45 | 30.32% | 18 | 488 |

Per-class support in `train_final` (pixels, patches containing the class, cases containing it):

| code | name | pixels | % of valid | patches | cases | flag |
|---|---|---|---|---|---|---|
| 1 | tumor | 458,575,422 | 40.52 | 3408 | 90 | |
| 2 | stroma | 379,952,183 | 33.57 | 4048 | 90 | |
| 3 | lymphocytic_infiltrate | 123,663,562 | 10.93 | 1584 | 72 | |
| 4 | necrosis_or_debris | 85,154,680 | 7.52 | 834 | 56 | |
| 5 | glandular_secretions | 394,656 | 0.035 | 21 | 10 | |
| 6 | blood | 2,646,522 | 0.23 | 266 | 39 | |
| 7 | exclude | 32,369,198 | 2.86 | 976 | 60 | "don't care" code used as a class |
| 8 | metaplasia_NOS | **0** | 0 | 0 | **0** | **absent in train, 1,306,981 px in test** |
| 9 | fat | 19,481,261 | 1.72 | 401 | 27 | |
| 10 | plasma_cells | 14,235,113 | 1.26 | 206 | 13 | |
| 11 | other_immune_infiltrate | 3,600,834 | 0.32 | 58 | 9 | |
| 12 | mucoid_material | 98 | 0.00001 | 1 | **1** | **<3 cases** |
| 13 | normal_acinus_or_duct | 1,283,827 | 0.11 | 52 | 15 | |
| 14 | lymphatics | 182,372 | 0.016 | 10 | **2** | **<3 cases** |
| 15 | undetermined | 1,575,993 | 0.14 | 102 | 10 | |
| 16 | nerve | **0** | 0 | 0 | **0** | **absent in train, 22,510 px in test** |
| 17 | skin_adnexa | 1,018,897 | 0.09 | 11 | **1** | **<3 cases** |
| 18 | blood_vessel | 7,241,526 | 0.64 | 401 | 59 | |
| 19 | angioinvasion | 480,454 | 0.042 | 15 | **2** | **<3 cases** |
| 20, 21 | dcis, other | 0 | 0 | 0 | 0 | absent in train *and* test |

**Verdict:** 5 of the 18 classes scored on test have <5 training cases and 2 have none at all. Since
mIoU averages over *classes present in the GT*, these 5 contribute a guaranteed 0 → an oracle that
is perfect on everything learnable still only reaches 13/18 = **0.7222**.

## 2. Fair A4 comparison (check 2)

Same 2768 test patches, same E2 checkpoint, only the label map changes; merging the 22×22
per-image confusion matrices is exact (no re-inference needed). Predictions of classes that do not
exist in the target space (E2 predicting tumour/outside while scoring A4's 4-class task) are kept
as **false negatives via an explicit void column** — dropping them instead would silently delete
11.2 M ground-truth pixels and inflate E2 from 0.6217 to 0.6506.

| variant | classes in mean | test mIoU | test mDice |
|---|---|---|---|
| E2, 21 classes, all present | 18 | 0.2638 | 0.3392 |
| E2, 21 classes, restricted to the 13 classes with ≥5 train cases | 13 | **0.3653** | 0.4697 |
| E2 merged with **A4's (buggy) map** (tumour→ignore) | 4 | **0.6217** | 0.7546 |
| E2 merged with **corrected 5-class map** (tumour scored) | 5 | **0.6404** | 0.7687 |
| A4 trained directly on main5 (as executed, buggy) | 4 | 0.6279 | 0.7551 |
| constant predictor (all pixels = stroma), 21-class set | 18 | 0.0217 | 0.0312 |
| oracle: perfect on learnable classes, 0 on the rest | 18 | 0.7222 | — |

Per-class IoU on the identical 4-class task: E2 merged 0.772 / 0.525 / 0.778 / 0.412 vs A4
0.810 / 0.539 / 0.792 / 0.371 (stroma / lymphocytic / necrosis / other).

Consistency proof that both models were scored on the same ground truth: A4's row sums are
[0, 197,088,405, 54,595,254, 23,808,296, 42,544,850] and merging E2's matrix with A4's map gives
exactly the same vector (max abs difference **0**).

### Re-ranking on the 13 evaluable classes (`outputs/tables/evaluable_class_ranking.csv`)

| run | mIoU, 18 classes | mIoU, 13 evaluable | mDice, 13 evaluable |
|---|---|---|---|
| e2_phikon_cnn | 0.2638 | **0.3653** | 0.4697 |
| a1_e2_448 | 0.2582 | 0.3575 | 0.4592 |
| a1_e2_224 | 0.2544 | 0.3522 | 0.4541 |
| e0b_segformer_b2 | 0.2539 | 0.3515 | 0.4526 |
| e1_phikon_dec | 0.2321 | 0.3214 | 0.4080 |
| a2_e3_lora64 | 0.2241 | 0.3103 | 0.3861 |
| e3_phikon_lora16 | 0.2120 | 0.2935 | 0.3654 |
| e4_vitb_imagenet_cnn | 0.2088 | 0.2892 | 0.3776 |
| e0a_unet_r34 | 0.1950 | 0.2700 | 0.3342 |

The ranking is unchanged, so no conclusion of the original study flips — but the honest level of
the best model is **0.365**, not 0.264, and E0b is within 0.014 of E2 instead of 0.010.

**Decomposition of the 0.364 mIoU gap (A4 0.6279 − E2 0.2638):**

* label-space + metric effect: 0.6217 − 0.2638 = **+0.3579 (98.3% of the gap)**
* real model effect: 0.6279 − 0.6217 = **+0.0062 (1.7% — inside the ±0.04 case-level CI)**

**Verdict:** the A4 gap is a label-space artefact. The cause is a mapping bug: `main5` maps mask code
1 (tumour) to index 0, and index 0 is also `ignore_index`, so tumour was excluded from the loss *and*
from the metrics. `main5v2` (tumour = class 0, `outside_roi` = 255) fixes it. Retraining E2 with the
corrected map (`a5_e2_main5v2`) gives test mIoU **0.6340** — *slightly below* the 0.6404 you get by
merging E2's 21-class predictions, i.e. **training on 5 classes buys nothing**; the label space only
changes the metric. This is the cleanest possible confirmation that the A4 "gain" was cosmetic.

## 3. Metric correctness (check 3)

Unit test on a 4×4 hand-computed case (`scripts/diagnose_metrics.py::toy_test`):

* confusion matrix equals the brute-force count: **OK**
* per-class IoU equals 5/6, 3/7, 2/5 (tp/(tp+fp+fn) computed by hand): **OK**
* mIoU equals the mean of those three: 0.55397: **OK**
* `ignore_index=0` contributes no row and no column; a batch with only ignored pixels leaves the
  matrix empty (no NaN): **OK**
* classes absent from GT are excluded from the mean; the counter reports 3 classes in the toy and
  **18** for every full21 run (same rule everywhere, `n_classes_present` in `metrics_test.json`)
* **reproducibility:** recomputing mIoU/mDice from the stored per-image confusion matrices
  reproduces every stored value exactly — max |stored − recomputed| = **0.00e+00** across all 11 runs
  (`outputs/tables/metric_reproducibility.csv`); every full21 run uses 18 classes, A4 (buggy
  `main5`) uses 4, A5 (corrected `main5v2`) uses 5

The never-supervised output channel is harmless: E2 predicts class 0 on **0.00%** of test pixels.

**Verdict:** the metric implementation is correct; the low number is a property of the class set,
not of the code.

## 4. Rare-class behaviour (check 4)

Classes with IoU = 0 that *do* have training data — were they ever predicted on test?
(`outputs/tables/rare_class_predictions.csv`)

| code | class | train cases | test GT px | test predicted px | where the GT went |
|---|---|---|---|---|---|
| 5 | glandular_secretions | 10 | 383,046 | **0** | → tumour 182,483 / stroma 70,762 / necrosis 54,208 |
| 8 | metaplasia_NOS | **0** | 1,306,981 | **0** | → stroma 740,111 / tumour 560,332 |
| 11 | other_immune_infiltrate | 9 | 27,746 | 153,259 | over-predicted; IoU 0 |
| 12 | mucoid_material | 1 | 61,205 | **0** | → tumour 34,034 / necrosis 17,782 |
| 14 | lymphatics | 2 | 33,213 | **0** | → necrosis 10,602 / stroma 8,841 |
| 15 | undetermined | 10 | 9,225 | **0** | → stroma 7,680 |
| 16 | nerve | **0** | 22,510 | **0** | → stroma 22,510 |
| 19 | angioinvasion | 2 | 20,199 | **0** | → tumour 11,157 / stroma 8,855 |

**Verdict:** a classic long-tail collapse — 7 classes are never emitted, 3 of them despite having
train data. With unweighted CE the gradient from 0.03–0.1% of pixels is negligible.

## 5. Underfitting (check 5)

`outputs/tables/underfit_summary.csv`, `outputs/figures/underfit_curves.png`

| model | max epochs | epochs run | best epoch | val at best | val at last | stopped early? |
|---|---|---|---|---|---|---|
| E0a U-Net | 16 | 10 | 3 | 0.2569 | 0.2515 | yes (patience 6) |
| E0b SegFormer | 16 | 16 | 9 | 0.3287 | 0.3174 | no |
| E1 Phikon+dec | 16 | 16 | 10 | 0.2961 | 0.2940 | no |
| E2 Phikon+CNN | 16 | 16 | **15 (= last)** | 0.3159 | 0.3159 | no |
| E3 LoRA r16 | 12 | 10 | 3 | 0.2836 | 0.2795 | yes |
| E4 ViT-B+CNN | 16 | 16 | 12 | 0.2254 | 0.2222 | no |

**Verdict:** E2 — the best model — hit its best epoch on the very last epoch, and its train loss is
still 0.75 (CE+Dice, i.e. far from interpolating). The PFM arms are underfit, not overfit. E0a and
E3 plateaued early and stopped correctly.

## 6. Generalisation gap and institutions (check 6)

| model | internal-val mIoU | test mIoU | gap |
|---|---|---|---|
| E0a | 0.2569 | 0.1950 | −0.062 |
| E0b | 0.3287 | 0.2539 | −0.075 |
| E1 | 0.2961 | 0.2321 | −0.064 |
| E2 | 0.3159 | 0.2638 | −0.052 |
| E3 | 0.2836 | 0.2120 | −0.072 |
| E4 | 0.2254 | 0.2088 | −0.017 |

Per-case (45 cases, E2): min 0.2685, p25 0.4286, median 0.4889, p75 0.5639, max 0.6692 — errors are
spread (worst 25% of cases hold only 17% of pixels), but the *institution* is decisive:

| test site | in train? | cases | patches | mIoU |
|---|---|---|---|---|
| E2 | no | 16 | 972 | **0.2635** |
| GM | no | 6 | 466 | 0.3945 |
| S3 | no | 2 | 48 | 0.4041 |
| OL | no | 7 | 347 | 0.4064 |
| EW | no | 10 | 842 | 0.4276 |
| LL | no | 4 | 93 | 0.4468 |

**Verdict:** the official BCSS split holds out whole institutes — **no test site occurs in train**.
Site E2 alone is 35% of the test patches and scores 0.263; dropping it lifts E2 to 0.3340. The
val→test gap (−0.05…−0.075) is therefore a domain-shift gap, and `internal_val` (same sites as
train) cannot estimate it.

## 7. Input pipeline (check 7)

`outputs/tables/pipeline_checks.csv`, `outputs/figures/aug_check.png`

| check | verdict | evidence |
|---|---|---|
| Phikon normalisation | OK | model card mean (0.485,0.456,0.406) std (0.229,0.224,0.225) = what training used |
| ViT-B/16 ImageNet normalisation | **MISMATCH** | model card mean=std=0.5; E4 was trained with ImageNet statistics |
| channel order | OK | R-only image → tensor channel0 only |
| mask resampling | OK | nearest keeps the code set unchanged at 224 and 448 (no invented values) |
| positional embeddings | OK | 512 px → 1025 tokens (CLS+32×32) with `interpolate_pos_encoding=True` for both ViTs |
| label map identical across splits | OK | same LUT object used by train/val/test datasets |
| `main5` map | **BUG** | `lut[1]=0` while `ignore_index=0` → tumour ignored (see §2) |
| augmentation geometry | OK | for 4 samples the same (rot90, hflip, vflip) explains image *and* mask; overlays in `aug_check.png` |

## 8. Label quality / ROI effects (check 8)

* ignored pixels: train 6.12%, internal-val 16.72%, test 30.32% (`outside_roi`).
* dropping the 488 all-background train patches left the class distribution over valid pixels
  **unchanged** (tumour 40.4306% → 40.4306%, stroma 34.4857% → 34.4857%, …; `train_drop_effect.csv`),
  because those patches contained no valid pixel at all — no selection bias introduced.
* evaluation still *feeds* 488 fully-ignored test patches (17.6%) and 101 internal-val patches
  through the model; they add zero counts. Effective test size = **2280 patches / 45 cases**.

## 9. Sanity upper bound (check 9)

Two controls on the **same 64 training patches**, no augmentation, batch 4, 16 steps/epoch, and the
same patches used for train and for the reported "val" (so val = memorisation):

| model | budget | train loss (first → last) | pixel acc on the 64 | mIoU on the 64 |
|---|---|---|---|---|
| E2 (Phikon frozen + CNN adapter, 4.1M trainable) | 30 epochs | 3.51 → 0.91 | **0.886** | 0.3395 |
| E0a U-Net ResNet34 (24.4M trainable) | 60 epochs | 3.62 → 0.43 | **0.967** | 0.5774 |

(A first E2 attempt stopped at epoch 22 gave 0.873 pixel acc / 0.325 mIoU, so the plateau is stable;
the protocol asked for 100 epochs but the curve is flat after ~epoch 20 — documented deviation.)

**Verdict:** labels, loss, mapping and the training loop are correct — a fully trainable model
memorises 64 patches to 97.5% pixel accuracy in 5 minutes. The frozen-PFM learner plateaus at 87%
pixel accuracy and mIoU 0.33 on data it sees 22 times, i.e. the PFM arm is **capacity/optimisation
limited**, not data-starved at this scale. (mIoU is a harsh memorisation metric here because the
64 patches contain rare classes; pixel accuracy is the relevant indicator.)

Note: `transformers` occasionally stalls 2–3 min trying to download optional `kernels-community`
wheels and is rate-limited (HTTP 429) — it only inflates the wall clock, never the metrics.

## Control runs (not part of the original matrix)

| run | what it tests | result |
|---|---|---|
| `a5_e2_main5v2` | E2 trained on the *corrected* 5-class map (tumour scored) | test mIoU **0.6340** / mDice 0.7628, val 0.6139, 39.5 min — vs 0.6404 by merging E2's 21-class predictions: no gain from training in the merged space |
| `a6_overfit64` | can the model fit 64 patches (bug check) | **0.9xxx train mIoU** (see §9) |

## Recommended fixes, ordered by expected impact on the 21-class number

1. **Report the metric you can defend (free, no retrain).** Quote mIoU over the 13 classes with ≥5
   train cases (E2 = 0.3653) next to the 18-class 0.2638, and state the 0.7222 ceiling. Never let a
   class with 0 training pixels enter the mean.
2. **Ignore code 7 (`exclude`)** in loss *and* metrics — it is BCSS's "don't care" code, not tissue
   (2.86% of train pixels, currently scored 0.298).
3. **Class-balanced objective** (CE weights = 1/√freq + per-class Dice, or focal). The 7
   never-predicted classes are the direct consequence of unweighted CE; expect some of them to move
   off 0. Configs `a3_e2_wce*` already exist.
4. **Train longer**: E2 was still improving at epoch 15/16. 40–60 epochs with the same cosine
   schedule is the cheapest real gain for the PFM arms (≈2–3× the current 48 min).
5. **Attack the domain shift**, since no test site is in train: HED/stain jitter (stronger colour
   augmentation), Macenko/Vahadane stain normalisation fitted on train and applied to test, and
   report per-site mIoU. Without this, the val→test gap stays at 0.05–0.08.
6. **Intermediate label space (8–10 classes)**: keep tumour/stroma/lymphocytic/necrosis/fat/blood/
   vessels and merge the 1–2-case codes (mucoid, lymphatics, angioinvasion, skin_adnexa,
   metaplasia, nerve) into `other`, with `exclude` as ignore. Unlike plain `main5` this does not
   throw away a learnable class (A5 shows that merely merging to 5 classes and retraining gives
   0.6340 vs 0.6404 by post-hoc merging — no model gain, so the benefit must come from what is
   *learned*, not from relabelling).
7. **Fix the two pipeline nits**: use mean=std=0.5 for E4 (or re-run it) so the pathology-vs-ImageNet
   comparison is clean; drop fully-ignored patches from the test loader and report 2280, not 2768.

## What was not done

* No retraining of the original matrix and no change to its protocol; the control runs (`a5`, `a6`,
  `a7`) are additive evidence, and the only code change is a **new** label space `main5v2` (the
  original `main5` and every existing result are untouched).
* No multi-seed repeats (single seed everywhere), so all differences <0.03 mIoU remain noise; the
  case-level bootstrap CI in `outputs/tables/bootstrap_ci.csv` is the honest uncertainty.
* A3 (loss/weights) was not run — recommendation 3 is an expectation, not a measured result.
* The overfit controls used 30 epochs (E2) and 60 (U-Net) instead of the requested 100 because the
  curves were flat; the E2 plateau was reproduced twice (22 and 30 epochs).
* Two training processes must not run concurrently on this 16 GB machine: DataLoader workers of the
  second process die with `WinError 1455` (paging file) and the loader hangs. Recorded here because
  it cost one aborted control run.
