# Phase 0 - data report (BCSS)

Data root: `E:\Download Chrome\archive`

## 1. `gtruth_codes_512.tsv` (authoritative code -> name)

| code | name |
|---|---|
| 0 | outside_roi |
| 1 | tumor |
| 2 | stroma |
| 3 | lymphocytic_infiltrate |
| 4 | necrosis_or_debris |
| 5 | glandular_secretions |
| 6 | blood |
| 7 | exclude |
| 8 | metaplasia_NOS |
| 9 | fat |
| 10 | plasma_cells |
| 11 | other_immune_infiltrate |
| 12 | mucoid_material |
| 13 | normal_acinus_or_duct |
| 14 | lymphatics |
| 15 | undetermined |
| 16 | nerve |
| 17 | skin_adnexa |
| 18 | blood_vessel |
| 19 | angioinvasion |
| 20 | dcis |
| 21 | other |

22 codes, contiguous 0..21: True.

## 2. Label spaces

- `full21`: the 21 tissue codes 1..21 as-is (0 = outside_roi, ignored in loss/metrics).
- `main5`: 0=tumor, 1=stroma, 2=lymphocytic_infiltrate, 3=necrosis_or_debris, 4=other (from codes [1, 2, 3, 4] -> 0..3, all of [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21] -> 4).

## 3. Folders, counts, pairing, format

| set | images | masks | matched | img w/o mask | mask w/o img | img mode | mask mode | size |
|---|---|---|---|---|---|---|---|---|
| train | 6000 | 6000 | 6000 | 0 | 0 | RGB | L | img(512, 512) mask(512, 512) |
| val | 2768 | 2768 | 2768 | 0 | 0 | RGB | L | img(512, 512) mask(512, 512) |

- `bcss224/train`: 30760 images, 30760 masks mask modes {'L': 10} sizes ['img(224, 224)', 'mask(224, 224)']

- `bcss224/val`: 5429 images, 5429 masks mask modes {'L': 10} sizes ['img(224, 224)', 'mask(224, 224)']

- `bcss224/test`: 4021 images (no masks)

## 4. Grouping and leakage

- Filenames carry a TCGA case id (`TCGA-XX-XXXX`) in 151 distinct cases.
- BCSS_512 train: 106 cases / 106 ROI slides; val: 45 cases / 45 ROI slides.
- case overlap train vs val = 0; ROI slide overlap = 0 -> LEAK-FREE at case level.
- Sanity check on the optional 224 set: the same 151 ROI slides appear in both train and val (151 overlap) -> patch-level split, spatially leaky, so it is NOT used for model selection or reported metrics.

## 5. Per-class pixel frequency (BCSS_512 train, full scan)

_cached_

Total pixels 1,572,864,000; ignoring code 0 (outside_roi, 15.37% of all pixels) leaves 1,331,184,091 valid pixels for training/metrics.

| code | name | pixels | % of valid | main5 label |
|---|---|---|---|---|
| 0 | outside_roi | 241,679,909 | 18.1553% | IGNORE |
| 1 | tumor | 538,206,032 | 40.4306% | tumor |
| 2 | stroma | 459,068,550 | 34.4857% | stroma |
| 3 | lymphocytic_infiltrate | 140,074,089 | 10.5225% | lymphocytic_infiltrate |
| 4 | necrosis_or_debris | 97,663,239 | 7.3366% | necrosis_or_debris |
| 5 | glandular_secretions | 394,656 | 0.0296% | other |
| 6 | blood | 3,146,113 | 0.2363% | other |
| 7 | exclude | 36,899,540 | 2.7719% | other |
| 8 | metaplasia_NOS | 0 | 0.0000% | other |
| 9 | fat | 20,448,979 | 1.5361% | other |
| 10 | plasma_cells | 17,368,259 | 1.3047% | other |
| 11 | other_immune_infiltrate | 3,897,796 | 0.2928% | other |
| 12 | mucoid_material | 98 | 0.0000% | other |
| 13 | normal_acinus_or_duct | 1,408,680 | 0.1058% | other |
| 14 | lymphatics | 182,372 | 0.0137% | other |
| 15 | undetermined | 1,575,993 | 0.1184% | other |
| 16 | nerve | 0 | 0.0000% | other |
| 17 | skin_adnexa | 1,018,897 | 0.0765% | other |
| 18 | blood_vessel | 8,090,068 | 0.6077% | other |
| 19 | angioinvasion | 480,454 | 0.0361% | other |
| 20 | dcis | 1,260,276 | 0.0947% | other |
| 21 | other | 0 | 0.0000% | other |

### main5 aggregation (valid pixels only)

| main5 | name | pixels | % valid |
|---|---|---|---|
| 0 | tumor | 538,206,032 | 40.4306% |
| 1 | stroma | 459,068,550 | 34.4857% |
| 2 | lymphocytic_infiltrate | 140,074,089 | 10.5225% |
| 3 | necrosis_or_debris | 97,663,239 | 7.3366% |
| 4 | other | 96,172,181 | 7.2246% |

Classes with zero pixels in train: full21 -> [8, 16, 21]; main5 -> [].

Patches whose mask is entirely `outside_roi` (0 valid pixels): **589 / 6000 (9.82%)** in train; median valid-pixel fraction per patch 100.0%. A batch with no valid target makes `CrossEntropyLoss` return NaN, so the training loop skips such batches and logs the count.

## 6. Differences vs the task description

- `BCSS_512` has no `test` folder; the provided `val_512` split is used as `test_final` (2768 patches, 45 cases) and an internal validation split is carved out of `train_512`.
- `BCSS_512` masks are single-channel (`L`) code maps, not RGB; code 0 is `outside_roi` (15.37% of pixels) and is used as `ignore_index`.
- The 224 folder is a *different* export (3 merged classes 0/1/2, 30760 train patches) with a patch-level split; it is kept only as an optional sanity run, as instructed.
- `make_patches_ori.py` writes `_size512` names and cannot have produced the `_size224` files on disk.

## 7. Files used later

- `outputs/splits.json` (scripts/make_splits.py): train_final / internal_val / test_final, grouped by TCGA case.
- `outputs/cache/train_class_counts.npy`: the scan above, reused for class weights.
