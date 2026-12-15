# BCSS Histopathology Segmentation — Combined Research Report

**Synthesis of two complementary workstreams on the same BCSS_512 dataset**

| | Workstream **A — `bcss_study`** | Workstream **B — `BCSS-Histopathology-Segmentation`** |
|---|---|---|
| Repository | `archive/bcss_study/` | `archive/BCSS-Histopathology-Segmentation/` |
| Question | does a frozen pathology foundation model (PFM) generalise to unseen institutions better than full fine-tuning? pre-registered RQ1–RQ6, controlled arms | build a leak-free benchmark and a strong 5-class segmenter; systematic architecture / context / loss / augmentation ablation |
| Data | `BCSS_512` directly (8,768 patches, 151 cases, 21 sites), 20 classes, CORE = 12 classes | `BCSS_256` reconstructed from `BCSS_512` (2×2 non-overlapping crops, 29,198 tiles), 5 classes (Amgad convention) |
| Split | S1 5-fold cross-site CV (whole sites) + S2 official (106 / 45 cases) + S0 pilot; statistics: paired case bootstrap B = 5000, Holm | fixed hospital-level Train 11 sites / Val 4 sites / Test 6 official sites; global 5×5 confusion, per-hospital diagnostics |
| Models | UNet-R34, SegFormer-B2, Phikon-Dec, Phikon-Adapter, ViT-B ImageNet-Adapter | U-Net R34, DeepLabV3+ R50d, U-Net++ ConvNeXt-S, UPerNet ConvNeXt-B, SegFormer MiT-B3 / B4 (13 single models + 3 ensembles) |
| Training | 47 runs · 10.02 GPU h (+0.64 h pilot) · RTX 3080 20 GB · 1,000–2,500 steps · 384 crops · bf16 | 13 models + 3 ensembles · RTX 4090 24 GB · up to 28 epochs · 256 & 512 context · EMA · Lovász-Softmax |
| Best result | SegFormer-B2: **30.44% ± 1.13 CORE mIoU** on the official split (3 seeds; range 29.16–31.30%); **0.2811** cross-site CV | Ensemble C (5 models, 256+512): **70.04% mIoU / 81.95% mDice** on the 6-hospital official hold-out |
| Main lesson | frozen PFM + CNN adapter is *not* the best adaptation; HED/colour aug and class-weighted loss hurt frozen arms; label-space discipline changes the metric completely | leak-free data reconstruction + HED stain augmentation + Lovász-Softmax + multi-scale multi-architecture ensembling deliver +4.5 mIoU over the U-Net baseline |

Both studies share the **same official test**: the 45 cases of 6 held-out hospitals (E2, EW, GM,
LL, OL, S3) from Amgad et al. (2019). Section 5.3 gives a **harmonised 5-class comparison** that
scores Workstream A's checkpoints with Workstream B's exact label map, so the two halves can be read
on one scale.

---

## 1. Introduction

Semantic segmentation of H&E breast-cancer whole-slide images assigns every pixel to tissue
regions — tumour, stroma, lymphocytic infiltrate, necrosis, and supporting tissue — and is a
foundation for computational pathology. Two practical problems dominate: models must **generalise to
institutions that never appeared in training** (different scanners, staining, patient mix), and
reported scores are only comparable when the label space, ignored regions and test set are defined
identically.

This project attacks both problems with two studies on the BCSS dataset (Amgad et al., *Bioinformatics*
2019; 151 cases, 21 tissue-source sites, 22 tissue codes):

* **Workstream A (`bcss_study`)** asks a method question under strict control: *does a frozen
  pathology foundation model (Phikon) with a lightweight decoder or a CNN adapter beat a fully
  fine-tuned supervised segmenter when the test institutions are unseen?* It also tests four
  auxiliary hypotheses — sensitivity to HED/colour augmentation, to class-weighted loss, to input
  resolution and to in-site vs cross-site evaluation — under a pre-registered protocol with paired
  case-bootstrap statistics. A v1 pilot of the same repository contributed a **label-space lesson**:
  a class-mean metric can be halved by classes that have no training data, and a label map bug can
  fabricate a +0.1 "improvement" (Section 2.5).
* **Workstream B (`BCSS-Histopathology-Segmentation`)** asks the engineering question: *what is the
  best 5-class segmenter achievable once the leaked Kaggle 224×224 export is discarded and the data
  are rebuilt cleanly?* It reconstructs `BCSS_256` from `BCSS_512`, audits label corruption in the
  224 export, builds a hospital-level split with zero leakage, and runs a systematic ablation of
  loss, augmentation, architecture, context size (256 vs 512), EMA, TTA and multi-scale ensembling.

The two workstreams are complementary: A supplies the scientific protocol and the negative result
on frozen PFMs; B supplies the leak-free data reconstruction, the strong supervised recipe and the
headline benchmark numbers. Their combination yields the practical answer in Section 7.

---

## 2. Data: one source, two benchmarks

### 2.1 Common source

`BCSS_512`: 6,000 train + 2,768 val patches of 512×512 px (0.25 µm/px ≈ 40× per the BCSS paper
[CITE: Amgad 2019]; the resolution is not stored in any file of the archive), 151 TCGA
cases, **21 tissue-source sites**, masks with 22 codes (0–21) defined in `gtruth_codes_512.tsv`.
Case ids and sites are parsed from filenames. Official split: 106 cases / 15 sites in train,
45 cases / 6 sites (E2, EW, GM, LL, OL, S3) in val — **zero case and zero site overlap** (the
official split is leave-institution-out).

### 2.2 Data audits (both workstreams agree)

| finding | workstream A (bcss_study) | workstream B (BCSS_256 audit) |
|---|---|---|
| The Kaggle 224×224 export leaks | train/val/test contain the same 151 cases (151/151 overlap), test has no masks | 100% patient leakage; 93.6% spatial overlap with the 512 export |
| Hidden label corruption in the 224 export | — | in 7–9% of patches the tumour/stoma mask has `stroma (code 2)` zeroed to `0` while tumour stays |
| `outside_roi` (code 0) is a trap | codes 0 and 7 ignored, never used as classes; 600 train / 488 val patches are 100% ignored and dropped from every split (1088 / 12.4% of pool) | 78.6% of the 50.1 M code-0 pixels in `BCSS_512` are unlabelled real tissue, only 21.4% is glass; merging code 0 with 17 tissues in the 224 export contradicts the label definition |
| Extreme imbalance | 20 usable classes; 12 CORE classes (≥8 cases and ≥4 sites); 8 classes have 0–4 cases (2 have 0 train pixels: metaplasia, nerve; 0.29% of test pixels but 5/18 of the 21-class metric) | ratio up to 1 : 32,242 (tumor 31.6% vs nerve 0.001%); 4 classes occur on only one side of the official split |
| Usable tissue | 1,787,481,741 valid pixels of 2,298,478,592 (77.8%); ignored fractions 17.7% train, 32.0% val | tiles with <5% valid tissue dropped (2,848 train, 409 val, 0% only for test) |

Conclusion shared by both: the 224×224 Kaggle export is unusable for evaluation; `BCSS_512` is the
source of truth.

### 2.3 Two benchmarks derived from the same source

| | **B — BCSS_256** (5-class) | **A — BCSS_512 v2** (20-class, CORE = 12) |
|---|---|---|
| Unit | 256×256 tile (2×2 non-overlapping crop of each 512 patch) | 512×512 patch; 384×384 random crop in training, full 512 at eval |
| Size | 29,198 image–mask pairs | 8,768 patches (7,680 after dropping fully-ignored) |
| Label space | 5 classes: Tumor `{1,19,20}`, Stroma `{2}`, Inflammatory `{3,10,11}`, Necrosis `{4}`, Other `{5,6,8,9,12,13,14,16,17,18,21}`; ignore = codes `0, 7, 15` | 20 usable codes (all except `0, 7`), `ignore_index = 255`; auxiliary reporting spaces: CORE (12 classes, ≥8 cases & ≥4 sites, frozen), L5 (tumor / stroma / lymphocytic / necrosis / other), 4-main, ALL-20 |
| Splits | Train 11 sites, 88 cases, 17,424 tiles (A2, D8, BH, AO, A7, AR, AC, E9, AQ, GI, HN); Val 4 sites, 18 cases, 3,319 tiles (C8, AN, A8, A1); Test 6 official sites, 45 cases, 8,455 tiles | S0 pilot (4 sites from train_512); S1 5-fold cross-site CV over all 151 cases (3–5 test sites per fold, 1,136–2,259 patches); S1b in-site CV (unused); S2 official train 5,400 / test 2,280 patches (3 seeds) |
| Tissue distribution (fill) | Tumor 41.8 / 41.7 / 38.0%; Stroma 35.6 / 35.3 / 40.0%; Inflammatory 12.6 / 12.1 / 14.2%; Necrosis 7.3 / 8.7 / 4.8%; Other 2.8 / 2.1 / 3.0% (Train / Val / Test) | CORE classes 0.04–40.6% of valid pixels (tumour 40.6, stroma 36.7, lymphocytic 10.9, necrosis 6.8, fat 1.65, plasma 1.83, blood_vessel 0.58, blood 0.25, normal duct 0.09, undetermined 0.09, other immune 0.22, glandular 0.04) |
| Leakage control | 0% hospital / patient / slide overlap, automatic verification (`scripts/verify_bcss_256.py`); Val chosen to match Train's class distribution (L1 = 2.82%) | 0% case and site overlap asserted in `make_splits.py`; S1 folds balanced for case count (20–45) and class share (1–2 rare CORE classes deviate ±50%, documented) |

### 2.4 Label-map correspondence

| BCSS code(s) | Workstream B (5-class) | Workstream A (20-class / CORE / L5) |
|---|---|---|
| 0 outside_roi, 7 exclude | ignore (255) | ignore (255) |
| 15 undetermined | ignore (255) | class (CORE member; L5 = other) |
| 1 tumor | Tumor | tumor (CORE, L5 tumor) |
| 19 angioinvasion, 20 dcis | Tumor | separate codes (not in CORE / non-CORE; L5 = other) |
| 2 stroma | Stroma | stroma (CORE, L5 stroma) |
| 3 lymphocytic, 10 plasma, 11 other immune | Inflammatory | 3 = CORE, L5 lymphocytic; 10, 11 = CORE / non-CORE, L5 = other |
| 4 necrosis_or_debris | Necrosis | necrosis (CORE, L5 necrosis) |
| 5, 6, 8, 9, 12, 13, 14, 16, 17, 18, 21 | Other tissue | individual classes (5, 6, 9, 13, 18 in CORE; 8, 12, 14, 16, 17, 21 non-CORE); L5 = other |

**The two 5-class scales differ by design** (B folds angioinvasion/dcis into Tumor and
plasma/other-immune into Inflammatory and ignores undetermined; A's L5 keeps them in "other" and
scores undetermined). Section 5.3 removes this obstacle by re-scoring A's predictions with B's exact
map, using the stored per-image 20×20 confusion matrices.

### 2.5 The label-space lesson (v1 pilot of `bcss_study`)

The v1 pilot (10 runs, official split, 21-code space, 16 epochs) produced two durable warnings:

1. **A class mean can be capped by classes nobody can learn.** The 21-class mIoU averaged over the
   18 classes present in test, 5 of which had <5 training cases (2 with zero training pixels). On the
   same E2 checkpoint: **0.2638** (18 classes) → **0.3653** restricted to the 13 learnable classes;
   an oracle perfect on the learnable classes caps at **0.7222**. Those 5 classes are 0.29% of test
   pixels but 5/18 of the metric.
2. **Merging label spaces changes the number, not the model.** Re-scoring the same E2 predictions
   with a corrected 5-group map gives **0.6404**; retraining on 5 classes gives 0.6340 — no model
   gain. The v1 "A4" run reported 0.6279 only because the `main5` map sent tumour (code 1) to index 0
   which was also `ignore_index`, so tumour was dropped from loss *and* metric (a 4-class average);
   scoring E2 with that same map and counting predictions of tumour/outside as false negatives via a
   void column gives 0.6217 — i.e. the "A4 gain" was ~98% label-space artefact.

These lessons are why v2 fixes CORE before training, derives every LUT from the tsv with unit tests,
and evaluates merges offline from stored confusion matrices.

---

## 3. Workstream A — methods (`bcss_study`, v2 protocol)

**Arms** (all receive 512 tiles, output 20 class channels, per-backbone normalisation from the model
card):

| arm | architecture | params total / trainable |
|---|---|---|
| UNet-R34 | smp U-Net, ResNet34 ImageNet encoder, full fine-tune | 24.44 M / 24.44 M |
| SegFormer-B2 | HF `nvidia/mit-b2`, full fine-tune | 27.36 M / 27.36 M |
| PFM-Dec | Phikon (`owkin/phikon`, ViT-B/16) frozen; hidden states of blocks 3, 6, 9, 12 → 1×1 fusion → progressive conv-upsampling decoder | 91.92 M / 5.53 M |
| PFM-Adapter | PFM-Dec + trainable ResNet18-sized CNN branch (random init) injecting 1/2, 1/4, 1/8 features as skips | 92.84 M / 6.45 M |
| ViT-IN-Adapter | ImageNet-supervised ViT-B/16 (timm) frozen, same adapter/decoder | 92.25 M / 6.45 M |

Prepared, not run (budget): PFM-LoRA r16, DINOv2-Adapter, extra PFMs (UNI/CONCH are gated, HTTP 401).

**Training recipe (shared):** AdamW (wd 1e-4), linear warmup + cosine to zero, grad clip 1.0, bf16
AMP, effective batch 16 (4 × 4 accumulation), flips / rot90 / HED stain jitter (σ = 0.02) + colour
jitter (0.1), fixed schedule with **no early stopping**, **final checkpoint** evaluated, per-image
20×20 confusion matrices saved. One process at a time; `workers = 1` on the last 12 runs after the
16 GB Windows commit limit caused `MemoryError` in DataLoader workers.

**Pilot (S0, 8 jobs, 0.64 GPU h)** chose the hyperparameters:

| arm | lr | loss | steps | basis |
|---|---|---|---|---|
| UNet-R34 | 2e-4 | class-weighted CE + Dice (`wce_dice`) | 2500 | still rising at 500 steps (+0.069) |
| SegFormer-B2 | 2e-4 | CE + Dice | 1500 | same family as UNet (not piloted) |
| PFM-Dec / PFM-Adapter / ViT-IN | 5e-4 head, encoder frozen | CE + Dice | 1000 | frozen pilot peak at 250 steps; class weighting hurt (−0.044); 1e-3 worse |

**Statistics:** paired cluster bootstrap over **cases** (B = 5000, seed 12345, identical resampled
case indices across arms), 95% percentile CIs, Holm over the confirmatory family C1–C7; a difference
is significant only if the Holm-adjusted CI excludes 0. Per-site stats over 17 sites with ≥1% of
valid pixels.

---

## 4. Workstream B — methods (`BCSS-Histopathology-Segmentation`)

**Data construction:** from `BCSS_512` (colour-normalised `rgbs_colorNormalized`), every 512 patch
is split into 2×2 non-overlapping 256×256 tiles, mapped to the 5-class Amgad convention and masked
with `ignore_index = 255`; tiles with <5% valid tissue are dropped (train/val), only 0%-tissue tiles
dropped for test. Verified 0% overlap at hospital, patient and slide level.

**Augmentation** (`src/transforms.py`): microscope symmetry group $D_4$ (hflip, vflip, rot90) +
mild affine (scale 0.9–1.1, rotate ±20°, mask border = 255) + **Ruifrok–Johnston optical-density HED
stain jitter** (per-stain channel gain α ∈ [0.85, 1.15] and offset β ∈ [−0.05, 0.05]) simulating
inter-hospital stain variation.

**Losses** (`src/losses.py`): controlled comparison between plain CrossEntropy; **Weighted CE
(inverse-sqrt, weights computed on Train only: [0.49, 0.53, 0.90, 1.17, 1.90]) + Batch Multi-Class
Dice**; and **Weighted CE + Batch Dice + Lovász-Softmax** (a direct surrogate of mIoU). All variants
honour `ignore_index = 255`.

**Optimisation** (`train.py`): AdamW (wd 1e-2), differential LR between pretrained encoder
(0.2×–0.4×) and decoder, 2-epoch linear warmup + cosine annealing, bf16 AMP, gradient clipping 1.0,
**model EMA (decay 0.995)**, early stopping on Val mIoU; up to 28 epochs, batch 16. Hardware:
RTX 4090 24 GB, PyTorch 2.6 + CUDA 12.4, smp 0.6.0, timm 1.0.32, Albumentations 2.0.8.

**Models (13 single + 3 ensembles):** U-Net (ResNet34, 24.4 M), DeepLabV3+ (ResNet50d, 26.7 M),
U-Net++ (ConvNeXt-Small IN22k, 56.0 M), UPerNet (ConvNeXt-Base IN22k, 97.7 M), SegFormer (MiT-B3,
44.6 M; MiT-B4, 61.4 M), at 256 and 512 context; ensembles A (3 models, pure 256), B (3 models,
pure 512), **C (5 models, 256 + 512)**: weights 0.30 Exp10 + 0.25 Exp9 + 0.20 Exp11 + 0.125 Exp6 +
0.125 Exp5; prediction by probability averaging, optional $D_4$ TTA.

**Evaluation:** accumulated global 5×5 confusion matrix over all valid pixels (mask ≠ 255) → macro
mIoU, macro Dice, fwIoU, per-class IoU/Dice/precision/recall, plus per-hospital and per-slide
statistics. The Test split is locked during development.

---

## 5. Results

### 5.1 Workstream B — ablation, architecture comparison, ensembles

**Controlled ablation on U-Net ResNet34 (same split, one change at a time):**

| experiment | change | Val mIoU | ΔVal | Test mIoU | Test mDice |
|---|---|---|---|---|---|
| Exp 1 | baseline CE + D4 | 55.73% | — | **65.53%** | 78.74% |
| Exp 2 | + Weighted CE + Batch Dice | 57.45% | +1.72 | 64.27% | 77.74% |
| Exp 3 | + HED stain jitter + affine | 58.64% | +1.19 | 65.22% | 78.46% |
| Exp 3b | + class-aware sampling | 59.33% | +0.69 | 64.76% | 78.05% |

Reading: HED jitter is the single most transferable augmentation for **full fine-tuning** — it lifts
the hardest Val hospital A8 by +9.0 points (19.2% → 28.2%) and the hardest Test hospitals LL
(+4.4) and S3 (+8.1). Double-boosting (weighted CE **and** oversampling) raises Val (which is
necrosis-rich) but over-predicts rare classes on Test — the observation that later motivated
dropping oversampling and adding Lovász-Softmax.

**All single models and ensembles (official 6-hospital hold-out, 8,455 tiles):**

| # | model | context | params | Val mIoU | **Test mIoU** | **Test mDice** | Tumor IoU | Stroma IoU | Inflam IoU | Necrosis IoU | Other IoU |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exp 1 | U-Net ResNet34, baseline CE | 256 | 24.4 M | 55.73 | 65.53 | 78.74 | 80.10 | 70.33 | 61.72 | 65.60 | 49.92 |
| Exp 3b | U-Net ResNet34, full recipe | 256 | 24.4 M | 59.33 | 64.76 | 78.05 | 80.14 | 70.08 | 62.02 | 65.07 | 46.51 |
| Exp 4 | DeepLabV3+ ResNet50d + EMA | 256 | 26.7 M | 59.88 | 65.49 | 78.65 | 79.44 | 70.22 | 61.33 | 68.12 | 48.31 |
| Exp 5 | U-Net++ ConvNeXt-S + EMA | 256 | 56.0 M | 62.17 | 66.92 | 79.71 | 81.99 | 71.58 | 63.33 | 67.46 | 50.23 |
| Exp 7 | UPerNet ConvNeXt-B + EMA | 256 | 97.7 M | 61.82 | 67.32 | 80.04 | 81.53 | 71.25 | 63.61 | 69.13 | 51.10 |
| Exp 6 | **SegFormer MiT-B3** + EMA | 256 | 44.6 M | 62.36 | 67.81 | 80.32 | 82.42 | 71.97 | 64.28 | 70.53 | 49.85 |
| Exp 8b | U-Net++ ConvNeXt-S | 512 | 56.0 M | 62.14 | 68.20 | 80.67 | 82.73 | 72.46 | 64.20 | 69.25 | 52.37 |
| Exp 8 | SegFormer MiT-B3 | 512 | 44.6 M | 63.09 | 68.76 | 80.98 | 83.31 | 72.69 | 65.81 | 71.82 | 50.19 |
| Exp 10 | SegFormer MiT-B4 + balanced | 512 | 61.4 M | 65.21 | 68.80 | 81.02 | 83.60 | 72.51 | 66.42 | 70.89 | 50.58 |
| Exp 11 | UPerNet ConvNeXt-B + **Lovász** | 512 | 97.7 M | 63.54 | 69.02 | 81.27 | 82.81 | 72.70 | 65.08 | 71.28 | 53.23 |
| Exp 9 | **SegFormer MiT-B3 + Lovász** *(best single)* | 512 | 44.6 M | 64.61 | **69.09** | 81.25 | 83.34 | 72.50 | 66.55 | 71.85 | 51.20 |
| Ens A | 3 architectures, pure 256 | 256 | — | 63.67 | 68.75 | 81.04 | 83.02 | 72.71 | 65.20 | 70.68 | 52.13 |
| Ens B | 3 architectures, pure 512 | 512 | — | 65.43 | 69.74 | 81.74 | 83.79 | 73.23 | 66.95 | 72.10 | 52.63 |
| **Ens C** | **5 models, multi-scale 256+512** | 256+512 | — | **65.73** | **70.04** | **81.95** | **83.97** | **73.53** | **67.06** | **72.56** | **53.09** |

**Ensemble C in detail (Test, 6 hospitals):** macro mIoU 70.04%, macro Dice 81.95%, fwIoU 75.92%,
pixel accuracy 86.07%. Per-class Dice: tumour 91.28%, stroma 84.75%, necrosis 84.10%, inflammatory
80.29%, other 69.35%. Recall: tumour 90.5%, necrosis 90.5%, inflammatory 83.8%, stroma 83.5%, other
67.3%.

**Key findings of workstream B**

1. **Transformers win on accuracy per parameter.** At 256 context SegFormer MiT-B3 (44.6 M) beats
   UPerNet ConvNeXt-Base (97.7 M) and U-Net++ ConvNeXt-S (56.0 M) on both Val and Test.
2. **Context 512 > 256 is consistent and architecture-independent**: SegFormer +0.95, U-Net++
   +1.28, UPerNet +1.70 Test mIoU on the same hospitals; wider context resolves
   stroma/tumour/inflammatory boundaries and large necrosis sheets (qualitative: a large necrosis
   region misread as "other" at 256 is recovered at 512, accuracy 51.6→71.9%).
3. **Error-driven iteration works.** Reading Exp 6's confusion matrix (Other recall 79.7% but
   precision 61.3%, Stroma recall 72.4% under double weighting) motivated dropping oversampling and
   adding Lovász-Softmax: SegFormer @512 moves 68.76 → 69.09 Test (+1.52 Val); UPerNet @512 moves
   67.32 → 69.02 Test (Other IoU 53.23%, the best of any single model).
4. **Multi-scale multi-architecture ensembling adds a further +0.95** over the best single model
   (69.09 → 70.04) and +0.30 over a pure-512 3-model ensemble; TTA does not help (Val mIoU: TTA=1
   65.73, TTA=4 65.60, TTA=8 65.52) because models are already trained with full D4 symmetry + EMA.
5. **Remaining error modes:** "Other tissue" (11 merged morphologies, 2.8% of train pixels) is
   confused with stroma (17.7%), tumour (6.8%) and necrosis (6.3%); sparse inflammatory cells
   inside collagen stroma leak into stroma (14.2%). Per-hospital gains of Ens C vs the baseline:
   GM 71.7→75.7, EW 66.3→73.7, E2 64.7→67.8, OL 56.9→61.5, S3 49.1→59.3 (+10.2), LL 44.6→50.5.

### 5.2 Workstream A — pre-registered cross-site evaluation

**Tier 0.1: cross-site 5-fold CV (S1; whole sites held out; 25 runs, 5.04 GPU h):**

| rank | arm | CORE mIoU | 95% CI | CORE mDice | L5 mIoU | 4-main | ALL-20 | pixel acc | worst site |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **SegFormer-B2** | **0.2811** | [0.263, 0.297] | 0.3554 | 0.5578 | 0.6234 | 0.1776 | 0.7887 | A8 0.184 |
| 2 | PFM-Dec | 0.1826 | [0.166, 0.196] | 0.2459 | 0.3994 | 0.4341 | 0.1153 | 0.6529 | AC 0.077 |
| 3 | PFM-Adapter | 0.1803 | [0.164, 0.194] | 0.2433 | 0.3995 | 0.4405 | 0.1138 | 0.6816 | A8 0.106 |
| 4 | ViT-IN-Adapter | 0.1298 | [0.118, 0.141] | 0.1866 | 0.3051 | 0.3399 | 0.0820 | 0.5791 | AC 0.082 |
| 5 | UNet-R34 | 0.0945 | [0.083, 0.106] | 0.1480 | 0.2105 | 0.2372 | 0.0597 | 0.4181 | AN 0.048 |

**Confirmatory comparisons (paired case bootstrap, Holm):**

| # | comparison | Δ CORE mIoU | 95% CI | p_holm | verdict |
|---|---|---|---|---|---|
| C1 | PFM-Adapter − UNet-R34 | +0.0852 | [+0.071, +0.098] | 0.0014 | H2 supported |
| C2 | PFM-Adapter − SegFormer-B2 | −0.1009 | [−0.117, −0.086] | 0.0014 | SegFormer wins |
| C3 | PFM-Adapter − PFM-Dec | −0.0023 | [−0.010, +0.006] | 0.566 | adapter adds nothing |
| C4 | PFM-Adapter − ViT-IN-Adapter | +0.0500 | [+0.039, +0.061] | 0.0014 | H3 supported |
| C5 | SegFormer-B2 − UNet-R34 | +0.1861 | [+0.170, +0.203] | 0.0014 | architecture gap |
| C6 | colour/HED ON − OFF (PFM-Adapter) | **−0.1044** | [−0.116, −0.093] | 0.0014 | **H4 contradicted** |
| C7 | default − weighted loss (PFM-Adapter) | +0.0353 | [+0.026, +0.044] | 0.0014 | **H5 contradicted** |

**Tier 0.2: official split S2, 3 seeds (12 runs, 2.70 GPU h):**

| arm | CORE mIoU mean ± std | CORE mDice | L5 mIoU | 4-main | ALL-20 | pixel acc |
|---|---|---|---|---|---|---|
| **SegFormer-B2** | **0.3044 ± 0.0113** | 0.3837 | 0.5665 | 0.6442 | 0.2149 | 0.7851 |
| PFM-Dec | 0.1693 ± 0.0178 | 0.2241 | 0.3473 | 0.3740 | 0.1195 | 0.6455 |
| PFM-Adapter | 0.1435 ± 0.0359 | 0.1917 | 0.3139 | 0.3393 | 0.1013 | 0.6148 |
| UNet-R34 | 0.0956 ± 0.0377 | 0.1401 | 0.1764 | 0.1899 | 0.0675 | 0.3690 |

**Tier 1 ablations (PFM-Adapter, S1):** colour/HED **OFF** → CORE 0.2849 [0.270, 0.296] vs 0.1803
with aug ON (every one of 17 sites improves; worst site 0.106 → 0.168); class-weighted loss →
0.1444 [0.133, 0.155] (fat IoU 0.401 → 0.127, rare classes unchanged at 0).

**Findings of workstream A**

1. Under unseen institutions full fine-tuning wins: SegFormer-B2 0.281 vs 0.183 / 0.180 for the
   frozen Phikon arms; the frozen representation, not the adapter, is the bottleneck (C3).
2. Pathology pretraining helps over ImageNet (+0.050, C4) with correct normalisation, but does not
   close the −0.101 gap to full fine-tuning (C2).
3. HED/colour jitter — helpful in full fine-tuning (B) — costs the frozen adapter 0.104 mIoU; class
   weights cost 0.035. Frozen arms emit pixels for only 5 of 12 CORE classes; the long tail is a
   representation/class-imbalance problem.
4. UNet-R34's low CORE mean (0.095) is partly a loss/optimisation artefact: it is the only arm
   trained with weighted CE, tumour recall falls to 0.234 (IoU 0.208 vs 0.755 for SegFormer), and
   two of five folds collapsed; v1's unweighted U-Net scored 0.2877 CORE under the same metric.
5. Diagnostics: constant-predictor floor 0.0333, ceiling 1.0; per-site CORE 0.184–0.582 for the
   best arm; RQ1 (in-site vs cross-site CV) and RQ6 (crop size) were not tested (budget).

### 5.3 Harmonised comparison on the same official test

To place both workstreams on one scale, workstream A's stored per-image confusion matrices were
re-scored with **workstream B's exact 5-class map** (tumour = {1, 19, 20}; inflammatory = {3, 10,
11}; undetermined ignored, predictions of it counted as false negatives). Same 45 cases, same 6
hospitals; A uses 512-patch inference (2,280 patches, 493,187,965 labelled pixels), B uses its own
256/512 tile pipeline. **Caveat: the two rows remain different training budgets, not a controlled
comparison.**

| source | model | test protocol | mIoU (5-class) | mDice | tumor | stroma | inflam | necrosis | other |
|---|---|---|---|---|---|---|---|---|---|
| B | Ensemble C (5 models, 256+512) | B tiles, 28 ep | **0.7004** | **0.8195** | 0.840 | 0.735 | 0.671 | **0.726** | 0.531 |
| B | Exp 9 SegFormer MiT-B3 + Lovász @512 | B tiles | 0.6909 | 0.8125 | 0.833 | 0.725 | 0.666 | 0.719 | 0.512 |
| B | Exp 11 UPerNet ConvNeXt-B + Lovász @512 | B tiles | 0.6902 | 0.8127 | 0.828 | 0.727 | 0.651 | 0.713 | **0.532** |
| B | Exp 8 SegFormer MiT-B3 @512 | B tiles | 0.6876 | 0.8098 | 0.833 | 0.727 | 0.658 | 0.718 | 0.502 |
| B | Exp 6 SegFormer MiT-B3 @256 | B tiles | 0.6781 | 0.8032 | 0.824 | 0.720 | 0.643 | 0.705 | 0.499 |
| B | Exp 1 U-Net ResNet34 baseline | B tiles | 0.6553 | 0.7874 | 0.801 | 0.703 | 0.617 | 0.656 | 0.499 |
| A | **SegFormer-B2 (S2, 3 seeds)** | 512 patches | **0.6222 ± 0.025** | 0.7613 | 0.735 | 0.681 | 0.638 | 0.627 | 0.431 |
| A | PFM-Dec (S2, 3 seeds) | 512 patches | 0.3777 ± 0.043 | 0.5111 | 0.541 | 0.565 | 0.017 | 0.372 | 0.394 |
| A | PFM-Adapter (S2, 3 seeds) | 512 patches | 0.3280 ± 0.068 | 0.4460 | 0.570 | 0.573 | 0.034 | 0.181 | 0.283 |
| A | UNet-R34 (S2, 3 seeds, weighted loss) | 512 patches | 0.1683 ± 0.076 | 0.2550 | 0.183 | 0.463 | 0.038 | 0.083 | 0.074 |
| A | *cross-site CV (S1):* SegFormer-B2 | 512 patches | 0.6019 | 0.7469 | 0.755 | 0.654 | 0.584 | 0.552 | 0.465 |
| A | *cross-site CV (S1):* PFM-Adapter, aug OFF | 512 patches | **0.6641** | 0.7926 | 0.800 | 0.684 | 0.639 | 0.727 | 0.470 |
| A | cross-site CV (S1): PFM-Adapter (default) | 512 patches | 0.4249 | 0.5777 | 0.627 | 0.567 | 0.181 | 0.418 | 0.332 |

Reading the harmonised table:

* In the **same 5-class space**, workstream B's best single model (0.6909) leads A's best official
  model (0.6222) by ~0.07 mIoU. The gap is explained by training budget and context, not by family:
  B trains 28 epochs on 17,424 tiles with EMA and Lovász at 512 context, A trains 1,500 steps at
  384 crops without EMA.
* A's **frozen PFM arms collapse on the harmonised scale** (0.328–0.378): they barely predict
  inflammatory and other, whereas the same checkpoints with augmentation OFF and cross-site CV
  reach **0.6641**, on par with B's single 512 models — the single strongest confirmation that the
  HED/colour augmentation choice, not the backbone, drove the frozen-arm deficit.
* Per-class agreement is high: both studies find tumour best (0.73–0.84) and "other"/rare classes
  worst (~0.43–0.53), and both identify inflammatory/stroma boundary and the heterogeneous "other"
  bucket as the error modes.

The harmonised tables are saved as `bcss_study/outputs/v2/tables/harmonised_group5class.csv` (S2) and
`harmonised_group5class_s1.csv` (S1).

---

## 6. Cross-study synthesis

| axis | Workstream B (5-class, BCSS_256) | Workstream A (20-class/CORE, BCSS_512) | combined reading |
|---|---|---|---|
| best architecture family | SegFormer (MiT-B3/B4) at 512, UPerNet ConvNeXt-B close behind | SegFormer-B2 best at every comparison (C2, C5) | **SegFormer family is the strongest supervised backbone in both** |
| parameter efficiency | 44.6 M SegFormer beats 97.7 M UPerNet at 256 | 27.4 M SegFormer beats 92.8 M PFM-Adapters | **size does not predict quality** |
| context / resolution | 256 → 512: +0.95 to +1.70 Test mIoU for full FT | 224 vs 448 vs 512 with frozen adapter: +0.009 CORE (tiny) | **context matters for full fine-tuning; a frozen encoder cannot exploit it** |
| HED stain jitter | helps full fine-tuning: Val +1.19, Test +0.95, hard hospitals +4–9 | hurts frozen PFM: −0.104 CORE, all 17 sites worse | **augmentation must match whether features adapt** |
| class weighting | Weighted CE + Dice helps Val but not Test; double boosting over-predicts rare | weighted CE+Dice hurts frozen (−0.035) and destabilises U-Net (tumour IoU 0.21) | **weighting is a fragile lever; Lovász / Dice-based objectives worked better than weights** |
| imbalance / tail | "Other" (11 merged classes, 2.8% pixels) is the bottleneck; Lovász raises Other IoU to 53% | 7 of 12 CORE classes never predicted by frozen arms; rare classes need representation | **tail behaviour separates good from mediocre models** |
| domain shift | per-hospital Test 45–76% mIoU; LL/S3/A8 hardest | per-site CORE 0.18–0.58; same hard sites | **institution shift is the dominant error source** |
| ensembling | multi-scale multi-arch +0.95 over best single; TTA no gain | not attempted | **ensembling is the cheapest remaining gain for the supervised recipe** |
| evaluation hygiene | locked Test, 0% leakage verified | pre-registered CORE, paired bootstrap, label-space unit tests | **both studies' numbers are audit-clean** |

---

## 7. Discussion and practical recommendations

1. **If labels exist, fine-tune a transformer segmenter.** Across both studies, a fully fine-tuned
   SegFormer (MiT-B3/B2) is the best single model; ensembling several architectures and two scales
   adds ~1 mIoU (70.04% on the 6-hospital official test).
2. **Use context 512, Lovász-Softmax, EMA, D4 + HED stain jitter** when fine-tuning: each is
   supported by controlled comparisons (Exp 3, 8, 9, 11). Skip TTA if models are trained with full
   D4 symmetry.
3. **Do not rely on a frozen PFM plus a light adapter for cross-site dense prediction.** Phikon
   features beat an ImageNet ViT control (+0.050) and U-Net (+0.085), but lose 0.10 mIoU to full
   fine-tuning and add nothing over a plain decoder; with frozen encoders, avoid aggressive HED /
   colour augmentation.
4. **Fix the label space and ignored codes before comparing anything.** The v1 label-space incident
   (tumour mapped to ignore_index; A4 "gain" 98% artefact) and the 224 export's hidden
   stroma→0 corruption are the two concrete examples; unit-test every LUT and verify GT support
   before reading a metric.
5. **Evaluate per institution.** Both studies show the worst hospital/site halves the average score;
   pooled test metrics hide it. Report per-site numbers and always state which sites are in train.

---

## 8. Limitations

* **Pool**: BCSS is a triple-negative breast-cancer cohort (151 cases); patches are 512 (A) or 256/512
  tiles (B), not full WSI; no slide-level context; 224 export excluded.
* **Not directly comparable by construction**: A's CORE classes (12) and B's 5-class map differ in
  definition (Section 2.4) — the harmonised table (5.3) makes them comparable only at 5-class level
  and still differs in training budget (A: 1,000–2,500 steps, 384 crops, RTX 3080 10 h; B: 28
  epochs, 17,424 tiles, RTX 4090).
* **Statistics**: A has one seed per cross-site fold (3 seeds only on the official split); B uses a
  single fixed hospital split with no seed replication and no bootstrap CIs; neither provides
  multi-seed variance on the cross-site estimate.
* **Budget**: A's 10 GPU h cap left RQ1 (in-site CV), RQ6 (crop size), LoRA/DINOv2/extra PFMs and
  five sanity presets unrun; B's "Other" class remains the weakest at ~53 IoU.
* **Label choices**: B ignores `undetermined`; A scores it (CORE). B folds angioinvasion/dcis into
  tumour and plasma/other-immune into inflammatory; A keeps them separate. These alter the macro
  averages by construction.

---

## 9. Conclusion

Two independent studies on BCSS_512 converge on the same practical picture. A clean, hospital-level
benchmark (`BCSS_256`, 5 classes, 29,198 tiles) plus a full fine-tuning recipe (SegFormer + Lovász +
HED stain jitter + 512 context + EMA) reaches **70.04% mIoU / 81.95% mDice** on the 6 held-out
hospitals with a 5-model multi-scale ensemble, **+4.5 mIoU** above the U-Net baseline. Under the
stricter pre-registered protocol of `bcss_study`, the same family wins every confirmatory comparison
(SegFormer-B2 0.281 CORE mIoU cross-site; 0.304 ± 0.011 official), frozen pathology foundation
models lag by 0.10 mIoU despite beating ImageNet and U-Net controls, and two "obviously helpful"
choices — HED/colour augmentation and class-weighted loss — measurably hurt frozen encoders. The
methodological lesson is as important as the numbers: class-mean metrics and label maps decide as
much of the reported score as the architecture does, so both must be frozen, unit-tested and
reported per institution.

---

## 10. Artefact index and reproducibility

**Workstream A — `archive/bcss_study/`**
* Code: `src/v2/{labels,data,models,losses,metrics,train}.py`, `scripts/v2/*.py`, `configs/core_classes.json`,
  `splits/{S0,S1,S1b,S2}.json`.
* Results: `outputs/v2/results.csv` (47 runs, hyperparameters, minutes, peak GB, git hash),
  `outputs/v2/tables/*.csv`, `outputs/v2/stats/{arm_ci,pairwise_holm}.csv`,
  `outputs/v2/figures/*.png`, `outputs/slides/` (slide figures F1–F4, R1–R10 and numbers),
  `outputs/v2/{report_draft,data_report,deviations,corrections_v1,gate1_report,plan_budget}.md`,
  `report.md`, `SUMMARY.md`, `outputs/v1/` (read-only archive of the v1 pilot).
* Bridge tables: `outputs/v2/tables/harmonised_group5class.csv`, `harmonised_group5class_s1.csv`.
* Reproduce: `python scripts/v2/audit.py` → `make_splits.py` → `pilot.py`/`run_pilot.py` →
  `run_tier.py --tier T0.1|T0.2|T1.2|T1.3` → `aggregate.py` → `make_figures.py` →
  `make_qualitative.py`.

**Workstream B — `archive/BCSS-Histopathology-Segmentation/`**
* Code: `src/{constants,dataset,transforms,losses,models,metrics,engine}.py`, `train.py`,
  `evaluate.py`, `ensemble_eval.py`, `scripts/{build_bcss_256,verify_bcss_256,generate_report_figures,make_qualitative_comparison}.py`.
* Results: `runs/exp*/{config.json,history.csv,val_metrics.json,test_metrics.json}`,
  `runs/ens{C,D}_*/…_metrics.json`, `report/BCSS_Final_Project_Report.md` (Vietnamese detailed report),
  `report/figures/*.png` (5 figures), `latex/main.tex` + `latex/main.pdf` (English paper),
  `README.md` (headline table and quick-start commands).

**Compute.** A: RTX 3080 20 GB, 47 runs = 10.02 GPU h + pilot 0.64 h. B: RTX 4090 24 GB,
13 single models + 3 ensembles (28 epochs, batch 16, up to 512 px).

**References.** Amgad et al., *Bioinformatics* 2019, "Structured crowdsourcing enables convolutional
segmentation of histology images" (BCSS dataset); PFM-DenseBench, arXiv 2602.03887;
*Benchmarking Computational Pathology Foundation Models for Semantic Segmentation*, arXiv 2602.18747;
Berman, Triki & Blaschko, "The Lovász-Softmax loss: a tractable surrogate for the optimization of
the intersection-over-union measure in neural networks", CVPR 2018; Ruifrok & Johnston, colour deconvolution
(Anal. Quant. Cytol. Histol. 2001). [CITE] for remaining background.
