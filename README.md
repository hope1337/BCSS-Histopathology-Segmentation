# Breast Cancer Semantic Segmentation (BCSS) — Leak-Free Cross-Hospital Pipeline

End-to-end PyTorch pipeline for 5-class breast cancer histopathology semantic segmentation (*Tumor, Stroma, Inflammatory, Necrosis, Other tissue*) on TCGA-BCSS (Amgad et al., *Bioinformatics* 2019), featuring:

- **Pixel-level Data Audit & Leak-Free Reconstruction (`BCSS_256`):** Eliminates the 100% patient/slide leakage, hidden `stroma -> 0` label corruption (~7–9% of stroma patches), and `outside_roi` conflation present in the Kaggle `224×224` split.
- **Strict Hospital-Level Split (0% Institute / Patient / Slide Overlap):** `Train` (11 hospitals, 88 patients, 17,424 tiles), `Val` (4 hospitals, 18 patients, 3,319 tiles), and the official 6-hospital hold-out `Test` benchmark (`E2, EW, GM, LL, OL, S3`, 45 patients, 8,455 tiles).
- **Histopathology-Specific Recipe:** Ruifrok–Johnston Optical-Density **HED Stain Jitter**, $D_4$ dihedral augmentation, **Weighted CE + Batch Multi-Class Dice + Lovász-Softmax** (`ignore_index=255`), `AdamW` differential LR, native `bfloat16` AMP, and Model EMA.
- **13 Single Models + 3 Ensembles (256 vs. 512 Context Study):** Comparing `U-Net`, `DeepLabV3+`, `U-Net++ (ConvNeXt-S)`, `UPerNet (ConvNeXt-B)`, and `SegFormer (MiT-B3 / MiT-B4)`, culminating in a 5-model **Multi-Scale (`256 + 512`) & Multi-Architecture Ensemble** achieving **70.04% Macro mIoU** and **81.95% Macro Dice** on the 6 official unseen hold-out hospitals.

## Headline Results (Official 6-Hospital Hold-Out Test, 8,455 Tiles)

| Experiment | Model / Configuration | Scale | Val mIoU | **Test mIoU** | **Test mDice** | Tumor IoU | Stroma IoU | Inflam. IoU | Necrosis IoU | Other IoU |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exp 1 | U-Net (`ResNet34`) — Baseline CE | 256 | 55.73% | 65.53% | 78.74% | 80.10% | 70.33% | 61.72% | 65.60% | 49.92% |
| Exp 4 | DeepLabV3+ (`ResNet50d`) + EMA | 256 | 59.88% | 65.49% | 78.65% | 79.44% | 70.22% | 61.33% | 68.12% | 48.31% |
| Exp 5 | U-Net++ (`ConvNeXt-Small IN22k`) + EMA | 256 | 62.17% | 66.92% | 79.71% | 81.99% | 71.58% | 63.33% | 67.46% | 50.23% |
| Exp 6 | SegFormer (`MiT-B3`) + EMA | 256 | 62.36% | 67.81% | 80.32% | 82.42% | 71.97% | 64.28% | 70.53% | 49.85% |
| Exp 8 | SegFormer (`MiT-B3`) @ 512 | 512 | 63.09% | 68.76% | 80.98% | 83.31% | 72.69% | 65.81% | 71.82% | 50.19% |
| Exp 10 | SegFormer (`MiT-B4`) @ 512 Balanced | 512 | **65.21%** | 68.80% | 81.02% | **83.60%** | 72.51% | 66.42% | 70.89% | 50.58% |
| Exp 11 | UPerNet (`ConvNeXt-Base`) + Lovász @ 512 | 512 | 63.54% | 69.02% | **81.27%** | 82.81% | **72.70%** | 65.08% | 71.28% | **53.23%** |
| Exp 9 | **SegFormer (`MiT-B3`) + Lovász @ 512** | 512 | 64.61% | **69.09%** | 81.25% | 83.34% | 72.50% | **66.55%** | **71.85%** | 51.20% |
| **Ens C** | **Grand Multi-Scale `256+512` (5 Models)** | **256+512** | **65.73%** | **70.04%** | **81.95%** | **83.97%** | **73.53%** | **67.06%** | **72.56%** | **53.09%** |

## Repository Structure

```text
├── src/                         # Core PyTorch dataset, HED stain aug, losses, models, metrics & engine
├── scripts/
│   ├── build_bcss_256.py        # Reconstruct leak-free 256×256 dataset from BCSS_512
│   ├── verify_bcss_256.py       # Automated 0% leakage, shape & pixel-count integrity verification
│   ├── generate_report_figures.py
│   └── make_qualitative_comparison.py
├── train.py                     # Unified training CLI (256 & 512, AMP bf16, EMA, Lovász-Softmax)
├── evaluate.py                  # Standalone evaluator with D4 TTA & per-hospital diagnostics
├── ensemble_eval.py             # Multi-architecture & multi-scale (256+512) probability ensemble
├── runs/                        # Saved configs, training histories, Val/Test JSON metrics & plots (weights gitignored)
├── report/                      # Detailed Vietnamese report + high-resolution figures
└── latex/                       # English academic LaTeX report (main.tex, references.bib, main.pdf)
```

## Quick Start

```bash
# 1. Install dependencies
pip install torch torchvision segmentation-models-pytorch timm albumentations opencv-python-headless scikit-learn matplotlib tqdm

# 2. Download BCSS_512 from Kaggle into data/BCSS_512, then build & verify leak-free BCSS_256
python scripts/build_bcss_256.py
python scripts/verify_bcss_256.py

# 3. Train best single model (SegFormer MiT-B3 + Lovász-Softmax @ 512)
python train.py --exp-name exp9_ctx512_segformer_b3_lovasz \
  --dataset 512 --arch segformer --encoder mit_b3 \
  --loss wce_dice_lovasz --aug histopath --sampler random --ema \
  --epochs 28 --batch-size 16 --lr 3e-4 --encoder-lr-mult 0.4 --patience 10

# 4. Evaluate Multi-Scale Multi-Architecture Ensemble on hold-out Test
python ensemble_eval.py \
  --exps runs/exp10_ctx512_segformer_b4 runs/exp9_ctx512_segformer_b3_lovasz \
         runs/exp11_ctx512_upernet_convnext_b_lovasz runs/exp6_segformer_mit_b3 runs/exp5_unetpp_convnext_s \
  --weights 0.30 0.25 0.20 0.125 0.125 --split test --tta 1 --out-dir runs/ensC_multiscale_5models
```


---

## Part B — `bcss_study`: pre-registered cross-site study (v2) + v1 pilot

This repository also contains the complementary study `bcss_study/`, which asks whether a frozen
pathology foundation model (Phikon) with a decoder or CNN adapter generalises to unseen institutions
better than a fully fine-tuned supervised segmenter (BCSS_512, 20 classes / CORE = 12 classes,
leave-institution-out splits, 47 runs, 10.02 GPU h; pre-registered RQ1–RQ6 and Holm-corrected
paired case bootstrap).

- `bcss_study/` — source (`src/`, `scripts/`, `configs/`, `splits/`), reports (`report.md`,
  `SUMMARY.md`, `outputs/data_report.md`, `outputs/v2/deviations.md`), tables/figures
  (`outputs/v2/{tables,stats,figures}`, `outputs/slides/`), archived v1 results (`outputs/v1/`).
- `BCSS_Combined_Study_Report.md` — end-to-end synthesis of both repositories (same 45-case,
  6-hospital official test; harmonised 5-class comparison re-scoring the bcss_study checkpoints in
  this repository's label map).
- `slides_v2/` — 24 slide figures (PNG+SVG, 300 dpi) with `manifest_v2.md`,
  `numbers_for_slides_v2.md`, `verification.md` and `gpu_proposal.md`.
- Model checkpoints are not stored in git (see `.gitignore`); the handover archives
  `bcss_study_models_ALL.zip` (all 60 reported checkpoints, 15.9 GiB) and
  `bcss_study_models_DEMO.zip` (8 checkpoints, 1.76 GiB) are built separately and contain
  `manifest.csv`, `demo_example.py`, `code/`, `meta/` and `sample_data/`.
