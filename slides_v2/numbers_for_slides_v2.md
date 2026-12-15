# numbers_for_slides_v2 — every number used on the slides

Compiled by `slides_v2/scripts/make_docs.py`; every value is read from the artefact named in the manifest. Nothing is typed by hand.

## Verification (Part 0)

- V1 C8 (T1.2 aug OFF − SegFormer-B2, S1 CORE mIoU): Δ = +0.0038, 95% CI [-0.0079, +0.0141], p = 0.5220 (not distinguishable)
- V1 same pair in B 5-class map: Δ = +0.0622, 95% CI [+0.0445, +0.0804], p = 0.0002 (significant)
- V2 S2 SegFormer-B2 per seed: 31.30 / 29.16 / 30.86 % → mean 30.44 ± 1.13 %; the '29.09%' in the prior combined report is an error, corrected
- V3 confounds: Exp6→Exp8 & Exp5→Exp8b = context (+epochs 24→28/patience); Exp7→Exp11 also loss (Lovász) + sampler random → CONFOUNDED
- V4 ensemble weights are manual CLI (0.30/0.25/0.20/0.125/0.125), provenance unrecorded; 'Best single' Exp 9 is the Test maximum (Val maximum is Exp 10 65.21)
- V5 audit: patient leakage 151/151 VERIFIED; spatial overlap 93.60% VERIFIED; stroma→0 4.79% (CI 3.6–6.3, n=1003) vs B's claim 7–9% (NOT reproducible); code-0 tissue 79.2% with our rule vs B 78.6% (B's rule not stored; B's 50.1M pixel count ≠ 461.7M actual)
- V6 123 report numbers checked, 0 numeric mismatches; 2 text errors fixed (V2, V9) + 1 citation softened (V8, '0.25 MPP, 40×' → [CITE Amgad 2019])
- V7 harmonised S2 and S1 rows split into tables/harmonised_S2.csv and harmonised_S1.csv
- V8 '0.25 MPP, 40×' has no data source in either repo (filenames carry MPP-0)
- V9 Lovász citation in B is correct (Berman, Triki, Blaschko, CVPR 2018); corrected in the combined report; nothing edited inside B

## Figures

### s04_sample_triplet
- patch TCGA-C8-A26X-DX1_xmin8990_ymin27544_MPP-0_4096_2560_size512.png (site C8), same as A F1
- tumour 32.5% / stroma 21.6% / inflammatory 12.2% / necrosis 33.7% of valid pixels
- ignored 9.4%

### s06_site_gallery
- train sites AN, AR, C8; test sites EW, GM, LL (ignored≤20% cap, seed 7)

### s07_audit_224
- unique cases 151/151/151; overlap with 45 val_512 test cases 45/45/45
- stroma→0: 4.79% (95% CI 3.6–6.3%, n=1003); B claims 7–9%
- code-0 pixels: 461,704,605; tissue 79.2% / glass 20.8% (our rule lum>0.86, sat<0.12, 350 patches)
- spatial overlap 224-in-512 = 93.60% (geometry from filenames)
- 224 patches 30,760 / 5,429 / 4,021

### s08_class_distribution
- 12 CORE of 20 usable classes (>=8 cases AND >=4 sites)
- tumour 40.6%, stroma 36.7%, lymphocytic 10.9%, necrosis 6.8% of valid pixels

### s09_split_map
- B: train 11 sites / val 4 sites {C8,AN,A8,A1} / test 6 sites (official)
- A S2: train 15 sites / test 6 sites (same official split)
- A S1 fold test sites: f1 {A7,AR,E9,GM,HN}; f2 {AC,E2,LL}; f3 {AO,D8,OL,S3}; f4 {A1,A8,AN,AQ,EW}; f5 {A2,BH,C8,GI}

### s10_hed_augmentation
- B HEDStainJitter: alpha_range 0.15, beta_range 0.05; seeds 0–3
- alpha/beta per seed in tables/figure_data_data.json

### s13_B_models_bar
- Exp 1: 65.53%
- Exp 2: 64.27%
- Exp 3: 65.22%
- Exp 3b: 64.76%
- Exp 4: 65.49%
- Exp 5: 66.92%
- Exp 6: 67.81%
- Exp 7: 67.32%
- Exp 8: 68.76%
- Exp 8b: 68.20%
- Exp 9: 69.09%
- Exp 10: 68.80%
- Exp 11: 69.02%
- Ens A: 68.75%
- Ens B: 69.74%
- Ens C: 70.04%

### s13_B_context
- SegFormer 67.81→68.76 (+0.95); U-Net++ 66.92→68.20 (+1.28); UPerNet 67.32→69.02 (+1.70, CONFOUNDED with loss+sampler)

### s14_A_cv_bars
- PFM-Ad (aug OFF): 0.2849 [0.2697, 0.2963]
- SegFormer-B2: 0.2811 [0.2629, 0.2966]
- PFM-Dec: 0.1826 [0.1661, 0.1962]
- PFM-Adapter: 0.1803 [0.1645, 0.1939]
- PFM-Ad (weighted): 0.1444 [0.1332, 0.1547]
- ViT-IN-Adapter: 0.1298 [0.1180, 0.1411]
- UNet-R34: 0.0945 [0.0834, 0.1059]

### s14_A_forest
- C1 Ad−UNet: +0.0852 [+0.0714, +0.0976] (Holm-sig=True)
- C2 Ad−SegForm: -0.1009 [-0.1166, -0.0858] (Holm-sig=True)
- C3 Ad−Dec: -0.0023 [-0.0104, +0.0056] (Holm-sig=False)
- C4 Ad−ViT-IN: +0.0500 [+0.0388, +0.0607] (Holm-sig=True)
- C5 SegF−UNet: +0.1861 [+0.1695, +0.2029] (Holm-sig=True)
- C6 aug ON−OFF: -0.1044 [-0.1161, -0.0929] (Holm-sig=True)
- C7 def−weighted: +0.0353 [+0.0262, +0.0443] (Holm-sig=True)
- C8* T1.2−SegF: +0.0038 [-0.0079, +0.0141] (Holm-sig=False)

### s15_harmonised
- B (single seed): Ens C 70.04, Exp 9 69.09, Exp 11 69.02, Exp 8 68.76, Exp 6 67.81, Exp 1 65.53
- A (3 seeds, harmonised): PFM-Adapter 32.80±6.79, PFM-Dec 37.77±4.27, SegFormer-B2 62.22±2.49, UNet-R34 16.83±7.55
- note: not a controlled comparison (1–2.5k steps vs 28 epochs)

### s16_per_hospital
- Hosp LL: Exp1 44.62 → Ens C 50.54 (Δ +5.92)
- Hosp S3: Exp1 49.09 → Ens C 59.32 (Δ +10.23)
- Hosp OL: Exp1 56.93 → Ens C 61.48 (Δ +4.55)
- Hosp E2: Exp1 64.71 → Ens C 67.82 (Δ +3.11)
- Hosp EW: Exp1 66.33 → Ens C 73.70 (Δ +7.37)
- Hosp GM: Exp1 71.72 → Ens C 75.65 (Δ +3.93)

### s16_confusion_EnsC
- row-normalised confusion (diagonal = recall %): tumor 90.5, stroma 83.5, inflam 83.8, necrosis 90.5, other 67.3

### s17_qualitative_B
- E2 TCGA-E2-A1LI: tile valid 100%, acc U-Net Exp1 55.8% / SegFormer Exp9 71.8% / Ensemble C 71.9%
- EW TCGA-EW-A6SB: tile valid 100%, acc U-Net Exp1 39.4% / SegFormer Exp9 39.2% / Ensemble C 39.1%
- GM TCGA-GM-A2DH: tile valid 94%, acc U-Net Exp1 58.2% / SegFormer Exp9 69.7% / Ensemble C 66.1%
- Ensemble C weights 0.30/0.25/0.20/0.125/0.125, TTA=1
- 3 tiles selected by B's make_qualitative_comparison.py rule; first 3 hospitals E2, EW, GM

### s17_qualitative_A_worst
- TCGA-A8-A07O: CORE mIoU 0.120
- TCGA-AR-A0TU: CORE mIoU 0.127
- TCGA-AR-A5QQ: CORE mIoU 0.152
- *U-Net trained with weighted CE+Dice (tumour IoU 0.208)

### s18_label_lesson
- 21-class mIoU 0.2638 → 13 learnable classes 0.3653 → corrected 5-group 0.6404
- invalid A4 0.6279; E2 scored with A4's map 0.6217; ceiling 0.7222

### appendix/A_site_heatmap
- 17 sites × 5 arms, range 0.184–0.582 (SegFormer-B2); excluded sites AQ, GI, HN, S3 (<1% pixels)

### appendix/A_official_S2
- segformer_b2: seeds [31.3, 29.16, 30.86] → mean 30.44 ± 1.13
- pfm_dec: seeds [16.57, 18.86, 15.35] → mean 16.93 ± 1.78
- pfm_adapter: seeds [15.75, 10.28, 17.03] → mean 14.35 ± 3.59
- unet_r34: seeds [7.31, 7.46, 13.92] → mean 9.56 ± 3.77

### appendix/B_ablation
- Val: {'Exp 1': 55.73, 'Exp 2': 57.46, 'Exp 3': 58.64, 'Exp 3b': 59.33}
- Test: {'Exp 1': 65.54, 'Exp 2': 64.27, 'Exp 3': 65.22, 'Exp 3b': 64.76}

### appendix/B_split_class_share
- Train: tumor 41.8%, stroma 35.5%, inflammatory 12.6%, necrosis 7.3%, other_tissue 2.8%
- Val: tumor 41.7%, stroma 35.3%, inflammatory 12.1%, necrosis 8.7%, other_tissue 2.1%
- Test: tumor 38.0%, stroma 40.0%, inflammatory 14.2%, necrosis 4.8%, other_tissue 3.0%

### appendix/A_label_map
- tumour {1 tumor, 19 angioinvasion, 20 dcis}; stroma {2}; inflammatory {3 lymphocytic, 10 plasma, 11 other immune}; necrosis {4}; other {5,6,8,9,12,13,14,16,17,18,21}; ignore {0,7,15}

### appendix/size_vs_miou
- A S2 params (M): SegFormer-B2 27.4, PFM-Dec 91.9, PFM-Adapter 92.8, UNet 24.4; mIoU 62.22 / 37.77 / 32.80 / 16.83
- B singles: params 24.4–97.7M, Test mIoU 64.27–69.09

### appendix/s15_harmonised_S1
- PFM-Ad (aug OFF) 0.6641
- SegFormer-B2 0.6019
- PFM-Adapter 0.4249
- PFM-Dec 0.4231
- PFM-Ad (weighted) 0.3479
- ViT-IN-Adapter 0.3221
- UNet-R34 0.2115

### appendix/A_pilot
- UNet-R34 2e-4 wce_dice 0.110→0.179; PFM-Adapter 5e-4 ce_dice 0.134→0.116; chosen steps 2500/1500/1000

