# SUMMARY — BCSS dense segmentation: does a frozen PFM + CNN adapter win?

Study run end-to-end on this machine (RTX 3080 20 GB, torch 2.11.0+cu128) on the Kaggle BCSS
patches (Amgad et al. 2019, H&E breast cancer). Every number below was produced by runs in
`outputs/runs/`; no value is copied from a paper. Protocol: `README.md`. Deviations and their
reasons: `outputs/deviations.md`. Data audit: `outputs/data_report.md`.

## What was run

`BCSS_512`: 6000 train / 2768 test 512x512 patches from 151 TCGA cases, masks with codes 0–21
(code 0 = `outside_roi` → `ignore_index` in loss and metrics). Splits grouped by **TCGA case**:
4599 train (488 all-background patches dropped), 913 internal-val for checkpoint selection,
2768 = `test_final` (the provided val split, never used for tuning). CE+Dice, AdamW (wd 1e-4),
cosine with 3-epoch warmup, bf16 AMP, effective batch 16, flips/rot90/mild colour jitter,
best checkpoint by internal-val mIoU, **one seed per configuration** (compute bound).

| id | model | labels | px | params (trainable) | test mIoU | test mDice | val mIoU | min | peak GB |
|---|---|---|---|---|---|---|---|---|---|
| E0a | U-Net ResNet34, full FT | full21 | 512 | 24.4M (24.4M) | 0.1950 | 0.2414 | 0.2569 | 17 | 2.3 |
| E0b | SegFormer-B2, full FT | full21 | 512 | 27.4M (27.4M) | 0.2539 | 0.3269 | 0.3287 | 62 | 6.3 |
| E1 | Phikon frozen + conv decoder | full21 | 512 | 90.6M (4.2M) | 0.2321 | 0.2947 | 0.2961 | 38 | 2.9 |
| E2 | Phikon frozen + CNN adapter | full21 | 512 | 90.5M (4.1M) | **0.2638** | **0.3392** | 0.3159 | 48 | 6.2 |
| E3 | Phikon + LoRA r16 + decoder | full21 | 512 | 90.6M (4.2M) | 0.2120 | 0.2639 | 0.2836 | 47 | 1.9 |
| E4 | ViT-B ImageNet + CNN adapter | full21 | 512 | 90.5M (4.1M) | 0.2088 | 0.2727 | 0.2254 | 64 | 2.4 |
| A1 | E2 @ 224 px | full21 | 224 | 90.5M (4.1M) | 0.2544 | 0.3279 | 0.3205 | 24 | 3.1 |
| A1 | E2 @ 448 px | full21 | 448 | 90.5M (4.1M) | 0.2582 | 0.3317 | 0.3224 | 32 | 5.9 |
| A2 | Phikon + LoRA r64 + decoder | full21 | 512 | 90.7M (4.3M) | 0.2241 | 0.2788 | 0.2820 | 30 | 2.0 |
| A4 | E2 @ main5 labels | main5 | 512 | 90.5M (4.1M) | 0.6279 | 0.7551 | 0.6199 | 32 | 6.2 |

Bootstrap 95% CI on `test_final` (1000 replicates, seed 0): E2 0.2546–0.3015 over images and
0.2484–0.3379 over cases; E0b 0.2461–0.2758 / 0.2385–0.3073. Full tables:
`outputs/tables/main_results.md`, `per_class_iou_top3.md`, `bootstrap_ci.csv`.
CONCH and UNI are gated (HTTP 401, no `HF_TOKEN`) and were skipped; Phikon is the PFM and E4 is
the architecture-matched (ViT-B/16, ImageNet) control.

## Five findings

1. **A CNN adapter on a frozen PFM is the best full-21 model — but not significantly so.** E2
   (0.2638) beats the plain frozen decoder E1 (0.2321, +0.032) and the fully fine-tuned
   SegFormer-B2 (0.2539, +0.010). The case-level CIs overlap almost completely, so claim **(a) is
   only weakly supported** at this budget: the adapter helps over a bare decoder, not over a
   well-tuned supervised transformer.
2. **Parameter count does not predict dense quality (claim b holds).** The 24.4M fully-trainable
   U-Net is the worst model (0.1950); models at ~90M total score anywhere from 0.2088 (E4) to
   0.2638 (E2); the 27.4M SegFormer beats two of the three 90M models. Ranking tracks pretraining
   and decoder design, not size — `outputs/figures/params_vs_miou.png`.
3. **Pathology pretraining dominates adaptation style.** With an identical CNN adapter and decoder,
   Phikon (E2 0.2638) beats ImageNet ViT-B (E4 0.2088) by +0.055 mIoU, and by +0.09 on internal val
   (0.3159 vs 0.2254). This is the single largest effect measured and the cleanest result of the study.
4. **LoRA is the weakest adaptation and its rank saturates immediately (claim c supported).**
   r16 = 0.2120, r64 = 0.2241 (+0.012 for 4x the rank), both *below* the frozen encoder with a
   plain conv decoder (E1 0.2321) and far below the CNN adapter. Caveat: the LoRA runs used
   batch 2 with 12 epochs (memory), so part of the gap is budget, not method.
5. **Input resolution matters, but very little between 224 and 512 px (claim d only directionally).**
   224 → 0.2544, 448 → 0.2582, 512 → 0.2638: monotone, +0.009 for 4x the pixels, while 224 trains
   in half the time (24 vs 48 min) and a third of the memory of the 512-px A1 run. The large,
   reliable effect is label granularity: 5 merged classes reach 0.6279 mIoU versus 0.2638 for 21
   codes, with the gap carried by rare classes (tumour 0.832, stroma 0.727, lymphocytic 0.520,
   necrosis 0.726, fat 0.627, but 0.000 for `lymphatics`, `undetermined`, `angioinvasion`,
   `other_immune`, `glandular_secretions`).

## Known limitations

* **One seed per configuration.** Differences below ~0.03 mIoU are not resolvable; the case-level
  bootstrap (±0.04–0.05) is the honest uncertainty, and all headline comparisons in findings 1–4
  sit inside or near it except finding 3.
* Short schedule (12–16 epochs) and 4599 patches / 90 training cases: absolute mIoU is far below
  BCSS papers trained on full WSI cohorts, so this is an *arm comparison*, not a SOTA claim.
* `BCSS_512` ships no test split: `test_final` is the official `val_512` (45 cases); internal-val
  cases are disjoint from it but the cohort is small and TNBC-enriched.
* Rare classes are effectively unsupervised (0 pixels in train for `metaplasia_NOS`, `nerve`,
  `other`; <0.05% for several others), which caps full-21 mIoU.
* CONCH/UNI gated; A3 (CE vs CE+Dice / class weights) and the optional 224 sanity run and linear
  probe were cut by the compute budget. A1@448 and A2 were prioritised instead. Nothing was tuned
  on `test_final`.
