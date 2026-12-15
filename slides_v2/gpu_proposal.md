# GPU proposal (NOT run)

Sequestered from `slides_v2/verification.md` V1. Nothing here was executed; estimates use the
measured minutes per run from `bcss_study/outputs/v2/results.csv` (RTX 3080 20 GB, one process,
`workers = 1` where noted).

| run | split | folds / seeds | steps | est. min/run | runs | GPU h |
|---|---|---|---|---:|---:|---:|
| SegFormer-B2, colour/HED **OFF**, CORE | S1 (cross-site CV) | 5 folds | 1500 | 15.6 | 5 | 1.30 |
| PFM-Adapter, colour/HED **OFF**, CORE | S2 (official) | 3 seeds | 1000 | 8.7 | 3 | 0.43 |
| **total** | | | | | 8 | **1.73 h** |

Measured per-run minutes (T0.1 SegFormer-B2, 5 folds: 15.6 min mean; T0.2 PFM-Adapter, 3 seeds:
8.7 min mean; T0.1 PFM-Adapter 11.6; T0.2 SegFormer-B2 23.0). Wall-clock is
~15% higher because of evaluation passes; the 6 h cap would cover both jobs.

Why each run matters:
1. **SegFormer-B2 aug OFF on S1** closes the missing cell of the 2 × 2 (backbone × augmentation)
   design behind the exploratory C8 comparison in V1: currently SegFormer is measured only with
   augmentation ON (0.2811 CORE) while PFM-Adapter is measured both ON (0.1803) and OFF (0.2849).
   Without it the claim "augmentation hurts only frozen encoders" is not fully identifiable — the
   SegFormer-ON vs PFM-Adapter-OFF gap could be either the augmentation effect on SegFormer or the
   PFM advantage.
2. **PFM-Adapter aug OFF on S2, 3 seeds** tests whether the S1 result (0.2849 vs SegFormer 0.2811)
   survives on the official split, where the same PFM-Adapter with aug ON scores 0.1435 ± 0.0359
   vs SegFormer 0.3044 ± 0.0113.

Command template (after approval):
`python scripts/v2/run_tier.py --tier T1.4 --arms segformer_b2 --split S1 --folds 0 1 2 3 4 --aug-off --steps 1500 --workers 1`
`python scripts/v2/run_tier.py --tier T1.5 --arms pfm_adapter --split S2 --seeds 0 1 2 --aug-off --steps 1000 --workers 1`
