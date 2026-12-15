# Corrections to v1 `outputs/v1/diagnosis.md` (note only — v1 is not edited again)

The v1 archive was frozen on 2026-12-14. Before freezing, the following numbers in v1
`diagnosis.md` were corrected from placeholder/inconsistent values; the archived copy already
contains the corrected text. This note records what changed and why, as required.

| v1 location | what was there | corrected value | reason |
|---|---|---|---|
| §9 overfit table, E2 row | `see a6_overfit64` placeholder after a killed run | 30 epochs, train loss 3.51→0.91, pixel acc 0.886, mIoU 0.3395 | the run was re-executed to completion with a saved metrics.json |
| §9 overfit table, U-Net row | 0.975 pixel acc / 0.671 mIoU (first run, no artifact) | 0.967 pixel acc / 0.5774 mIoU | first run was lost from disk; the re-run is the artefact of record; cudnn.benchmark makes repeated overfit runs vary by ~0.08 mIoU and ~0.01 pixel acc (both runs noted in the text) |
| §3 reproducibility | "across all 10 runs" | "across all 11 runs" | the corrected-space run `a5_e2_main5v2` was added |
| §2 merge table | E2 merged with A4's map = 0.6506 (difference −0.023 vs A4) | 0.6217 (difference +0.006) | the first merge dropped E2 predictions of tumour/outside instead of counting them as false negatives; fixed with an explicit void column; GT supports then match A4's exactly (max diff 0) |
| §2 decomposition | 106% label / −6% model | 98.3% label (+0.3579) / 1.7% model (+0.0062) | same fix as above |

No other v1 number was changed. The raw v1 artefacts (`outputs/v1/runs/*/metrics*.json`,
`test_confusions.npz`) were not touched.
