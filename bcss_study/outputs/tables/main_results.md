# Main results (test_final = BCSS_512 val split, 2768 patches, never used for tuning)

mIoU/mDice are averaged over the classes present in the ground truth of test_final (21 possible tissue codes for full21, 5 for main5); code 0 (outside_roi) is ignored in both loss and metrics. Mean ± std is over seeds (1 seed -> no std).

| exp | model | labels | px | params (trainable) | seeds | val mIoU | test mIoU | test mDice | epochs | time/run (min) | peak GB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E0a | U-Net ResNet34 (full FT) | full21 | 512 | 24.4M (24.4M) | 1 | 0.2569 | 0.1950 | 0.2414 | 10 | 17 | 2.3 |
| E0b | SegFormer-B2 (full FT) | full21 | 512 | 27.4M (27.4M) | 1 | 0.3287 | 0.2539 | 0.3269 | 16 | 62 | 6.3 |
| E1 | Phikon frozen + decoder | full21 | 512 | 90.6M (4.2M) | 1 | 0.2961 | 0.2321 | 0.2947 | 16 | 38 | 2.9 |
| E2 | Phikon frozen + CNN adapter | full21 | 512 | 90.5M (4.1M) | 1 | 0.3159 | 0.2638 | 0.3392 | 16 | 48 | 6.2 |
| E3 | Phikon + LoRA r16 + decoder | full21 | 512 | 90.6M (4.2M) | 1 | 0.2836 | 0.2120 | 0.2639 | 10 | 47 | 1.9 |
| E4 | ViT-B ImageNet + CNN adapter | full21 | 512 | 90.5M (4.1M) | 1 | 0.2254 | 0.2088 | 0.2727 | 16 | 64 | 2.4 |
| A1 | E2 @ 224 | full21 | 224 | 90.5M (4.1M) | 1 | 0.3205 | 0.2544 | 0.3279 | 16 | 24 | 3.1 |
| A1 | E2 @ 448 | full21 | 448 | 90.5M (4.1M) | 1 | 0.3224 | 0.2582 | 0.3317 | 15 | 32 | 5.9 |
| A2 | E3 LoRA r64 | full21 | 512 | 90.7M (4.3M) | 1 | 0.2820 | 0.2241 | 0.2788 | 12 | 30 | 2.0 |
| A4 | E2 main5 labels | main5 | 512 | 90.5M (4.1M) | 1 | 0.6199 | 0.6279 | 0.7551 | 13 | 32 | 6.2 |
