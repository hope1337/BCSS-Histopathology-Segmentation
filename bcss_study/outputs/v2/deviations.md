# v2 deviations log

Every deviation from the v2 protocol, with the smallest possible change. Phase 0–1 entries; later
tiers append to this file.

## D1 — S1 fold acceptance (relaxation cascade, recorded)

Acceptance requires, for every CORE class and every fold: ≥2 training sites, ≥4 training cases,
and test-fold pixel share within ±50% of the pooled share. With 21 sites and 5 folds, whole-site
folds hold out 3–6 sites; rare CORE classes (`glandular_secretions` 12 sites, `other_immune_infiltrate`
7 sites) swing beyond ±50% in some folds for every sampled seed.

Relaxation applied in the protocol's order, stopping at the first level that passes:
1. strict (min 3 sites, ±50%) — fails on 3/5 folds (seed 0);
2. min sites 3 → still fails;
3. min sites 2 (the protocol's floor) — still fails on share;
4. **min sites 2, tolerance ±100%, share check waived for CORE classes whose pooled pixel share
   <0.5%** (`glandular_secretions` 0.05%, `other_immune_infiltrate` 0.25%) → passes for seed 0.
   Site coverage (≥2) and case coverage (≥4) stay enforced for all 12 CORE classes in all folds.
Final S1 (seed 0, level 4) is in `splits/S1.json` with `relaxation_level: 3` (0-indexed) and per-fold
`passes: true`. S0 passes at the strict level 0.

## D2 — Pilot size (4 GPU-hour budget)

The protocol asks: per arm family 2–3 LRs × 2 losses, eval every 1k steps up to 20k steps.
Measured throughput (RTX 3080, 384 crop, batch 4 × accum 4): UNet-R34 **0.87 s/step**,
PFM-Adapter **1.6–2.0 s/step** → 20k steps of one arm is 5–11 h, i.e. the full pilot alone is
~2–3 days on this GPU. With a 4 h budget the pilot was reduced to:
* arms: `unet_r34` (full fine-tune extreme) and `pfm_adapter` (frozen-PFM extreme) — the two arms
  whose optimal LR and loss-weight benefit differ most; the other arms inherit their family's result;
* LRs: 2 of the 3 listed per family (`unet_r34`: 6e-5, 2e-4; `pfm_adapter` 5e-4, 1e-3);
* losses: `ce_dice` and `wce_dice` (CE with 1/√freq weights + Dice) — both, as specified;
* **500 steps** per job (≈2 epochs of S0 train), eval at steps 250 and 500 on a 256-patch subsample
  of S0 val. The "gain < 0.005 over the next 3k steps" rule is therefore evaluated on a 250-step
  horizon and is reported as such; N_steps for the tiers is projected from the curve instead of
  measured, and flagged in `plan_budget.md`.

## D3 — Code layout

v1 modules under `src/` and `scripts/` are left untouched so that every archived v1 result stays
reproducible. v2 code lives in `src/v2/{labels,data,models,losses,metrics,train}.py` and
`scripts/v2/{audit,make_splits,pilot,run_pilot,archive_v1}.py` (the protocol listed flat
`src/{data,labels,...}.py`; `src/labels.py` etc. do not exist).

## D4 — Pilot monitoring subsample

S0 val is 1730 patches; pilot monitoring uses the first 256 patches of S0 val (full-val evaluation
costs ~35 s at 512 px). The 256 patches contain 7 CORE classes, not all 12 — mIoU on the pilot is
computed over present classes, so pilot values are **not comparable** with S1/S2 numbers.

## D5 — v1 archive excludes weight files

`outputs/v1/` holds metrics, configs, logs, tables, figures and per-image confusion matrices for all
10 v1 runs, but not the 8.2 GB of `*.pt` checkpoints (all v1 numbers derive from `test_confusions.npz`).
`outputs/v1/` is read-only.

## D6 — L5 merging is count-merging

Merging to L5/CORE is done from stored argmax confusion matrices (counts merged). This is exact for
argmax predictions; it equals "sum probabilities then argmax" except when two classes of the same
L5 group are the pixel's top-2. The primary metric (CORE mIoU) needs no merging at all.

## D7 — S1 built by a custom site assignment

The protocol specifies `StratifiedGroupKFold(group=site)`. With 21 sites → 5 folds it satisfied site
and case coverage but violated the ±50% pixel-share criterion for **3–5 CORE classes per fold** at
every seed (up to ±100% and, for `other_immune_infiltrate`, share 0.00 in one fold). After the D1
relaxation cascade still failed, the folds were rebuilt by a greedy + local-search assignment of whole
sites (`scripts/v2/make_s1_balanced.py`, objective = weighted log-ratio of per-fold class pixel
shares, 20–45 cases per fold), which is not a model-selection decision and uses label statistics only.
Residual: 1–2 rare CORE classes per fold remain outside ±50% (pool share ≤1.7%, classes that occur in
1–3 sites). Reported openly in `gate1_report.md` §2; per-class claims for those classes will be
reported with CIs only. `splits/S1.json` stores `passes_share50` and the failing classes per fold.

## D8 — Pilot loss/step choices extrapolated

N_steps for UNet (2500) is extrapolated beyond the 500-step pilot because the best setting was still
improving (+0.069 between steps 250 and 500); SegFormer-B2, PFM-LoRA and DINOv2 were not piloted at
all (budget) and inherit their family's settings. All are flagged in `gate1_report.md` §3 and can be
re-piloted if the budget allows.

## D9 — DataLoader workers reduced to 1 after memory failures

Two SegFormer S2 runs (seeds 0, 1) died with `MemoryError` (2–3 MB allocation) because the machine's
commit limit was nearly exhausted: each DataLoader worker imports torch/CUDA and costs 0.5–2 GB of
commit. After freeing the stuck driver, all remaining runs (2 SegFormer S2 retries, T1.2, T1.3) were
run with `workers=1`. The two retried runs restarted from zero because `workers` is part of the
config salt; the retries took 26.5 and 26.0 min (vs 16.5 min with 4 workers) and all finished.

## D10 — T0.2 has four arms, not three

Protocol: "top 3 arms by T0.1 pooled mIoU plus UNet-R34 if not included". Top-3 were SegFormer-B2
(0.281), PFM-Dec (0.183), PFM-Adapter (0.180); UNet-R34 was not in the top-3 and was therefore
added: 4 arms × 3 seeds = 12 runs (deducted from the 10 h budget).

## D11 — "Best PFM arm" for T1.2/T1.3

PFM-Dec (0.1826) and PFM-Adapter (0.1803) are statistically tied (C3 Δ = −0.002, p = 0.57). The two
Tier-1 ablations were run on **PFM-Adapter** because it is the arm of the pre-registered primary
comparisons (C1, C4); the tie is reported in `report_draft.md` §5.3/§7 and the ablation results are
not extrapolated to PFM-Dec.

## D12 — Budget stop at 10.02 GPU h

Total training time of the 47 runs is 10.02 h (approved Option B cap 10 h). After T0.1 (5.04 h),
T0.2 (2.71 h), T1.2 (0.83 h) and T1.3 (1.45 h) the cap was reached, so no further tiers ran and the
cut order was not needed. T1.3 (16–17 min/fold) ran ~2x slower per fold than T1.2 because the
weighted-loss runs ran while the machine was heavily loaded.

## D13 — Qualitative panels from S2 seed 0

The 6-random + 3-worst-case figure uses the final checkpoint of the best arm on the official split
(`T0.2_segformer_b2_S2f0_s0`, seed 0); its test CORE mIoU is 0.313 vs the 3-seed mean 0.304.
