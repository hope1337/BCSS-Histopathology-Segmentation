# Deviations from the protocol (documented, smallest possible)

1. **CONCH and UNI are not accessible.** `MahmoodLab/CONCH` and `MahmoodLab/UNI` are gated on the
   Hugging Face Hub and return HTTP 401 without an authorised token (`HF_TOKEN` is not set on this
   machine). Per the instructions ("never block on it"), E1/E2/E3 were run with the accessible
   pathology backbone **Phikon (`owkin/phikon`, ViT-B/16, 86M)** and the CONCH cell of the matrix was
   dropped. The E4 control uses `google/vit-base-patch16-224-in21k` (also ViT-B/16, ImageNet), so the
   pathology-pretraining comparison stays architecture-matched (ViT-B/16 vs ViT-B/16).
2. **`BCSS_512` has no test split.** The provided `val_512` split (2768 patches / 45 TCGA cases) is
   used as `test_final`; 15% of the `train_512` cases (16 / 106) form `internal_val` for early
   stopping only. No group overlaps (asserted in `scripts/make_splits.py`).
3. **Effective batch 16 with batch_size 4 x grad_accum 4** at 512px instead of the largest fitting
   batch (measured 10.4 GB at bs=8 for a 19.6M U-Net). The frozen-PFM + CNN-adapter and LoRA models
   need more activation memory, so bs=4 was kept for every experiment to make the comparison uniform.
4. **Epoch budget is 16 (12 for the LoRA runs, 20 for the 224-px ablation) instead of "max 60".**
   Compute is the binding constraint (RTX 3080 20 GB, ~4-5 min per epoch at 512px). The cosine
   schedule is set to the same budget so the LR still anneals to zero; early stopping patience 6
   (5 for the shorter LoRA runs) on internal-val mIoU. Runs that hit the wall-clock cap are logged.
5. **Seeds: one per configuration.** Every final configuration was launched with seed 0 only; the
   GPU budget (RTX 3080, ~5h of wall clock for the 9 completed runs) did not allow repeating the
   matrix. Tables therefore report single-seed numbers with a `seeds` column and the case-level
   bootstrap CI instead of a std that would imply repetition. This is the most important deviation:
   differences below ~0.03 mIoU are not resolvable here.
6. **A3 class weights** use `1/sqrt(frequency)` computed from the full pixel scan of `train_512`
   (`outputs/cache/train_class_counts.npy`), normalised to mean 1 over classes present in train.
7. **The optional 224 (`BCSS/`) sanity run and the optional linear probe were not run** — the 224
   folder is a different export (3 merged classes) with a leaky patch-level split, and compute was
   reserved for the priority order given in the protocol.
8. `make_patches_ori.py` in the data root was not used; the 224 patches on disk were not produced by
   it (it writes `_size512` names), see `outputs/data_report.md`.
9. **488 of 5087 `train_final` patches (9.6%) were dropped** because their mask is 100% `outside_roi`
   (589 / 6000 in the whole train split, 9.8%). They carry no supervision and a batch made only of
   them makes `CrossEntropyLoss` return NaN. `internal_val` and `test_final` are left untouched so the
   reported metrics still cover the full provided split.
10. **Ablation coverage is partial.** Ran: A1 at 224, 448 and 512 (resolution), A2 (LoRA r64 vs
    r16), A4 (main5 vs full21). Not run: A3 (CE vs CE+Dice, with/without inverse-sqrt class weights)
    and the optional 224 (`BCSS/`) sanity run, 3-seed repeats and the linear probe — the remaining
    GPU budget went to A1/A2/A4, which cover three of the four paper claims and the label-space
    comparison the report needs. The A3 configs exist and are reproducible with
    `python scripts/run_all.py --configs a3_e2_ce a3_e2_wce a3_e2_wce_dice --seeds 0`.
11. **Model-selection rule.** The best checkpoint per run is the one with the highest internal-val
    mIoU; `test_final` is only evaluated once at the end of each run, after training has stopped.
    Test numbers were collected in `metrics_test.json` per run and never fed back into any choice.
