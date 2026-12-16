"""Upload all 13 trained BCSS checkpoints + configs + Model Card to Hugging Face Hub.

Usage:
  1. Log in once with a Write token (https://huggingface.co/settings/tokens):
       conda activate machine-learning
       hf auth login
  2. Run:
       python scripts/upload_to_hf.py --repo-id manh6054/BCSS
"""

import argparse
import glob
import os
import tempfile
from huggingface_hub import HfApi, CommitOperationAdd

MODEL_CARD = """---
license: mit
tags:
  - medical-imaging
  - histopathology
  - semantic-segmentation
  - breast-cancer
  - bcss
  - pytorch
  - segformer
  - convnext
datasets:
  - TCGA-BCSS
metrics:
  - mean_iou
  - dice
---

# BCSS Histopathology Semantic Segmentation Checkpoints (5-Class, 0% Leakage)

Trained PyTorch checkpoints (`best.pt` + `config.json`) for 5-class breast cancer histopathology semantic segmentation (*Tumor, Stroma, Inflammatory, Necrosis, Other tissue*; `ignore_index=255` for `outside_roi`, `exclude`, `undetermined`) on a verified leak-free hospital-level split of TCGA-BCSS (11 train / 4 val / 6 official Amgad et al. 2019 hold-out test hospitals).

- **Code & English LaTeX Report:** https://github.com/hope1337/BCSS-Histopathology-Segmentation

## Benchmark Results (Official 6-Hospital Hold-Out Test, 8,455 Tiles)

| Folder | Model / Configuration | Scale | Val mIoU | **Test mIoU** | **Test mDice** |
|---|---|---:|---:|---:|---:|
| `exp1_baseline_unet_r34_ce` | U-Net (`ResNet34`) Baseline CE | 256 | 55.73% | 65.53% | 78.74% |
| `exp2_unet_r34_wce_dice` | U-Net (`ResNet34`) + WCE & Dice | 256 | 57.45% | 64.27% | 77.74% |
| `exp3_unet_r34_histopath_aug` | U-Net (`ResNet34`) + HED Stain Jitter | 256 | 58.64% | 65.22% | 78.46% |
| `exp3b_unet_r34_class_sampler` | U-Net (`ResNet34`) + Class Sampler | 256 | 59.33% | 64.76% | 78.05% |
| `exp4_deeplabv3p_r50d` | DeepLabV3+ (`ResNet50d`) + EMA | 256 | 59.88% | 65.49% | 78.65% |
| `exp5_unetpp_convnext_s` | U-Net++ (`ConvNeXt-Small IN22k`) + EMA *(Ens C)* | 256 | 62.17% | 66.92% | 79.71% |
| `exp6_segformer_mit_b3` | SegFormer (`MiT-B3`) + EMA *(Ens C)* | 256 | 62.36% | 67.81% | 80.32% |
| `exp7_upernet_convnext_b` | UPerNet (`ConvNeXt-Base IN22k`) + EMA | 256 | 61.82% | 67.32% | 80.04% |
| `exp8_ctx512_segformer_b3` | SegFormer (`MiT-B3`) @ 512 | 512 | 63.09% | 68.76% | 80.98% |
| `exp8b_ctx512_unetpp_convnext_s` | U-Net++ (`ConvNeXt-Small`) @ 512 | 512 | 62.14% | 68.20% | 80.67% |
| `exp9_ctx512_segformer_b3_lovasz` | **SegFormer (`MiT-B3`) + Lovasz @ 512** *(Best Single, Ens C)* | 512 | 64.61% | **69.09%** | 81.25% |
| `exp10_ctx512_segformer_b4` | SegFormer (`MiT-B4`) @ 512 Balanced *(Ens C)* | 512 | **65.21%** | 68.80% | 81.02% |
| `exp11_ctx512_upernet_convnext_b_lovasz` | UPerNet (`ConvNeXt-Base`) + Lovasz @ 512 *(Ens C)* | 512 | 63.54% | 69.02% | **81.27%** |
| **Ensemble C (5 models)** | `0.30 exp10 + 0.25 exp9 + 0.20 exp11 + 0.125 exp6 + 0.125 exp5` | **256+512** | **65.73%** | **70.04%** | **81.95%** |

## Quick Download

```python
from huggingface_hub import snapshot_download
snapshot_download(repo_id="manh6054/BCSS", local_dir=".")
```
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default="manh6054/BCSS")
    parser.add_argument("--include-zips", action="store_true", help="Also upload zipped checkpoint bundles")
    args = parser.parse_args()

    api = HfApi()
    user = api.whoami()
    print(f"Authenticated on Hugging Face as: {user.get('name')}")
    api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True)

    exps = sorted(
        d for d in glob.glob("runs/exp*")
        if os.path.exists(os.path.join(d, "best.pt")) and "exp0_sanity_overfit" not in d
    )

    ops = []
    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8") as tmp:
        tmp.write(MODEL_CARD)
        card_path = tmp.name

    try:
        ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card_path))
        for d in exps:
            for fn in ("best.pt", "config.json", "val_metrics.json", "test_metrics.json"):
                fp = os.path.join(d, fn)
                if os.path.exists(fp):
                    ops.append(CommitOperationAdd(path_in_repo=fp.replace("\\", "/"), path_or_fileobj=fp))

        if args.include_zips:
            for zp in ("bcss_checkpoints_ensembleC.zip", "bcss_checkpoints_all.zip"):
                if os.path.exists(zp):
                    ops.append(CommitOperationAdd(path_in_repo=zp, path_or_fileobj=zp))

        print(f"Uploading {len(ops)} files ({len(exps)} checkpoints) to https://huggingface.co/{args.repo_id} ...")
        api.create_commit(
            repo_id=args.repo_id,
            repo_type="model",
            operations=ops,
            commit_message="Upload all 13 trained BCSS segmentation checkpoints, configs, metrics, and model card",
        )
        print(f"DONE! View at: https://huggingface.co/{args.repo_id}/tree/main")
    finally:
        if os.path.exists(card_path):
            os.remove(card_path)


if __name__ == "__main__":
    main()
