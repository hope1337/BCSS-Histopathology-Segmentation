"""R7: qualitative panels + saved predicted masks for best arm and baselines.

Selects 3 random cases (seed 7) + 3 worst cases (lowest per-case CORE mIoU of the best arm
on pooled S1 out-of-fold predictions), runs the fold checkpoints on CPU for one patch per case,
saves the predicted 20-class masks under outputs/slides/preds/, and renders R7a/R7b at 12.1x5.2 in.

Run: python scripts/slides_r7.py
"""
from __future__ import annotations

import gc
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # CPU inference; GPU may be busy with training
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from PIL import Image  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slide_style as S  # noqa: E402
from src.v2 import data as D  # noqa: E402
from src.v2.labels import build_train_lut, load_codes, valid_codes  # noqa: E402
from src.v2.metrics import CLASSES20, all_metrics, l5_groups  # noqa: E402
from src.v2.models import build  # noqa: E402

V2 = REPO / "outputs" / "v2"
RUNS = V2 / "runs"
PREDS = S.SLIDES / "preds"
SEED = 7
ARM_SHORT = {"unet_r34": "U-Net R34", "segformer_b2": "SegFormer-B2", "pfm_dec": "Phikon-Dec",
             "pfm_adapter": "Phikon-Adapter", "vitin_adapter": "ViT-B-IN", "pfm_lora": "LoRA"}
NORM = {"unet_r34": "imagenet", "segformer_b2": "imagenet", "pfm_dec": "imagenet",
        "pfm_adapter": "imagenet", "vitin_adapter": "half"}

meta = pd.read_csv(V2 / "patch_meta.csv")
name2set = dict(zip(meta["name"], meta["set"]))
name2site = dict(zip(meta["name"], meta["site"]))
s1 = json.loads((REPO / "splits/S1.json").read_text())
name2fold = {n: int(f["fold"]) for f in s1["folds"] for n in f["test"]}

# ---- best arm from the pooled S1 table (or compute from runs)
main_csv = S.TAB_DIR / "main_results.csv"
if main_csv.exists():
    best_arm = pd.read_csv(main_csv).sort_values("core_miou", ascending=False).iloc[0]["arm"]
else:
    best_arm = "segformer_b2"
print("best arm:", best_arm)

# ---- pooled OOF mats of the best arm -> per-case & per-patch metrics
mats_all, names_all = [], []
for f in range(5):
    d = RUNS / f"T0.1_{best_arm}_S1f{f}_s0"
    z = np.load(d / "test_confusions.npz", allow_pickle=True)
    mats_all.append(z["mats"].astype(np.int64))
    names_all.append(z["names"].astype(str))
mats = np.concatenate(mats_all)
names = np.concatenate(names_all)
df = pd.DataFrame({"name": names}).merge(meta, on="name", how="left")
df["patch_core_miou"] = [all_metrics(mats[i])["core_miou"] for i in range(len(df))]
case_metrics = {}
for c, g in df.groupby("case"):
    am = all_metrics(mats[g.index.values].sum(0))
    case_metrics[c] = {"core_miou": float(am["core_miou"]), "l5_miou": float(am["l5_miou"]),
                       "patches": int(len(g))}

sorted_cases = sorted(case_metrics)
worst3 = sorted(sorted_cases, key=lambda c: (case_metrics[c]["core_miou"], c))[:3]
rng = np.random.RandomState(SEED)
remaining = [c for c in sorted_cases if c not in worst3]
random3 = sorted(rng.choice(remaining, size=3, replace=False).tolist())
print("random:", [(c, round(case_metrics[c]["core_miou"], 3)) for c in random3])
print("worst:", [(c, round(case_metrics[c]["core_miou"], 3)) for c in worst3])

# ---- arms shown / saved
arm_order = pd.read_csv(main_csv)["arm"].tolist() if main_csv.exists() else [best_arm]
if "unet_r34" not in arm_order:
    arm_order = ["unet_r34"] + arm_order
if "segformer_b2" not in arm_order:
    arm_order = arm_order + ["segformer_b2"]
col_arms = [a for a in ["unet_r34", "segformer_b2"] if a in NORM]
extra = next((a for a in arm_order if a not in col_arms and a in NORM), None)
if extra is not None:
    col_arms.append(extra)
print("columns arms:", col_arms, "best_arm:", best_arm)
headers = ["Image", "Ground truth (L5)", ARM_SHORT.get(col_arms[0], col_arms[0]),
           ARM_SHORT.get(col_arms[1], col_arms[1])]
if len(col_arms) > 2:
    h3 = ARM_SHORT.get(col_arms[2], col_arms[2])
    headers.append(h3)

# ---- select one patch per case
code2name, _ = load_codes(S.ROOT / "gtruth_codes_512.tsv")
lut = build_train_lut(code2name)
groups = l5_groups()
class2l5 = np.zeros(len(CLASSES20), dtype=np.int64)
for gi, g in enumerate(groups):
    for c in g:
        class2l5[c] = gi


def code_to_l5(raw: np.ndarray) -> np.ndarray:
    cls = lut[np.clip(raw.astype(np.int64), 0, 255)]
    out = np.full(cls.shape, -1, dtype=np.int64)
    ok = cls != 255
    out[ok] = class2l5[cls[ok]]
    return out


def l5_to_rgb(l5: np.ndarray) -> np.ndarray:
    rgb = np.zeros(l5.shape + (3,), dtype=np.float32)
    for gi in range(5):
        rgb[l5 == gi] = to_rgb(S.L5_COLORS[gi])
    return rgb


selected = []
for kind, cases in [("random", random3), ("worst", worst3)]:
    for k, c in enumerate(cases):
        sub = df[df.case == c].sort_values("name")
        if kind == "worst":
            patch = sub.sort_values(["patch_core_miou", "name"]).iloc[0]["name"]
        else:
            patch = sub.iloc[int(np.random.RandomState(SEED + 100 + k).randint(0, len(sub)))]["name"]
        selected.append({"kind": kind, "case": c, "fold": name2fold[patch], "patch": patch,
                         "site": name2site[patch],
                         "case_core_miou": case_metrics[c]["core_miou"],
                         "case_l5_miou": case_metrics[c]["l5_miou"],
                         "patch_core_miou": float(sub.loc[sub.name == patch, "patch_core_miou"].iloc[0])})
print(json.dumps(selected, indent=1))

# ---- inference on CPU, fold checkpoint per patch; save predicted masks (20-class index PNG)
PREDS.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2)
norm_mean = np.array(D.NORM["imagenet"][0], dtype=np.float32).reshape(1, 1, 3)
norm_std = np.array(D.NORM["imagenet"][1], dtype=np.float32).reshape(1, 1, 3)

(PREDS / "selection.json").write_text(json.dumps({
    "best_arm": best_arm, "columns": col_arms, "column_headers": headers,
    "seed": SEED, "cases": selected,
    "checkpoints": {arm: f"outputs/v2/runs/T0.1_{arm}_S1f{{fold}}_s0/final.pt" for arm in col_arms},
}, indent=1), encoding="utf-8")

for arm in col_arms:
    todo_items = [it for it in selected
                  if not (PREDS / it["case"] / Path(it["patch"]).stem / f"{arm}.png").exists()]
    if not todo_items:
        print(f"masks already saved for {arm}; skipping inference")
        continue
    model = build(arm, len(CLASSES20), {})
    model.eval()
    for item in todo_items:
        ckpt = RUNS / f"T0.1_{arm}_S1f{item['fold']}_s0" / "final.pt"
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        del ck
        gc.collect()
        n = item["patch"]
        subdir = "train" if name2set[n] == "train" else "val"
        img = np.asarray(Image.open(S.ROOT / "BCSS_512" / f"{subdir}_512" / n).convert("RGB"), dtype=np.float32) / 255.0
        mean, std = (norm_mean, norm_std) if NORM[arm] == "imagenet" else (
            np.array(D.NORM["half"][0], np.float32).reshape(1, 1, 3), np.array(D.NORM["half"][1], np.float32).reshape(1, 1, 3))
        x = torch.from_numpy(((img - mean) / std).transpose(2, 0, 1)[None].astype(np.float32))
        with torch.no_grad():
            logits = model(x)
        pred = logits[0].argmax(0).cpu().numpy().astype(np.uint8)
        out_dir = PREDS / item["case"] / Path(n).stem
        out_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pred, mode="L").save(out_dir / f"{arm}.png")
        print("saved", out_dir / f"{arm}.png")
    del model
    gc.collect()

# ---- render R7a / R7b (3 rows x 5 cols, 12.1 x 5.2 in)
def render(items, name: str):
    fig = plt.figure(figsize=S.TARGET_SIZES[name])
    gs = fig.add_gridspec(3, 5, left=0.145, right=0.995, top=0.86, bottom=0.012, wspace=0.05, hspace=0.06)
    axes = np.empty((3, 5), dtype=object)
    for r, item in enumerate(items):
        n = item["patch"]
        sub = "train" if name2set[n] == "train" else "val"
        img = np.asarray(Image.open(S.ROOT / "BCSS_512" / f"{sub}_512" / n).convert("RGB"))
        raw_gt = np.asarray(Image.open(S.ROOT / "BCSS_512" / f"{sub}_mask_512" / n).convert("L"), dtype=np.uint8)
        gt_l5 = code_to_l5(raw_gt)
        panels = [img.astype(np.float32) / 255.0, l5_to_rgb(gt_l5)]
        for arm in col_arms:
            pred = np.asarray(Image.open(PREDS / item["case"] / Path(n).stem / f"{arm}.png"), dtype=np.int64)
            panels.append(l5_to_rgb(class2l5[pred]))
        for c in range(5):
            ax = fig.add_subplot(gs[r, c])
            axes[r, c] = ax
            ax.grid(False)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.imshow(panels[c], aspect="equal")
    fig.canvas.draw()
    for c in range(5):
        pos = axes[0, c].get_position()
        fig.text((pos.x0 + pos.x1) / 2, 0.925, headers[c], ha="center", va="bottom", fontsize=14, fontweight="bold")
    for r, item in enumerate(items):
        pos = axes[r, 0].get_position()
        yc = (pos.y0 + pos.y1) / 2
        fig.text(0.008, yc, f"{item['case']}\nCORE mIoU {item['case_core_miou']:.2f}",
                 ha="left", va="center", fontsize=14)
    return S.save(fig, name)


files_a = render([s for s in selected if s["kind"] == "random"], "R7a_qualitative_random")
files_b = render([s for s in selected if s["kind"] == "worst"], "R7b_qualitative_worst")

col_txt = " | ".join(headers[2:])
manifest = [
    {
        "figure": "R7a qualitative_random",
        "files": files_a + ["outputs/slides/preds/selection.json"],
        "source": f"S1 OOF patches; predicted masks from T0.1_*_S1f<fold>_s0/final.pt saved under outputs/slides/preds/<case>/<patch>/<arm>.png; 3 random cases (seed 7)",
        "caption": f"Qualitative panel, 3 random cases (seed 7): columns Image | GT (L5 colors) | {col_txt}. The overall best arm is {ARM_SHORT.get(best_arm, best_arm)}; column 5 is the best remaining (PFM) arm when the best arm is already column 4. Row label = case id and per-case CORE mIoU of {ARM_SHORT.get(best_arm, best_arm)}.",
        "key_numbers": ["; ".join(f"{c['case']} CORE {c['case_core_miou']:.3f} (site {c['site']}, fold {c['fold']})" for c in selected if c["kind"] == "random"),
                        f"columns: {col_txt}; best arm = {best_arm}"],
    },
    {
        "figure": "R7b qualitative_worst",
        "files": files_b + ["outputs/slides/preds/selection.json"],
        "source": "Same as R7a for the 3 worst cases of the best arm (lowest per-case CORE mIoU on pooled S1 OOF; the case's worst patch is shown)",
        "caption": f"Qualitative panel, 3 worst cases of the best arm ({ARM_SHORT.get(best_arm, best_arm)}): columns Image | GT (L5 colors) | {col_txt}. Row label = case id and per-case CORE mIoU; one patch per case (its lowest-IoU patch).",
        "key_numbers": ["; ".join(f"{c['case']} CORE {c['case_core_miou']:.3f} (site {c['site']}, fold {c['fold']})" for c in selected if c["kind"] == "worst"),
                        f"saved masks: outputs/slides/preds/<case>/<patch>/{{{','.join(col_arms)}}}.png"],
    },
]
(S.TAB_DIR / "manifest_r7.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
print("R7 done ->", S.SLIDES)
