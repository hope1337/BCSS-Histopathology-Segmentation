"""Part B slide assets: results figures + tables from outputs/v2 Tier-0.1 runs (read-only, CPU).

Run:  python scripts/slides_part_b.py
Available now: 4 arms x 5 cross-site folds (T0.1, S1, seed 0). Missing items are recorded as TODO
in outputs/slides/tables/manifest_b.json and in figure_manifest.md.
"""
from __future__ import annotations

import gc
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import to_hex  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slide_style as S  # noqa: E402
from src.v2.metrics import CLASSES20, CORE_IDX, CORE_NAMES, all_metrics, l5_groups, merge  # noqa: E402

S.ensure_dirs()

B = 5000
SEED = 12345
V2 = REPO / "outputs" / "v2"
RUNS = V2 / "runs"
meta = pd.read_csv(V2 / "patch_meta.csv")[["name", "case", "site"]]
manifest_b: list[dict] = []
todo_b: list[str] = []
summary_b: dict = {}
ARM_ORDER = ["pfm_adapter", "segformer_b2", "pfm_dec", "unet_r34"]


def label_of(arm: str) -> str:
    return S.ARM_LABELS.get(arm, arm)


# ============================================================================ load runs =========
def discover_s1_runs():
    groups: dict[tuple, dict[int, dict]] = {}
    for d in sorted(RUNS.iterdir()):
        mf, cf = d / "metrics.json", d / "test_confusions.npz"
        if not (mf.exists() and cf.exists()):
            continue
        m = json.loads(mf.read_text())
        cfg = m.get("config", {})
        if cfg.get("tier") != "T0.1" or cfg.get("split") != "S1" or cfg.get("seed") != 0:
            continue
        aug = "off" if (cfg.get("aug", {}).get("hed", 0) == 0 and cfg.get("aug", {}).get("color", 0) == 0) else "on"
        key = (cfg["arm"], aug, cfg.get("loss"))
        z = np.load(cf, allow_pickle=True)
        groups.setdefault(key, {})[int(cfg["fold"])] = {
            "run_id": d.name, "mats": z["mats"].astype(np.int64), "names": z["names"].astype(str),
            "metrics": m, "config": cfg,
        }
    return groups


groups = discover_s1_runs()
arms: dict[str, dict] = {}
for (arm, aug, loss), folds in groups.items():
    if aug != "on" or sorted(folds) != [0, 1, 2, 3, 4]:
        if aug == "on":
            todo_b.append(f"TODO: waiting for 5 complete S1 folds for arm '{arm}' (found folds {sorted(folds)})")
        continue
    arms[arm] = {"folds": folds, "loss": loss}

ARM_ORDER = [a for a in ARM_ORDER if a in arms] + [a for a in arms if a not in ARM_ORDER]
print("arms with 5 S1 folds:", ARM_ORDER)

# pooled out-of-fold mats per arm + case cube
mats_by_arm, df_ref, cube_by_arm, cases_ref = {}, None, {}, None
for arm in ARM_ORDER:
    lst = [arms[arm]["folds"][f] for f in range(5)]
    mats = np.concatenate([r["mats"] for r in lst])
    names = np.concatenate([r["names"] for r in lst])
    df = pd.DataFrame({"name": names}).merge(meta, on="name", how="left")
    assert df.site.notna().all(), "unmatched patch names"
    assert len(set(names)) == len(names) == 7680, f"expected 7680 unique OOF patches, got {len(set(names))}"
    if df_ref is None:
        df_ref = df
        cases_ref = sorted(df.case.unique())
        assert len(cases_ref) == 151
    else:
        assert list(df.case) == list(df_ref.case) and list(df.site) == list(df_ref.site)
    cube = np.stack([mats[df.case.values == c].sum(0) for c in cases_ref])  # (151,20,20)
    mats_by_arm[arm] = mats
    cube_by_arm[arm] = cube
A, C = len(ARM_ORDER), len(cases_ref)
cube_all = np.stack([cube_by_arm[a] for a in ARM_ORDER], 0).astype(np.float64)
print("A,C =", A, C)

# ---- point estimates
point = {a: all_metrics(mats_by_arm[a].sum(0)) for a in ARM_ORDER}

# ---- paired case bootstrap (shared resample indices across arms); cached under outputs/slides/tables
BOOT_CACHE = S.TAB_DIR / ".cache_boot.npz"
MET_KEYS = ["core_miou", "core_mdice", "l5_miou", "m4main_iou", "all20_miou", "pixel_acc"]
cached = None
if BOOT_CACHE.exists():
    zc = np.load(BOOT_CACHE, allow_pickle=True)
    if list(zc["arms"]) == ARM_ORDER and list(zc["cases"]) == cases_ref:
        cached = zc
if cached is not None:
    boot_metrics = {k: cached[k] for k in MET_KEYS}
    boot_pc = cached["boot_pc"]
    print("  bootstrap loaded from cache")
else:
    rng = np.random.RandomState(SEED)
    boot_metrics = {k: np.zeros((B, A)) for k in MET_KEYS}
    boot_pc = np.zeros((B, A, len(CORE_NAMES)))
    for b in range(B):
        w = np.bincount(rng.randint(0, C, size=C), minlength=C).astype(np.float64)
        m_b = np.tensordot(cube_all, w, axes=([1], [0]))  # (A,20,20)
        for a in range(A):
            r = all_metrics(m_b[a])
            for k in MET_KEYS:
                boot_metrics[k][b, a] = r[k]
            boot_pc[b, a, :] = [r["core_per_class_iou"][n] for n in CORE_NAMES]
        if b % 1000 == 0:
            print(f"  bootstrap {b}/{B}", flush=True)
    np.savez_compressed(BOOT_CACHE, arms=np.array(ARM_ORDER, dtype=object),
                        cases=np.array(cases_ref, dtype=object), boot_pc=boot_pc, **boot_metrics)

# ---- per-arm params (build on CPU; cached) + runtime
PARAMS_CACHE = S.TAB_DIR / ".cache_params.json"
params_cache = json.loads(PARAMS_CACHE.read_text()) if PARAMS_CACHE.exists() else {}


def arm_params(arm: str) -> tuple[float | None, float | None]:
    if arm in params_cache:
        v = params_cache[arm]
        return (v[0], v[1]) if v else (None, None)
    try:
        from src.v2.models import build as build_model
        m = build_model(arm, len(CLASSES20), {})
        tot = sum(p.numel() for p in m.parameters())
        tr = sum(p.numel() for p in m.parameters() if p.requires_grad)
        del m
        gc.collect()
        params_cache[arm] = [tot / 1e6, tr / 1e6]
        PARAMS_CACHE.write_text(json.dumps(params_cache, indent=1), encoding="utf-8")
        return tot / 1e6, tr / 1e6
    except Exception as e:  # noqa: BLE001
        print("param build failed for", arm, repr(e)[:160])
        return None, None


run_minutes = {a: [arms[a]["folds"][f]["metrics"]["minutes"] for f in range(5)] for a in ARM_ORDER}
run_peak = {a: [arms[a]["folds"][f]["metrics"]["peak_gb"] for f in range(5)] for a in ARM_ORDER}
run_steps = {a: int(arms[a]["folds"][0]["config"]["steps"]) for a in ARM_ORDER}
run_loss = {a: arms[a]["loss"] for a in ARM_ORDER}

# ---- per-site CORE mIoU (sites with >=1% of valid pixels)
site_row = {}
site_px = {}
for arm in ARM_ORDER:
    for s in sorted(df_ref.site.unique()):
        msk = df_ref.site.values == s
        m = mats_by_arm[arm][msk].sum(0)
        site_row.setdefault((arm, s), all_metrics(m)["core_miou"])
        site_px[s] = int(m.sum())
tot_valid = sum(site_px.values())
keep_sites = sorted([s for s in site_px if site_px[s] >= 0.01 * tot_valid])
drop_sites = sorted(set(site_px) - set(keep_sites))
print("sites kept:", keep_sites, "dropped (<1% valid px):", drop_sites)

# ============================================================================ R1 ================
rows = []
for a, arm in enumerate(ARM_ORDER):
    pt = point[arm]
    lo, hi = np.percentile(boot_metrics["core_miou"][:, a], [2.5, 97.5])
    dlo, dhi = np.percentile(boot_metrics["core_mdice"][:, a], [2.5, 97.5])
    worst_s = min(keep_sites, key=lambda s: site_row[(arm, s)])
    totM, trM = arm_params(arm)
    mins = run_minutes[arm]
    rows.append({
        "arm": arm, "model": label_of(arm),
        "steps": run_steps[arm], "loss": run_loss[arm],
        "core_miou": pt["core_miou"], "core_miou_lo": lo, "core_miou_hi": hi,
        "core_mdice": pt["core_mdice"], "core_mdice_lo": dlo, "core_mdice_hi": dhi,
        "l5_miou": pt["l5_miou"], "m4main_iou": pt["m4main_iou"],
        "all20_miou": pt["all20_miou"], "pixel_acc": pt["pixel_acc"],
        "worst_site": worst_s, "worst_site_miou": site_row[(arm, worst_s)],
        "mean_site_miou": float(np.mean([site_row[(arm, s)] for s in keep_sites])),
        "n_sites_kept": len(keep_sites),
        "params_total_M": totM, "params_trainable_M": trM,
        "minutes_mean": float(np.mean(mins)), "minutes_min": float(np.min(mins)), "minutes_max": float(np.max(mins)),
        "peak_gb_max": float(np.max(run_peak[arm])),
        "official_s2": "pending (no T0.2 runs yet)",
    })
r1 = pd.DataFrame(rows).sort_values("core_miou", ascending=False).reset_index(drop=True)
r1.insert(0, "rank", np.arange(1, len(r1) + 1))
r1.to_csv(S.TAB_DIR / "main_results.csv", index=False)
print(r1[["arm", "core_miou", "core_miou_lo", "core_miou_hi", "core_mdice", "l5_miou", "worst_site", "worst_site_miou"]].round(4).to_string(index=False))

# clean PNG table
fig, ax = plt.subplots(figsize=S.FIGSIZE_TALL)
ax.axis("off")
ax.grid(False)


def fmt_ci(pt, lo, hi):
    return f"{pt:.3f}\n[{lo:.3f}, {hi:.3f}]"


cell = []
for _, r in r1.iterrows():
    cell.append([
        r["model"],
        fmt_ci(r["core_miou"], r["core_miou_lo"], r["core_miou_hi"]),
        f"{r['core_mdice']:.3f}",
        f"{r['l5_miou']:.3f}",
        f"{r['worst_site']} ({r['worst_site_miou']:.3f})",
        f"{r['params_total_M']:.1f} / {r['params_trainable_M']:.1f}" if pd.notna(r["params_total_M"]) else "n/a",
        f"{r['minutes_mean']:.1f}",
    ])
col_labels = ["Arm", "CORE mIoU\n[95% CI]", "CORE\nmDice", "L5\nmIoU", "Worst site\n(CORE mIoU)", "Params M\n(total / train)", "min / run"]
tbl = ax.table(cellText=cell, colLabels=col_labels, cellLoc="center",
               bbox=[0.0, 0.22, 1.0, 0.74],
               colWidths=[0.25, 0.15, 0.09, 0.08, 0.17, 0.16, 0.10])
tbl.auto_set_font_size(False)
tbl.set_fontsize(14)
for (ri, ci), cellobj in tbl.get_celld().items():
    cellobj.set_edgecolor("#BFBFBF")
    if ri == 0:
        cellobj.set_facecolor("#EFEFEF")
        cellobj.set_text_props(fontweight="bold")
    elif ri == 1:
        cellobj.set_facecolor("#E8F1FA")
ax.text(0.5, 0.03,
        "Cross-site CV (S1, 5 folds, 151 cases OOF, seed 0). CI = 95% paired case bootstrap (B=5000). "
        "Worst site = min over sites with >=1% valid px.\nParams from live CPU build (20-class head). "
        "Official S2 split (3 seeds): pending — no T0.2 runs yet.",
        transform=ax.transAxes, ha="center", va="bottom", fontsize=14)
fig.subplots_adjust(left=0.02, right=0.98, top=0.97, bottom=0.13)
files_r1 = S.save(fig, "R1_main_results", tight=True)
manifest_b.append({
    "figure": "R1 main_results",
    "files": files_r1 + ["outputs/slides/tables/main_results.csv"],
    "source": "outputs/v2/runs/T0.1_*_S1f*_s0/{metrics.json,test_confusions.npz} + patch_meta.csv; params from src/v2/models.py build; final T0.1 schedule (all arms x 5 folds complete)",
    "caption": f"Cross-site 5-fold CV (S1) on the final T0.1 schedule: CORE mIoU with 95% case-bootstrap CI, CORE mDice, L5 mIoU, worst-site mIoU and model size for all {len(r1)} arms. Best arm is {r1.iloc[0]['model']} ({r1.iloc[0]['core_miou']:.3f}); the 1000/1500/2500-step T0.1 schedule leaves the frozen arms well below their v1 16-epoch level (see sanity checks).",
    "key_numbers": [f"{r1.iloc[0]['model']} best: CORE mIoU {r1.iloc[0]['core_miou']:.3f} [{r1.iloc[0]['core_miou_lo']:.3f}, {r1.iloc[0]['core_miou_hi']:.3f}]",
                    f"worst arm {r1.iloc[-1]['model']}: {r1.iloc[-1]['core_miou']:.3f} [{r1.iloc[-1]['core_miou_lo']:.3f}, {r1.iloc[-1]['core_miou_hi']:.3f}]",
                    f"{len(r1)} arms; params {r1.iloc[0]['params_total_M']:.1f}M total / {r1.iloc[0]['params_trainable_M']:.1f}M trainable; official S2 pending"],
})

# ============================================================================ R2 ================
def arm_idx(a):
    return ARM_ORDER.index(a)


def sig_label(name, ia, ib):
    d = boot_metrics["core_miou"][:, ia] - boot_metrics["core_miou"][:, ib]
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return {"comparison": name, "arm_a": ARM_ORDER[ia], "arm_b": ARM_ORDER[ib],
            "delta_a_minus_b": float(boot_metrics["core_miou"][:, ia].mean() - boot_metrics["core_miou"][:, ib].mean()),
            "ci_lo": float(lo), "ci_hi": float(hi), "p_raw": float(max(p, 1.0 / B))}


pairs_spec = [
    ("C1: PFM-Adapter vs UNet-R34", "pfm_adapter", "unet_r34"),
    ("C2: PFM-Adapter vs SegFormer-B2", "pfm_adapter", "segformer_b2"),
    ("C3: PFM-Adapter vs PFM-Dec", "pfm_adapter", "pfm_dec"),
    ("C4: PFM-Adapter vs ViT-IN-Adapter", "pfm_adapter", "vitin_adapter"),
    ("C5: SegFormer-B2 vs UNet-R34", "segformer_b2", "unet_r34"),
    ("C6: colour/HED ON vs OFF", None, None),
    ("C7: default vs alternative loss", None, None),
]
pw = []
pending_pairs = []
for name, aa, bb in pairs_spec:
    if aa in arms and bb in arms:
        pw.append(sig_label(name, arm_idx(aa), arm_idx(bb)))
    else:
        pending_pairs.append(name)
pwd = pd.DataFrame(pw)
if len(pwd):
    order = np.argsort(pwd.p_raw.values)
    m = len(pwd)
    adj = np.empty(m)
    prev = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, pwd.p_raw.values[i] * (m - rank))
        prev = max(prev, val)
        adj[i] = prev
    pwd["p_holm"] = adj
    pwd["significant_holm"] = (pwd.p_holm < 0.05) & ((pwd.ci_lo > 0) | (pwd.ci_hi < 0))
pwd.to_csv(S.TAB_DIR / "pairwise_holm.csv", index=False)
print(pwd.round(4).to_string(index=False))
for p in pending_pairs:
    todo_b.append(f"TODO: waiting for runs to evaluate {p}")

fig, ax = plt.subplots(figsize=S.TARGET_SIZES["R2_forest_plot"])
SHORT_CMP = {
    "C1": "C1 Adapter - UNet",
    "C2": "C2 Adapter - SegFormer",
    "C3": "C3 Adapter - PFM-Dec",
    "C4": "C4 Adapter - ViT-IN",
    "C5": "C5 SegFormer - UNet",
    "C6": "C6 colour ON-OFF",
    "C7": "C7 loss default-alt",
}
y = np.arange(len(pwd))[::-1]
for yi, (_, r) in zip(y, pwd.iterrows()):
    col = S.PALETTE["tumor"] if r["significant_holm"] else "#7F7F7F"
    ax.errorbar(r["delta_a_minus_b"], yi,
                xerr=[[r["delta_a_minus_b"] - r["ci_lo"]], [r["ci_hi"] - r["delta_a_minus_b"]]],
                fmt="o", color=col, ecolor=col, elinewidth=2.2, capsize=5, markersize=8)
    pstr = "p<=.001" if r["p_holm"] <= 0.0011 else f"p={r['p_holm']:.2f}"
    lab_txt = f"{r['delta_a_minus_b']:+.3f} {pstr}"
    ax.annotate(lab_txt, (r["delta_a_minus_b"], yi), textcoords="offset points", xytext=(0, 13),
                ha="center", va="bottom", fontsize=14)
ax.axvline(0.0, color="black", linestyle="--", linewidth=1.4)
ax.set_yticks(y)
ax.set_yticklabels([SHORT_CMP.get(r["comparison"].split(":")[0], r["comparison"].split(":")[0])
                    for _, r in pwd.iterrows()], fontsize=14)
ax.set_xlim(min(pwd["ci_lo"].min(), pwd["delta_a_minus_b"].min(), 0) - 0.115,
            max(pwd["ci_hi"].max(), pwd["delta_a_minus_b"].max(), 0) + 0.12)
ax.set_ylim(-0.55, len(pwd) - 0.25)
ax.set_xlabel("paired difference in CORE mIoU (A - B)", fontsize=14, labelpad=2)
ax.grid(axis="y", visible=False)
ax.legend(handles=[Patch(facecolor=S.PALETTE["tumor"], label="Holm-significant"),
                   Patch(facecolor="#7F7F7F", label="not distinguishable")],
          loc="lower center", bbox_to_anchor=(0.5, -0.35), ncol=2, frameon=False,
          fontsize=14, handlelength=1.2, columnspacing=1.0)
if pending_pairs:
    fig.text(0.5, 0.025, "pending (no runs yet): " + ", ".join(p.split(":")[0] for p in pending_pairs),
             ha="center", fontsize=14)
fig.subplots_adjust(left=0.345, right=0.98, bottom=0.345, top=0.97)
files_r2 = S.save(fig, "R2_forest_plot")
manifest_b.append({
    "figure": "R2 forest_plot",
    "files": files_r2 + ["outputs/slides/tables/pairwise_holm.csv"],
    "source": "paired case bootstrap (B=5000, seed 12345) on pooled S1 out-of-fold confusion matrices; Holm over the computed confirmatory pairs",
    "caption": f"Paired differences in CORE mIoU between arms (A - B) with 95% paired-bootstrap CIs; red = Holm-significant (p_holm<0.05 and CI excludes 0). {int(pwd['significant_holm'].sum())} of {len(pwd)} computed pairs exclude zero; C6/C7 pending.",
    "pairs": " | ".join(f"{r['comparison']}: {r['delta_a_minus_b']:+.3f} [{r['ci_lo']:+.3f},{r['ci_hi']:+.3f}] p_holm={r['p_holm']:.3g} sig={bool(r['significant_holm'])}" for _, r in pwd.iterrows()),
    "key_numbers": ["; ".join(f"{r['comparison'].split(':')[0]} {r['delta_a_minus_b']:+.3f} [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}] p_holm={r['p_holm']:.2g}" for _, r in pwd.iterrows()),
                    "significant pairs: " + str(int(pwd["significant_holm"].sum())) + f" of {len(pwd)}",
                    "pending: " + ", ".join(p.split(":")[0] for p in pending_pairs)],
})

# ============================================================================ R3 ================
top3 = r1["arm"].tolist()[:3]
show_arms = list(top3)
if "unet_r34" not in show_arms:
    show_arms.append("unet_r34")
print("R3 arms:", show_arms)
x = np.arange(len(CORE_NAMES))
w = 0.8 / len(show_arms)
fig, ax = plt.subplots(figsize=S.TARGET_SIZES["R3_per_class_iou"])
ARM_SHORT = {"unet_r34": "U-Net R34", "segformer_b2": "SegFormer-B2", "pfm_dec": "Phikon-Dec",
             "pfm_adapter": "Phikon-Adapter", "vitin_adapter": "ViT-B-IN", "pfm_lora": "LoRA", "dinov2_adapter": "DINOv2"}
pc_rows = []
for j, arm in enumerate(show_arms):
    a = arm_idx(arm)
    pt = np.array([point[arm]["core_per_class_iou"][n] for n in CORE_NAMES])
    lo = np.nanpercentile(boot_pc[:, a, :], 2.5, axis=0)
    hi = np.nanpercentile(boot_pc[:, a, :], 97.5, axis=0)
    lo = np.minimum(lo, pt)
    hi = np.maximum(hi, pt)
    ax.bar(x + (j - (len(show_arms) - 1) / 2) * w, pt, w, color=S.ARM_COLORS.get(arm, None),
           edgecolor="black", linewidth=0.5, label=ARM_SHORT.get(arm, arm),
           yerr=[pt - lo, hi - pt], error_kw={"elinewidth": 1.2, "capsize": 2.5, "ecolor": "#333333"})
    for n, p_, l_, h_ in zip(CORE_NAMES, pt, lo, hi):
        pc_rows.append({"arm": arm, "class": n, "iou": float(p_), "ci_lo": float(l_), "ci_hi": float(h_)})
pd.DataFrame(pc_rows).to_csv(S.TAB_DIR / "per_class_iou.csv", index=False)
ax.set_xticks(x)
ax.set_xticklabels(CORE_NAMES, fontsize=14, rotation=40, ha="right", rotation_mode="anchor")
ax.set_ylabel("per-class IoU (CORE)", fontsize=14)
ax.set_ylim(0, 1.02)
ax.grid(axis="x", visible=False)
ax.legend(loc="upper right", frameon=True, facecolor="white", fontsize=14, ncol=2,
          handlelength=1.2, columnspacing=1.0)
fig.subplots_adjust(bottom=0.34, left=0.155, right=0.99, top=0.97)
files_r3 = S.save(fig, "R3_per_class_iou")
best = r1.iloc[0]
manifest_b.append({
    "figure": "R3 per_class_iou",
    "files": files_r3 + ["outputs/slides/tables/per_class_iou.csv"],
    "source": "pooled S1 out-of-fold confusion matrices + case bootstrap (B=5000, seed 12345)",
    "caption": "Per-class IoU on the 12 CORE classes for the top-3 arms and U-Net ResNet34 (error bars = 95% case-bootstrap CI). Tumour/stroma lead; rare CORE classes come with wide, overlapping intervals.",
    "key_numbers": ["tumour: " + ", ".join(f"{r['arm']} {r['iou']:.3f}" for _, r in pd.DataFrame(pc_rows)[lambda df: df["class"] == "tumor"].iterrows()),
                    "stroma: " + ", ".join(f"{r['arm']} {r['iou']:.3f}" for _, r in pd.DataFrame(pc_rows)[lambda df: df["class"] == "stroma"].iterrows()),
                    f"arms shown: {', '.join(show_arms)}"],
})

# ============================================================================ R4 ================
site_mat = np.zeros((A, len(keep_sites)))
for a, arm in enumerate(ARM_ORDER):
    for s_i, s in enumerate(keep_sites):
        site_mat[a, s_i] = site_row[(arm, s)]
order_arms = np.argsort(-site_mat.mean(1))
arm_names_sorted = [ARM_ORDER[i] for i in order_arms]
site_mat = site_mat[order_arms]
site_order = np.argsort(-site_mat.mean(0))
site_mat = site_mat[:, site_order]
sites_plot = [keep_sites[i] for i in site_order]
worst_idx = np.argmin(site_mat, axis=1)

fig, ax = plt.subplots(figsize=S.TARGET_SIZES["R4_site_heatmap"])
ax.grid(False)
im = ax.imshow(site_mat, aspect="auto", cmap="viridis", vmin=0.0, vmax=max(0.8, float(site_mat.max())))
for r in range(A):
    for c in range(len(sites_plot)):
        v = site_mat[r, c]
        ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=14,
                color="white" if v < 0.55 * site_mat.max() else "black")
    c = worst_idx[r]
    ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, edgecolor=S.PALETTE["tumor"], linewidth=3))
ax.set_yticks(np.arange(A))
SHORT = {"unet_r34": "U-Net R34", "segformer_b2": "SegFormer-B2", "pfm_dec": "Phikon-Dec", "pfm_adapter": "Phikon-Adapter",
         "vitin_adapter": "ViT-B-IN-Adapter"}
ax.set_yticklabels([SHORT.get(x, x) for x in arm_names_sorted], fontsize=14)
ax.set_xticks(np.arange(len(sites_plot)))
ax.set_xticklabels(sites_plot, fontsize=14)
ax.set_xlabel("site; red box = worst site per arm (<1% valid px sites excluded)",
              fontsize=14, labelpad=6)
cb = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.02)
cb.set_label("CORE mIoU", fontsize=14)
cb.ax.tick_params(labelsize=14)
fig.subplots_adjust(left=0.165, right=0.925, top=0.98, bottom=0.22)
files_r4 = S.save(fig, "R4_site_heatmap")
site_df = pd.DataFrame(site_mat, index=arm_names_sorted, columns=sites_plot)
site_df.to_csv(S.TAB_DIR / "site_miou_matrix.csv")
manifest_b.append({
    "figure": "R4 site_heatmap",
    "files": files_r4 + ["outputs/slides/tables/site_miou_matrix.csv"],
    "source": "S1 OOF confusion matrices summed per site; sites with <1% of valid pixels excluded (" + ", ".join(drop_sites) + ")",
    "caption": "CORE mIoU per held-out site for each arm (viridis); red box marks the worst site per arm. Performance swings widely across institutions — site difficulty is shared across arms.",
    "key_numbers": [f"sites shown: {len(sites_plot)} of 21 (excluded: {', '.join(drop_sites)})",
                    f"best arm worst site: {arm_names_sorted[0]} {sites_plot[worst_idx[0]]} = {site_mat[0, worst_idx[0]]:.3f}",
                    f"range across sites (best arm): {site_mat[0].min():.3f}-{site_mat[0].max():.3f}"],
})

# ============================================================================ R5 ================
def load_split_arm_folds(split_name: str, tiers=("T0.1", "T1.1")):
    """Discover 5-fold runs for a split, grouped by arm (ignores unfinished arms)."""
    out: dict[str, dict[int, dict]] = {}
    for d in sorted(RUNS.iterdir()):
        mf, cf = d / "metrics.json", d / "test_confusions.npz"
        if not (mf.exists() and cf.exists()):
            continue
        m = json.loads(mf.read_text())
        c = m.get("config", {})
        if c.get("split") != split_name or int(c.get("seed", 0)) != 0:
            continue
        if tiers and c.get("tier") not in tiers:
            continue
        z = np.load(cf, allow_pickle=True)
        out.setdefault(c["arm"], {})[int(c["fold"])] = {
            "mats": z["mats"].astype(np.int64), "names": z["names"].astype(str), "config": c}
    return {a: f for a, f in out.items() if sorted(f) == [0, 1, 2, 3, 4]}


def pooled_cube(fold_dict: dict[int, dict], cases_order: list[str]):
    mats = np.concatenate([fold_dict[f]["mats"] for f in range(5)])
    names = np.concatenate([fold_dict[f]["names"] for f in range(5)])
    df = pd.DataFrame({"name": names}).merge(meta, on="name", how="left")
    assert df.site.notna().all()
    cube = np.stack([mats[df.case.values == c].sum(0) for c in cases_order])
    return cube, mats.sum(0)


s1b_folds = load_split_arm_folds("S1b")
r5_arms = [a for a in ARM_ORDER if a in s1b_folds and a in arms]
if r5_arms:
    r5_rows, r5_boot = [], {}
    rng5 = np.random.RandomState(SEED)
    cubes_b = {}
    for arm in r5_arms:
        cube_b, mat_b = pooled_cube(s1b_folds[arm], cases_ref)
        cubes_b[arm] = cube_b
        pt_b = all_metrics(mat_b)
        pt_c = point[arm]
        r5_rows.append({"arm": arm, "model": label_of(arm),
                        "insite_core_miou": pt_b["core_miou"], "crosssite_core_miou": pt_c["core_miou"],
                        "delta_insite_minus_crosssite": pt_b["core_miou"] - pt_c["core_miou"]})
    boot5 = {arm: {"b": np.zeros(B), "c": np.zeros(B)} for arm in r5_arms}
    for b in range(B):
        w = np.bincount(rng5.randint(0, C, size=C), minlength=C).astype(np.float64)
        for arm in r5_arms:
            a_i = arm_idx(arm)
            mb = np.tensordot(w, cubes_b[arm], axes=(0, 0))
            mc = np.tensordot(w, cube_by_arm[arm], axes=(0, 0))
            boot5[arm]["b"][b] = all_metrics(mb)["core_miou"]
            boot5[arm]["c"][b] = all_metrics(mc)["core_miou"]
    for r in r5_rows:
        d_ = boot5[r["arm"]]["b"] - boot5[r["arm"]]["c"]
        lo, hi = np.percentile(d_, [2.5, 97.5])
        r.update({"delta_lo": float(lo), "delta_hi": float(hi)})
        r5_boot[r["arm"]] = d_
    r5 = pd.DataFrame(r5_rows)
    r5.to_csv(S.TAB_DIR / "r5_insite_vs_crosssite.csv", index=False)
    fig, ax = plt.subplots(figsize=S.TARGET_SIZES["R5_insite_vs_crosssite"])
    xs = np.arange(len(r5))
    wd = 0.36
    b1 = ax.bar(xs - wd / 2, r5["insite_core_miou"], wd, color=S.PALETTE["train"], edgecolor="black",
                linewidth=0.6, label="in-site (S1b)")
    b2 = ax.bar(xs + wd / 2, r5["crosssite_core_miou"], wd, color=S.PALETTE["test"], edgecolor="black",
                linewidth=0.6, label="cross-site (S1)")
    ymax = float(max(r5["insite_core_miou"].max(), r5["crosssite_core_miou"].max()))
    for xi, (_, r) in zip(xs, r5.iterrows()):
        ax.text(xi, ymax * 1.04, f"Δ {r['delta_insite_minus_crosssite']:+.3f}\n[{r['delta_lo']:+.3f},{r['delta_hi']:+.3f}]",
                ha="center", va="bottom", fontsize=14)
    ax.set_xticks(xs)
    ax.set_xticklabels([SHORT.get(a, a) for a in r5["arm"]], fontsize=14, rotation=15, ha="right")
    ax.set_ylabel("CORE mIoU", fontsize=14)
    ax.set_ylim(0, ymax * 1.38)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2, frameon=False, fontsize=14)
    fig.subplots_adjust(left=0.16, right=0.98, top=0.97, bottom=0.30)
    files_r5 = S.save(fig, "R5_insite_vs_crosssite")
    manifest_b.append({
        "figure": "R5 insite_vs_crosssite",
        "files": files_r5 + ["outputs/slides/tables/r5_insite_vs_crosssite.csv"],
        "source": "S1b in-site CV runs (" + ", ".join(r5_arms) + ") vs T0.1 S1 cross-site OOF; paired case bootstrap B=5000",
        "caption": "Paired bars: same arms on in-site CV (S1b, blue) vs cross-site CV (S1, orange) with the paired delta and its 95% CI.",
        "key_numbers": ["; ".join(f"{r['arm']} Δ {r['delta_insite_minus_crosssite']:+.3f} [{r['delta_lo']:+.3f},{r['delta_hi']:+.3f}]" for _, r in r5.iterrows())],
    })
else:
    todo_b.append("TODO: waiting for outputs/v2/runs/*_S1bf*_s0 with 5 complete folds (T1.1 in-site CV) -> R5_insite_vs_crosssite")

# ============================================================================ R6 ================
def load_s1_conditions():
    out = {}
    for d in sorted(RUNS.iterdir()):
        mf, cf = d / "metrics.json", d / "test_confusions.npz"
        if not (mf.exists() and cf.exists()):
            continue
        m = json.loads(mf.read_text())
        c = m.get("config", {})
        if c.get("split") != "S1" or int(c.get("seed", 0)) != 0:
            continue
        aug = "off" if (c.get("aug", {}).get("hed", 0) == 0 and c.get("aug", {}).get("color", 0) == 0) else "on"
        key = (c["arm"], aug, c.get("loss"))
        z = np.load(cf, allow_pickle=True)
        out.setdefault(key, {})[int(c["fold"])] = {"mats": z["mats"].astype(np.int64),
                                                   "names": z["names"].astype(str), "config": c}
    return {k: v for k, v in out.items() if sorted(v) == [0, 1, 2, 3, 4]}


s1_cond = load_s1_conditions()
pfm_candidates = sorted([a for a in arms if a.startswith("pfm_")], key=lambda a: -point[a]["core_miou"])
RARE_CORE = [n for n in CORE_NAMES if n not in ("tumor", "stroma", "lymphocytic_infiltrate", "necrosis_or_debris")]
if pfm_candidates:
    best_pfm = pfm_candidates[0]
    base_key = (best_pfm, "on", arms[best_pfm]["loss"])
    conds = []
    if base_key in s1_cond:
        conds.append(("colour/HED ON (baseline)", base_key, S.PALETTE["train"]))
    off_keys = [k for k in s1_cond if k[0] == best_pfm and k[1] == "off"]
    if off_keys:
        conds.append(("colour/HED OFF", off_keys[0], S.PALETTE["test"]))
    alt_keys = [k for k in s1_cond if k[0] == best_pfm and k[1] == "on" and k[2] != arms[best_pfm]["loss"]]
    if alt_keys:
        conds.append((f"loss {alt_keys[0][2]}", alt_keys[0], S.PALETTE["other"]))
    if len(conds) >= 2:
        r6_rows = []
        rng6 = np.random.RandomState(SEED)
        for label, key, colr in conds:
            cube_k, mat_k = pooled_cube(s1_cond[key], cases_ref)
            pt_k = all_metrics(mat_k)
            rare_pt = float(np.mean([pt_k["core_per_class_iou"][n] for n in RARE_CORE]))
            rng6 = np.random.RandomState(SEED)
            core_b, rare_b = np.zeros(B), np.zeros(B)
            for b in range(B):
                w = np.bincount(rng6.randint(0, C, size=C), minlength=C).astype(np.float64)
                mb = np.tensordot(w, cube_k, axes=(0, 0))
                am = all_metrics(mb)
                core_b[b] = am["core_miou"]
                rare_b[b] = np.mean([am["core_per_class_iou"][n] for n in RARE_CORE])
            r6_rows.append({"condition": label, "arm": best_pfm, "core_miou": pt_k["core_miou"],
                            "core_ci": [float(np.percentile(core_b, 2.5)), float(np.percentile(core_b, 97.5))],
                            "rare_core_miou": rare_pt,
                            "rare_ci": [float(np.percentile(rare_b, 2.5)), float(np.percentile(rare_b, 97.5))],
                            "color": colr})
        pd.DataFrame([{k: v for k, v in r.items() if k != "color"} for r in r6_rows]).to_csv(
            S.TAB_DIR / "r6_ablation_bars.csv", index=False)
        fig, ax = plt.subplots(figsize=S.TARGET_SIZES["R6_ablation_bars"])
        xs = np.arange(len(r6_rows))
        wd = 0.36
        core_vals = [r["core_miou"] for r in r6_rows]
        rare_vals = [r["rare_core_miou"] for r in r6_rows]
        ax.bar(xs - wd / 2, core_vals, wd, color=S.PALETTE["train"], edgecolor="black", linewidth=0.6,
               label="CORE mIoU (12)")
        ax.bar(xs + wd / 2, rare_vals, wd, color=S.PALETTE["test"], edgecolor="black", linewidth=0.6,
               label=f"rare-CORE mean ({len(RARE_CORE)})")
        for i, r in enumerate(r6_rows):
            ax.plot([i - wd / 2] * 2, r["core_ci"], color="#333333", linewidth=1.2)
            ax.plot([i + wd / 2] * 2, r["rare_ci"], color="#333333", linewidth=1.2)
        ax.set_xticks(xs)
        ax.set_xticklabels([r["condition"].replace(" / ", "/\n") for r in r6_rows], fontsize=14)
        ax.set_ylabel("IoU", fontsize=14)
        ax.set_ylim(0, 1.0)
        ax.grid(axis="x", visible=False)
        ax.legend(loc="upper right", fontsize=14, frameon=False)
        fig.subplots_adjust(left=0.14, right=0.985, top=0.97, bottom=0.26)
        files_r6 = S.save(fig, "R6_ablation_bars")
        manifest_b.append({
            "figure": "R6 ablation_bars",
            "files": files_r6 + ["outputs/slides/tables/r6_ablation_bars.csv"],
            "source": "S1 5-fold runs for the best PFM arm: T0.1 baseline vs colour/HED-off vs alternative-loss runs",
            "caption": "Ablation bars on the best PFM arm: CORE mIoU and mean IoU of the 8 rare CORE classes, colour/HED on vs off and loss variants (95% case-bootstrap CI as vertical ticks).",
            "key_numbers": ["; ".join(f"{r['condition']}: CORE {r['core_miou']:.3f}, rare {r['rare_core_miou']:.3f}" for r in r6_rows)],
        })
    else:
        todo_b.append("TODO: waiting for outputs/v2/runs/T1.2_* (colour/HED off) and T1.3_* (alt loss) 5-fold runs -> R6_ablation_bars")
else:
    todo_b.append("TODO: waiting for PFM arm runs -> R6_ablation_bars")

# ============================================================================ R8 ================
best_arm = r1.iloc[0]["arm"]
m5 = merge(mats_by_arm[best_arm].sum(0), l5_groups())
row_tot = m5.sum(1, keepdims=True)
frac = np.divide(m5.astype(np.float64), np.maximum(row_tot, 1))
L5_TICK = ["tumor", "stroma", "lymphocytic_infiltrate", "necrosis_or_debris", "other"]
L5_TICK_Y = ["tumor", "stroma", "lymphocytic\ninfiltrate", "necrosis /\ndebris", "other"]
fig, ax = plt.subplots(figsize=S.TARGET_SIZES["R8_confusion_L5"])
ax.grid(False)
im = ax.imshow(frac * 100.0, cmap="viridis", vmin=0, vmax=100)
for r in range(5):
    for c in range(5):
        v = frac[r, c] * 100
        bg = to_hex(plt.get_cmap("viridis")(v / 100.0))
        ax.text(c, r, f"{v:.1f}", ha="center", va="center", fontsize=14, color=S.text_color_for(bg))
ax.set_xticks(np.arange(5))
ax.set_xticklabels(L5_TICK, fontsize=14, rotation=45, ha="right", rotation_mode="anchor")
ax.set_yticks(np.arange(5))
ax.set_yticklabels(L5_TICK_Y, fontsize=14)
ax.set_xlabel("predicted L5", fontsize=14, labelpad=2)
ax.set_ylabel("ground truth L5", fontsize=14, labelpad=4)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
cb.set_label("% of GT row pixels", fontsize=14)
cb.ax.tick_params(labelsize=14)
fig.subplots_adjust(left=0.34, right=0.80, top=0.97, bottom=0.40)
files_r8 = S.save(fig, "R8_confusion_L5")
pd.DataFrame(m5, index=S.L5_NAMES, columns=S.L5_NAMES).to_csv(S.TAB_DIR / "confusion_L5_best_arm.csv")
l5_best = point[best_arm]["l5_miou"]
manifest_b.append({
    "figure": "R8 confusion_L5",
    "files": files_r8 + ["outputs/slides/tables/confusion_L5_best_arm.csv"],
    "source": f"20-class OOF confusion matrix of best arm ({best_arm}), count-merged to the 5 L5 groups (src/v2/metrics.merge)",
    "caption": f"Row-normalised L5 confusion matrix of the best arm ({label_of(best_arm)}): each row sums to 100% of the ground-truth pixels of that L5 group. Diagonal = recall; off-diagonal shows tumour/stroma/other confusion.",
    "key_numbers": [f"L5 mIoU of {label_of(best_arm)}: {l5_best:.3f}",
                    f"diagonal recalls: " + ", ".join(f"{n} {frac[i,i]*100:.1f}%" for i, n in enumerate(S.L5_NAMES)),
                    f"largest confusion: {S.L5_NAMES[np.unravel_index(np.argmax(frac - np.eye(5) * frac), frac.shape)[0]]} -> {S.L5_NAMES[np.unravel_index(np.argmax(frac - np.eye(5) * frac), frac.shape)[1]]} = {100 * np.max(frac - np.eye(5) * frac):.1f}%"],
})

# ============================================================================ R9 ================
msc = pd.read_csv(REPO / "outputs/v1/tables/merge_space_comparison.csv")
def find_variant(prefix):
    hit = msc[msc.variant.str.startswith(prefix)]
    assert len(hit) == 1, f"expected 1 row for {prefix!r}, got {len(hit)}"
    return float(hit.miou.iloc[0]), int(hit.n_classes_in_mean.iloc[0])


v21, n21 = find_variant("E2 (21 classes, all present)")
v13, n13 = find_variant("E2 (21 classes, restricted to 13 classes")
v5c, n5c = find_variant("E2 merged with corrected 5-class map")
va4, na4 = find_variant("A4 trained on main5 (as executed, buggy map)")
v5b, n5b = find_variant("E2 merged with A4's (buggy) map")
variants = [
    (f"21 classes\n({n21} present)", v21, S.PALETTE["train"], ""),
    (f"13 learnable\nclasses", v13, S.PALETTE["train"], ""),
    (f"corrected\nmerge", v5c, S.PALETTE["train"], ""),
    (f"v1 A4\nno tumour", va4, S.PALETTE["tumor"], "invalid:\n4-class avg"),
]
fig, ax = plt.subplots(figsize=S.TARGET_SIZES["R9_label_space_lesson"])
xs = np.arange(len(variants))
bars = ax.bar(xs, [v[1] for v in variants], color=[v[2] for v in variants], edgecolor="black", linewidth=0.7, width=0.62)
for b, v in zip(bars, variants):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{v[1]:.4f}", ha="center", va="bottom", fontsize=14)
    if v[3]:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.085, v[3], ha="center", va="bottom", fontsize=14,
                color=S.PALETTE["tumor"], fontweight="bold")
ax.set_xticks(xs)
ax.set_xticklabels([v[0] for v in variants], fontsize=14)
ax.set_ylabel("test mIoU (same E2)", fontsize=14)
ax.set_ylim(0, 0.99)
ax.grid(axis="x", visible=False)
ax.text(0.0, 0.985,
        f"E2 with A4's map: {v5b:.4f} vs A4: {va4:.4f} (+{va4 - v5b:.3f})\n"
        f"-> the A4 'gain' is a label-space artefact",
        transform=ax.transAxes, fontsize=14, va="top")
fig.subplots_adjust(bottom=0.24, left=0.115, right=0.985, top=0.98)
files_r9 = S.save(fig, "R9_label_space_lesson")
manifest_b.append({
    "figure": "R9 label_space_lesson",
    "files": files_r9,
    "source": "outputs/v1/tables/merge_space_comparison.csv (values read from the table, not typed)",
    "caption": "Label-space lesson on the same E2 checkpoint: the 21-class mIoU is capped by 5 unlearnable classes; merging to the 5 L5 groups gives 0.6404 once tumour is scored. The v1 A4 bar (red) is invalid — tumour was mapped to ignore_index, so 0.6279 is a 4-class average.",
    "key_numbers": [f"21 classes ({n21} present): {v21:.4f}", f"13 learnable classes: {v13:.4f}",
                    f"corrected 5-group merge: {v5c:.4f} vs invalid A4 (tumour dropped): {va4:.4f} (E2 with A4 map {v5b:.4f})"],
})

# ============================================================================ R10 ===============
pilot_dir = V2 / "pilot"
if pilot_dir.exists():
    jobs = {}
    for p in sorted(pilot_dir.glob("*.json")):
        if "smoke" in p.stem:
            continue
        d = json.loads(p.read_text())
        arm = d.get("arm")
        jobs.setdefault(arm, []).append((p.stem, d))
    arms_p = [a for a in ["unet_r34", "pfm_adapter"] if a in jobs]
    if arms_p:
        chosen = {"unet_r34": ("lr0.0002", "wce_dice"), "pfm_adapter": ("lr0.0005", "ce_dice")}

        def parse_lr_loss(stem: str) -> tuple[str, str]:
            m = __import__("re").search(r"_(lr[^_]+)_(.+)$", stem)
            return (m.group(1), m.group(2)) if m else ("", "")

        def pretty_stem(stem: str, arm: str) -> str:
            lr, loss = parse_lr_loss(stem)
            lr = lr.replace("lr0.0005", "lr 5e-4").replace("lr0.001", "lr 1e-3").replace("lr0.0002", "lr 2e-4").replace("lr6e-05", "lr 6e-5").replace("lr", "lr ")
            return f"{lr} {loss.replace('_', ' ')}"

        cmap_cols = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]
        fig, axes = plt.subplots(1, len(arms_p), figsize=S.FIGSIZE_TALL, sharey=False)
        if len(arms_p) == 1:
            axes = [axes]
        pilot_vals = {}
        for ax, arm in zip(axes, arms_p):
            lst = sorted(jobs[arm], key=lambda x: x[0])
            for k, (stem, d) in enumerate(lst):
                steps = [m["step"] for m in d["monitor"]]
                vals = [m["mon_miou"] for m in d["monitor"]]
                lr_s, loss_s = parse_lr_loss(stem)
                is_ch = (lr_s == chosen[arm][0]) and (loss_s == chosen[arm][1])
                col = cmap_cols[k % len(cmap_cols)]
                ax.plot(steps, vals, marker="*" if is_ch else "o", markersize=14 if is_ch else 6,
                        color=col, linewidth=3.4 if is_ch else 1.5,
                        linestyle="-" if is_ch else "--", zorder=5 if is_ch else 2,
                        label=pretty_stem(stem, arm) + (" (chosen)" if is_ch else ""))
                if is_ch:
                    pilot_vals[arm] = (vals[0], vals[-1])
                    ax.annotate(f"{vals[0]:.3f}", (steps[0], vals[0]), textcoords="offset points",
                                xytext=(0, -20), ha="center", fontsize=14, color=col)
                    ax.annotate(f"{vals[-1]:.3f}", (steps[-1], vals[-1]), textcoords="offset points",
                                xytext=(0, 10), ha="center", fontsize=14, color=col)
            ax.set_xlabel("step (pilot, S0 val 256 patches)", fontsize=14)
            ax.set_ylabel("monitored mIoU", fontsize=14)
            ax.set_xticks(sorted({m["step"] for _, d in lst for m in d["monitor"]}))
            ax.margins(y=0.18)
            ax.legend(fontsize=14, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.34), ncol=1)
            ax.text(0.0, 1.02, f"({'ab'[arms_p.index(arm)]}) {label_of(arm)}", transform=ax.transAxes,
                    fontsize=14, fontweight="bold", va="bottom")
        fig.subplots_adjust(wspace=0.25, bottom=0.46, top=0.93)
        files_r10 = S.save(fig, "R10_pilot_curves", tight=True)
        manifest_b.append({
            "figure": "R10 pilot_curves (optional)",
            "files": files_r10,
            "source": "outputs/v2/pilot/*.json (8 jobs: 2 arms x 2 lr x 2 losses, 500 steps, eval at steps 250/500)",
            "caption": "Pilot learning curves used to pick per-arm lr/loss/steps (thick line = chosen): U-Net still rising at 500 steps with wce_dice + lr 2e-4, while the frozen Phikon adapter peaks at 250 steps with ce_dice + lr 5e-4 and class weighting hurts it.",
            "key_numbers": [f"U-Net 2e-4 wce_dice: {pilot_vals.get('unet_r34', (float('nan'), float('nan')))[0]:.3f} -> {pilot_vals.get('unet_r34', (0, 0))[1]:.3f}",
                            f"PFM-Adapter 5e-4 ce_dice: {pilot_vals.get('pfm_adapter', (float('nan'), float('nan')))[0]:.3f} -> {pilot_vals.get('pfm_adapter', (0, 0))[1]:.3f}",
                            "chosen steps: UNet 2500, SegFormer 1500, PFM arms 1000 (extrapolated from pilot)"],
        })
        summary_b["R10"] = {"pilots": [p for arm in arms_p for p, _ in jobs[arm]]}

# ============================================================================ summary + TODO ====
summary_b.update({
    "arms": ARM_ORDER,
    "bootstrap": {"B": B, "seed": SEED},
    "r1": r1.to_dict(orient="records"),
    "pairwise": pwd.to_dict(orient="records"),
    "pending_pairs": pending_pairs,
    "sites_kept": keep_sites, "sites_dropped": drop_sites,
    "best_arm": best_arm,
    "task_missing": {
        "R5_insite_vs_crosssite": "TODO: waiting for outputs/v2/runs/*_S1bf*_s0 with 5 complete folds (T1.1 in-site CV)",
        "R6_ablation_bars": "TODO: waiting for outputs/v2/runs/T1.2_* (colour/HED off) and T1.3_* (alternative loss)",
        "R1_official_S2": "TODO: T0.2 official-split S2 runs (4 arms x 3 seeds) are in progress; 2 seed runs failed with RAM OOM while a sanity pilot overlapped and must be rerun",
        **({"R2_C4": "TODO: waiting for T0.1_vitin_adapter 5 folds"} if "vitin_adapter" not in arms else {}),
    },
})
(S.TAB_DIR / "manifest_b.json").write_text(json.dumps(manifest_b, indent=1), encoding="utf-8")
(S.TAB_DIR / "summary_b.json").write_text(json.dumps(summary_b, indent=1, default=str), encoding="utf-8")
print("PART B done ->", S.SLIDES)
