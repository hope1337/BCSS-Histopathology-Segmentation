"""Part A slide assets: data-only figures + label table + 224-dataset audit (CPU only, no training).

Run:  python scripts/slides_part_a.py
Writes outputs/slides/figures/F*.{png,svg}, outputs/slides/tables/{label_table.csv,audit_224.md,manifest_a.json}
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from PIL import Image  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slide_style as S  # noqa: E402

S.ensure_dirs()

CASE_RE = re.compile(r"(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})")
SEED = 7

meta = pd.read_csv(REPO / "outputs/v2/patch_meta.csv")
cache = np.load(REPO / "outputs/v2/cache/per_patch_counts.npz")
counts = cache["counts"].astype(np.int64)
assert len(counts) == len(meta) == 8768
assert list(meta.columns[:4]) == ["name", "set", "case", "site"]

code2name, codes, names, code2l5, ignore_codes, _ = S.l5_groups_from_tsv()
name2code = {v: k for k, v in code2name.items()}
core_cfg = S.load_core_cfg()
CORE = list(core_cfg["core_names"])
L5_NAMES = S.L5_NAMES

usable_px = counts[:, codes].sum(1)
ign_px = counts[:, ignore_codes].sum(1)
total_px = counts.sum(1)
ign_frac_px = ign_px / total_px
full_ignored = usable_px == 0
set_name = meta["set"].values
site = meta["site"].values
case = meta["case"].values
name_col = meta["name"].values

manifest_a: list[dict] = []
summary_a: dict = {}

# ============================================================================= F1 =================
def pick_f1():
    ratios = [0.05, 0.04, 0.03, 0.02, 0.01]
    ign_limits = [0.10, 0.15, 0.20, 0.30, 0.50]
    for r, ig in zip(ratios, ign_limits):
        cond = (set_name == "train") & (ign_frac_px <= ig)
        for n in L5_NAMES[:4]:
            c = name2code[n]
            cond &= (counts[:, c] / np.maximum(usable_px, 1)) >= r
        idx = np.where(cond)[0]
        if len(idx):
            rng = np.random.RandomState(SEED)
            return int(rng.choice(idx)), r, ig
    raise RuntimeError("no patch satisfies even relaxed thresholds")


def l5_mask_from_file(mask_path: Path) -> tuple[np.ndarray, np.ndarray]:
    raw = np.asarray(Image.open(mask_path).convert("L"), dtype=np.int64)
    lut = np.full(256, -1, dtype=np.int16)
    for code, gi in code2l5.items():
        lut[code] = gi
    l5 = lut[raw]
    rgb = np.zeros(l5.shape + (3,), dtype=np.float32)
    for gi in range(5):
        rgb[l5 == gi] = to_rgb(S.L5_COLORS[gi])
    return l5, rgb


def fig_f1() -> None:
    idx, r_used, ig_used = pick_f1()
    n = name_col[idx]
    s = site[idx]
    img = np.asarray(Image.open(S.ROOT / "BCSS_512/train_512" / n).convert("RGB"), dtype=np.float32) / 255.0
    l5, gt_rgb = l5_mask_from_file(S.ROOT / "BCSS_512/train_mask_512" / n)
    overlay = img.copy()
    valid = l5 >= 0
    overlay[valid] = 0.5 * img[valid] + 0.5 * gt_rgb[valid]

    fig, axes = plt.subplots(1, 3, figsize=S.TARGET_SIZES["F1_sample_triplet"])
    for ax in axes:
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    labels = ["Image", "Ground truth (L5)", "Overlay (alpha 0.5)"]
    for ax, im, lab in zip(axes, [img, gt_rgb, overlay], labels):
        ax.imshow(im, aspect="equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(lab, fontsize=14)
    handles = [Patch(facecolor=c, label=n_) for c, n_ in zip(S.L5_COLORS, L5_NAMES)]
    handles.append(Patch(facecolor=S.PALETTE["void"], label="ignored"))
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 0.03),
               fontsize=14, handlelength=1.4, columnspacing=1.0)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.98, bottom=0.22, wspace=0.06)
    files = S.save(fig, "F1_sample_triplet")

    fr = {nm: float(counts[idx, name2code[nm]] / usable_px[idx]) for nm in L5_NAMES[:4]}
    summary_a["F1"] = {"filename": n, "site": s, "set": "train_512", "thresholds_used": {"min_valid_frac": r_used, "ignored_limit": ig_used},
                       "class_frac_of_valid": fr, "ignored_frac_of_pixels": float(ign_frac_px[idx])}
    manifest_a.append({
        "figure": "F1 sample_triplet",
        "files": files,
        "source": "BCSS_512/train_512 + train_mask_512; L5 map from gtruth_codes_512.tsv; patch chosen from outputs/v2/cache/per_patch_counts.npz (seed 7)",
        "caption": f"One training patch ({n}, site {s}): image, ground-truth mask in the 5 L5 colors (black = ignored), and 50% overlay.",
        "key_numbers": [f"4 main classes >= {int(r_used*100)}% of valid pixels", f"ignored pixels = {100*ign_frac_px[idx]:.1f}%",
                        f"tumour {fr['tumor']*100:.1f}% / stroma {fr['stroma']*100:.1f}% / lymph {fr['lymphocytic_infiltrate']*100:.1f}% / necrosis {fr['necrosis_or_debris']*100:.1f}%"],
    })
    print("F1:", n, s, summary_a["F1"]["class_frac_of_valid"], round(summary_a["F1"]["ignored_frac_of_pixels"], 3))


# ============================================================================= F2a ================
def fig_f2a() -> None:
    thr_list = [0.20, 0.30, 0.40, 0.60]
    for thr in thr_list:
        elig = (set_name != "") & (ign_frac_px <= thr)
        tr_sites = sorted({s for s in site[elig & (set_name == "train")]})
        va_sites = sorted({s for s in site[elig & (set_name == "val")]})
        if len(tr_sites) >= 3 and len(va_sites) >= 3:
            break
    rng = np.random.RandomState(SEED)
    chosen_train = sorted(rng.choice(tr_sites, size=3, replace=False).tolist())
    chosen_val = sorted(rng.choice(va_sites, size=3, replace=False).tolist())

    cols, rows = 3, 2
    fig, axes = plt.subplots(rows, cols, figsize=S.TARGET_SIZES["F2a_site_gallery"])
    picks = []
    for ax in axes.ravel():
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    order = [(s, "train") for s in chosen_train] + [(s, "val") for s in chosen_val]
    for ax, (s, st) in zip(axes.ravel(), order):
        idxs = np.where((site == s) & (set_name == st) & (ign_frac_px <= thr))[0]
        i = int(np.random.RandomState(SEED).choice(idxs))
        n = name_col[i]
        sub = "train_512" if st == "train" else "val_512"
        img = np.asarray(Image.open(S.ROOT / "BCSS_512" / sub / n).convert("RGB"))
        ax.imshow(img, aspect="equal")
        ax.set_xlabel(f"Site {s} ({'train' if st == 'train' else 'test'})", fontsize=14)
        picks.append({"site": s, "split": st, "filename": n, "ignored_frac": round(float(ign_frac_px[i]), 3)})
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.085, wspace=0.08, hspace=0.24)
    files = S.save(fig, "F2a_site_gallery")
    summary_a["F2a"] = {"ignored_threshold_used": thr, "picks": picks}
    manifest_a.append({
        "figure": "F2a site_gallery",
        "files": files,
        "source": "BCSS_512/{train_512,val_512}; 3 train sites + 3 val(test) sites drawn with seed 7 from sites having an eligible patch (ignored <= 20%)",
        "caption": "One random patch from each of 3 training sites (top) and 3 held-out test sites (bottom): stain intensity and colour vary strongly across hospitals.",
        "key_numbers": [f"3 train sites: {', '.join(chosen_train)}", f"3 test sites: {', '.join(chosen_val)}",
                        f"ignored-pixel cap used: {int(thr*100)}% (spec 20%)"],
    })
    print("F2a:", picks)


# ============================================================================= F2b ================
def fig_f2b() -> None:
    tr_all = int((set_name == "train").sum())
    va_all = int((set_name == "val").sum())
    tr_use = int(((set_name == "train") & ~full_ignored).sum())
    va_use = int(((set_name == "val") & ~full_ignored).sum())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=S.FIGSIZE_WIDE, gridspec_kw={"width_ratios": [1, 2.4]})
    x = np.arange(4)
    vals = [tr_all, tr_use, va_all, va_use]
    colors = [S.PALETTE["train"]] * 2 + [S.PALETTE["test"]] * 2
    bars = ax1.bar(x, vals, color=colors, edgecolor="black", linewidth=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["train\nall", "train\nusable", "val\ntest\nall", "val\ntest\nusable"], fontsize=14)
    ax1.set_ylabel("patches", fontsize=14)
    ax1.grid(axis="x", visible=False)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.02, f"{v:,}", ha="center", va="bottom", fontsize=14)
    ax1.set_ylim(0, max(vals) * 1.16)
    ax1.text(0.0, 1.02, "(a)", transform=ax1.transAxes, fontsize=14, fontweight="bold", va="bottom")

    st = meta.groupby(["site", "set"]).agg(cases=("case", "nunique")).reset_index()
    st = st.sort_values(["cases", "site"], ascending=[False, True]).reset_index(drop=True)
    cols = [S.PALETTE["train"] if r["set"] == "train" else S.PALETTE["test"] for _, r in st.iterrows()]
    bars2 = ax2.bar(np.arange(len(st)), st["cases"].values, color=cols, edgecolor="black", linewidth=0.6)
    ax2.set_xticks(np.arange(len(st)))
    ax2.set_xticklabels(st["site"].tolist(), fontsize=14, rotation=90)
    ax2.set_ylabel("cases (151 total)", fontsize=14)
    ax2.grid(axis="x", visible=False)
    for b, v in zip(bars2, st["cases"].values):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.3, str(int(v)), ha="center", va="bottom", fontsize=14)
    ax2.set_ylim(0, st["cases"].max() * 1.22)
    ax2.legend(handles=[Patch(facecolor=S.PALETTE["train"], label="train_512"),
                        Patch(facecolor=S.PALETTE["test"], label="val_512 (test)")],
               loc="upper right", frameon=False)
    ax2.text(0.0, 1.02, "(b)", transform=ax2.transAxes, fontsize=14, fontweight="bold", va="bottom")
    fig.subplots_adjust(wspace=0.35)
    files = S.save(fig, "F2b_dataset_stats", tight=True)
    summary_a["F2b"] = {"train_all": tr_all, "train_usable": tr_use, "val_all": va_all, "val_usable": va_use,
                        "sites": st.to_dict(orient="records")}
    manifest_a.append({
        "figure": "F2b dataset_stats",
        "files": files,
        "source": "outputs/v2/patch_meta.csv + outputs/v2/cache/per_patch_counts.npz",
        "caption": "Left: patches per set before and after dropping fully-ignored patches; right: cases per site, coloured by train/test membership (21 sites, zero site overlap).",
        "key_numbers": [f"train_512 {tr_all} -> {tr_use} usable", f"val_512 {va_all} -> {va_use} usable",
                        f"{st['site'].nunique()} sites, {int(st['cases'].sum())} cases; largest A2 = {int(st['cases'].iloc[0])} cases"],
    })
    print("F2b:", tr_all, tr_use, va_all, va_use)


# ============================================================================= F3 =================
def class_table() -> pd.DataFrame:
    rows = []
    valid_total = int(usable_px.sum())
    for code in sorted(code2name):
        v = counts[:, code]
        in_use = code in codes
        r = {
            "code": code,
            "name": code2name[code],
            "L5 group": L5_NAMES[code2l5[code]] if in_use else "",
            "pixels": int(v.sum()),
            "% of valid": round(100.0 * v.sum() / valid_total, 6) if in_use else 0.0,
            "patches": int((v > 0).sum()),
            "cases": int((pd.DataFrame({"case": case, "v": v > 0}).groupby("case")["v"].any()).sum()),
            "sites": int((pd.DataFrame({"site": site, "v": v > 0}).groupby("site")["v"].any()).sum()),
            "CORE": bool(in_use and code2name[code] in CORE),
            "ignored": bool(code in ignore_codes),
        }
        rows.append(r)
    return pd.DataFrame(rows)


def fig_f3() -> None:
    lt = class_table()
    lt.to_csv(S.TAB_DIR / "label_table.csv", index=False)
    d = lt[lt["ignored"] == False].copy()  # noqa: E712
    d = d.sort_values("% of valid", ascending=True).reset_index(drop=True)
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=S.TARGET_SIZES["F3_class_distribution"])
    ax.grid(axis="y", visible=False)
    pos = d["% of valid"].values > 0
    xfloor = max(d.loc[pos, "% of valid"].min() / 3.0, 1e-5)
    for yi, (_, r) in enumerate(d.iterrows()):
        col = to_rgb(S.L5_COLORS[L5_NAMES.index(r["L5 group"])])
        if r["% of valid"] > 0:
            ax.barh(yi, r["% of valid"], left=xfloor * 0.0, height=0.72, color=col,
                    hatch=None if r["CORE"] else "////", edgecolor="black" if not r["CORE"] else "none",
                    linewidth=0.0 if r["CORE"] else 0.9)
            xt = r["% of valid"] * 1.35
            ax.text(xt, yi, f"{int(r['cases'])}", va="center", ha="left", fontsize=14)
        else:
            ax.text(xfloor * 1.5, yi, f"0 px, {int(r['cases'])} cases", va="center", ha="left", fontsize=14)
    ax.set_xscale("log")
    ax.set_xlim(xfloor * 0.6, 500)
    ax.set_yticks(y)
    ax.set_yticklabels(d["name"].tolist(), fontsize=14)
    ax.set_xlabel("% of valid pixels (log); number = cases", fontsize=14)
    ax.set_ylim(-0.7, len(d) - 0.3)
    handles = [Patch(facecolor=c, label=n_) for c, n_ in zip(S.L5_COLORS, L5_NAMES)]
    handles.append(Patch(facecolor="white", edgecolor="black", hatch="////", label="not CORE"))
    ax.legend(handles=handles, loc="lower right", frameon=True, facecolor="white", framealpha=0.95,
              ncol=1, fontsize=14, handlelength=1.2, labelspacing=0.25)
    fig.subplots_adjust(left=0.345, right=0.985, top=0.985, bottom=0.14)
    files = S.save(fig, "F3_class_distribution")

    n_core = int(d["CORE"].sum())
    noncore = d[~d["CORE"]]
    n_noncore = int(len(noncore))
    zero_cls = d[d["% of valid"] == 0]["name"].tolist()
    summary_a["F3"] = {
        "n_usable_classes": int(len(d)), "n_core": n_core,
        "min_cases_core": int(core_cfg["min_cases"]), "min_sites_core": int(core_cfg["min_sites"]),
        "top": d.sort_values("% of valid", ascending=False).head(6)[["name", "% of valid", "cases", "CORE"]].to_dict(orient="records"),
        "core_names": CORE,
    }
    manifest_a.append({
        "figure": "F3 class_distribution",
        "files": files,
        "source": "outputs/v2/cache/per_patch_counts.npz + gtruth_codes_512.tsv names; CORE from configs/core_classes.json",
        "caption": f"Long-tailed class distribution over the 151-case pool (log x): the four main L5 groups hold almost all pixels while {n_noncore} of {len(d)} classes are not CORE; filled = the {n_core} frozen CORE classes, hatched = not CORE; numbers = cases containing the class.",
        "key_numbers": [f"{n_core} CORE classes of {len(d)} usable (>= {core_cfg['min_cases']} cases AND >= {core_cfg['min_sites']} sites)",
                        "tumour " + f"{d.set_index('name').loc['tumor','% of valid']:.1f}% / stroma {d.set_index('name').loc['stroma','% of valid']:.1f}% / lymph {d.set_index('name').loc['lymphocytic_infiltrate','% of valid']:.1f}% / necrosis {d.set_index('name').loc['necrosis_or_debris','% of valid']:.1f}%",
                        f"{n_noncore} non-CORE classes with {int(noncore['cases'].min())}-{int(noncore['cases'].max())} cases; 0-px classes: {', '.join(zero_cls) or 'none'}"],
    })
    print("F3: CORE", n_core, "of", len(d))


# ============================================================================= F4a ================
def fig_f4a() -> None:
    per_case = pd.Series(case).value_counts()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=S.TARGET_SIZES["F4a_data_quality"],
                                   gridspec_kw={"width_ratios": [1.15, 1]})
    ax1.hist(per_case.values, bins=25, color=S.PALETTE["train"], edgecolor="black", linewidth=0.6)
    ax1.set_yscale("log")
    ax1.set_xlabel("patches per case", fontsize=14)
    ax1.set_ylabel("number of cases (log)", fontsize=14)
    ax1.grid(axis="x", visible=False)
    ax1.text(0.97, 0.97, f"min {int(per_case.min())} / median {per_case.median():.0f} / max {int(per_case.max())}",
             transform=ax1.transAxes, ha="right", va="top", fontsize=14)
    ax1.text(0.0, 1.02, "(a)", transform=ax1.transAxes, fontsize=14, fontweight="bold", va="bottom")

    metrics = []
    for st in ["train", "val"]:
        m = set_name == st
        metrics.append({
            "set": st,
            "pct_pixels_ignored": 100.0 * ign_px[m].sum() / total_px[m].sum(),
            "pct_patches_fully_ignored": 100.0 * full_ignored[m].sum() / m.sum(),
            "n": int(m.sum()), "n_fully_ign": int(full_ignored[m].sum()),
        })
    md = pd.DataFrame(metrics)
    x = np.arange(2)
    w = 0.36
    b1 = ax2.bar(x - w / 2, md["pct_pixels_ignored"], w, color=S.PALETTE["train"], edgecolor="black", linewidth=0.6,
                 label="% pixels ignored")
    b2 = ax2.bar(x + w / 2, md["pct_patches_fully_ignored"], w, color=S.PALETTE["test"], edgecolor="black", linewidth=0.6,
                 label="% patches fully ignored")
    for b in list(b1) + list(b2):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.1f}%",
                 ha="center", va="bottom", fontsize=14)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["train_512", "val_512 (test)"], fontsize=14)
    ax2.set_ylabel("percent", fontsize=14)
    ax2.set_ylim(0, 50)
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="upper left", frameon=False, fontsize=14)
    ax2.text(0.0, 1.02, "(b)", transform=ax2.transAxes, fontsize=14, fontweight="bold", va="bottom")
    fig.subplots_adjust(left=0.08, right=0.985, top=0.88, bottom=0.21, wspace=0.24)
    files = S.save(fig, "F4a_data_quality")
    summary_a["F4a"] = {"patches_per_case": {"min": int(per_case.min()), "median": float(per_case.median()), "max": int(per_case.max())},
                        "ignored": metrics}
    manifest_a.append({
        "figure": "F4a data_quality",
        "files": files,
        "source": "outputs/v2/patch_meta.csv + per_patch_counts.npz (ignore = outside_roi + exclude)",
        "caption": "Left: most cases contribute a few dozen 512-px patches (log y), but the tail reaches 324. Right: the held-out val_512 is much emptier than train — 32% ignored pixels and 17.6% fully-ignored patches.",
        "key_numbers": [f"patches/case {int(per_case.min())}-{int(per_case.max())} (median {per_case.median():.0f})",
                        f"train: {md.loc[0,'pct_pixels_ignored']:.1f}% ignored px, {md.loc[0,'pct_patches_fully_ignored']:.1f}% fully-ignored patches",
                        f"val: {md.loc[1,'pct_pixels_ignored']:.1f}% ignored px, {md.loc[1,'pct_patches_fully_ignored']:.1f}% fully-ignored patches"],
    })
    print("F4a:", summary_a["F4a"])


# ============================================================================= F4b ================
def fig_f4b() -> None:
    s1 = json.loads((REPO / "splits/S1.json").read_text())
    s2 = json.loads((REPO / "splits/S2.json").read_text())
    n2case = dict(zip(meta["name"], meta["case"]))
    n2site = dict(zip(meta["name"], meta["site"]))
    all_sites = sorted(meta["site"].unique())

    rows = []
    for f in s1["folds"]:
        rows.append((f"S1 fold {f['fold']+1}", [n for n in f["test"]], [n for n in f["train"]]))
    rows.append(("Official (S2)", [n for n in s2["test"]], [n for n in s2["train"]]))

    nR, nC = len(rows), len(all_sites)
    rgb = np.zeros((nR, nC, 3), dtype=np.float32)
    rgb[:] = to_rgb("#FFFFFF")
    txt = np.zeros((nR, nC), dtype=int)
    is_test = np.zeros((nR, nC), dtype=bool)
    rowwise = []
    for r, (label, test_names, train_names) in enumerate(rows):
        tcases = {}
        for n in test_names:
            tcases.setdefault(n2site[n], set()).add(n2case[n])
        trcases = {}
        for n in train_names:
            trcases.setdefault(n2site[n], set()).add(n2case[n])
        for c, sname in enumerate(all_sites):
            if sname in tcases:
                is_test[r, c] = True
                rgb[r, c] = to_rgb(S.PALETTE["test"])
                txt[r, c] = len(tcases[sname])
            else:
                rgb[r, c] = to_rgb(S.PALETTE["train"])
                txt[r, c] = len(trcases.get(sname, set()))
        rowwise.append({"row": label, "test_cases": len({n2case[n] for n in test_names}),
                        "test_sites": sorted(tcases), "test_patches": len(test_names)})

    fig, ax = plt.subplots(figsize=S.TARGET_SIZES["F4b_split_scheme"])
    ax.grid(False)
    ax.imshow(rgb, aspect="auto")
    for r in range(nR):
        for c in range(nC):
            ax.text(c, r, str(txt[r, c]), ha="center", va="center", fontsize=14,
                    color=S.text_color_for(S.PALETTE["test"] if is_test[r, c] else S.PALETTE["train"]))
    short_rows = [f"S1 f{x['row'].split()[2]} ({x['test_cases']}c)" if x["row"].startswith("S1")
                  else f"S2 official ({x['test_cases']}c)" for x in rowwise]
    ax.set_xticks(np.arange(nC))
    ax.set_xticklabels(all_sites, fontsize=14)
    ax.set_yticks(np.arange(nR))
    ax.set_yticklabels(short_rows, fontsize=14)
    ax.set_xlabel("site (TCGA TSS); cell = cases of that site", fontsize=14, labelpad=3)
    ax.set_xticks(np.arange(-0.5, nC, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, nR, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.legend(handles=[Patch(facecolor=S.PALETTE["train"], label="train"),
                        Patch(facecolor=S.PALETTE["test"], label="test")],
               loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=2, frameon=False, fontsize=14)
    fig.subplots_adjust(left=0.145, right=0.995, top=0.985, bottom=0.28)
    files = S.save(fig, "F4b_split_scheme")
    summary_a["F4b"] = rowwise
    manifest_a.append({
        "figure": "F4b split_scheme",
        "files": files,
        "source": "splits/S1.json (5 cross-site folds) + splits/S2.json (official train_512/val_512)",
        "caption": "Cross-site CV folds (S1) and the official split hold out whole sites: each row is one training run's test sites (orange) vs training sites (blue), annotated with cases per site. No site is ever shared between train and test.",
        "key_numbers": [", ".join(f"{x['row'].split()[1] if x['row'].startswith('S1') else 'S2'}: {x['test_cases']}c/{len(x['test_sites'])}s/{x['test_patches']}p" for x in rowwise)],
    })
    print("F4b:", rowwise)


# ============================================================================= audit_224 =========
def audit_224() -> None:
    arc = S.ROOT / "BCSS"
    out = ["# audit_224 — the 224-px BCSS export (read-only, not used for training)\n",
           "Generated by `scripts/slides_part_a.py`. Every count is read from `E:\\Download Chrome\\archive\\BCSS`.\n"]
    split_dirs = {s: arc / s for s in ["train", "val", "test"]}
    stats = {}
    for s, d in split_dirs.items():
        files = sorted(p for p in d.iterdir() if p.suffix.lower() == ".png")
        cases = set()
        for p in files:
            m = CASE_RE.match(p.name)
            if m:
                cases.add(m.group(1))
        stats[s] = {"patches": len(files), "cases": cases}

    # unique mask values per split (masks only exist for train/val)
    mask_values = {}
    for s, d in [("train", arc / "train_mask"), ("val", arc / "val_mask")]:
        vals = set()
        files = sorted(p for p in d.iterdir() if p.suffix.lower() == ".png")
        for p in files:
            a = np.asarray(Image.open(p).convert("L"))
            vals.update(np.unique(a).tolist())
        mask_values[s] = sorted(int(v) for v in vals)
    test_mask_dir = arc / "test_mask"
    has_test_mask = test_mask_dir.exists() and any(test_mask_dir.iterdir())

    val512_test_cases = set(meta.loc[meta["set"] == "val", "case"].unique())
    tr, va, te = stats["train"]["cases"], stats["val"]["cases"], stats["test"]["cases"]

    out += ["## 1. Patches per split\n",
            "| split | patches | mask folder | unique mask values |",
            "|---|---|---|---|"]
    for s in ["train", "val", "test"]:
        mv = ", ".join(str(v) for v in mask_values[s]) if s in mask_values else "— (no masks)"
        mf = f"`{s}_mask`" if s in mask_values else "absent"
        out.append(f"| {s} | {stats[s]['patches']} | {mf} | {mv} |")
    out += [f"\n`test` has masks: **{'yes' if has_test_mask else 'no'}** (no `test_mask/` folder; "
            f"{stats['test']['patches']} image-only patches named like the 512 export).", ""]

    out += ["## 2. Parsed TCGA case ids per split\n",
            "| split | unique cases | same 151-case pool? |",
            "|---|---|---|"]
    pool512 = set(meta["case"].unique())
    for s in ["train", "val", "test"]:
        cs = stats[s]["cases"]
        out.append(f"| {s} | {len(cs)} | {'yes' if cs == pool512 else 'no'} |")
    out += ["", "Case id regex: `TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}` parsed from the filename.\n"]

    out += ["## 3. Case overlap between the 224 splits\n",
            f"- train ∩ val: **{len(tr & va)}** of {len(tr)} / {len(va)}",
            f"- train ∩ test: **{len(tr & te)}** of {len(tr)} / {len(te)}",
            f"- val ∩ test: **{len(va & te)}** of {len(va)} / {len(te)}",
            f"- train ∩ val ∩ test: **{len(tr & va & te)}**", ""]

    out += ["## 4. Overlap with the 45 test cases of `val_512` (the official BCSS_512 test split)\n",
            f"- unique `val_512` cases: **{len(val512_test_cases)}**",
            f"- in 224 train: **{len(tr & val512_test_cases)}** / {len(val512_test_cases)}",
            f"- in 224 val: **{len(va & val512_test_cases)}** / {len(val512_test_cases)}",
            f"- in 224 test: **{len(te & val512_test_cases)}** / {len(val512_test_cases)}", ""]
    out += ["## 5. Reading\n",
            f"All three 224 splits draw patches from the same **{len(tr & va & te)} case pool** (every 224 split "
            f"contains all {len(pool512)} TCGA cases), so the 224 export is a patch-level split of a single cohort: "
            "it cannot be used as a held-out test set, and its `test` split ships images without masks. "
            "The study therefore trains and evaluates only on `BCSS_512`.", ""]

    (S.TAB_DIR / "audit_224.md").write_text("\n".join(out), encoding="utf-8")
    summary_a["audit_224"] = {"patches": {k: stats[k]["patches"] for k in stats},
                              "mask_values": mask_values, "has_test_mask": bool(has_test_mask),
                              "cases": {k: len(stats[k]["cases"]) for k in stats},
                              "overlap_train_val": len(tr & va), "overlap_train_test": len(tr & te),
                              "overlap_val_test": len(va & te),
                              "overlap_val512_test": {"train": len(tr & val512_test_cases),
                                                      "val": len(va & val512_test_cases),
                                                      "test": len(te & val512_test_cases)}}
    manifest_a.append({
        "figure": "audit_224 (table only, no figure)",
        "files": ["outputs/slides/tables/audit_224.md"],
        "source": "BCSS/{train,val,test,train_mask,val_mask}",
        "caption": "The 224-px BCSS export is patch-level split: its train/val/test all contain the same 151 cases, so it is unusable as a held-out test and is excluded from training.",
        "key_numbers": [f"patches {stats['train']['patches']} / {stats['val']['patches']} / {stats['test']['patches']}",
                        f"unique mask values train {mask_values['train']} / val {mask_values['val']}; test has masks: {has_test_mask}",
                        f"cases per split {len(tr)}/{len(va)}/{len(te)}, all three identical -> overlap 151; overlap with val_512 test = 45/45"],
    })
    print("audit_224:", summary_a["audit_224"])


if __name__ == "__main__":
    fig_f1()
    fig_f2a()
    fig_f2b()
    fig_f3()
    fig_f4a()
    fig_f4b()
    audit_224()
    (S.TAB_DIR / "manifest_a.json").write_text(json.dumps(manifest_a, indent=1), encoding="utf-8")
    (S.TAB_DIR / "summary_a.json").write_text(json.dumps(summary_a, indent=1), encoding="utf-8")
    print("PART A done ->", S.SLIDES)
