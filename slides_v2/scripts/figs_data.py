"""Data, audit and augmentation figures for slides_v2 (CPU only, single process).

Run:  python slides_v2/scripts/figs_data.py
Writes: slides_v2/s04, s06, s07, s08, s09, s10, appendix/A_label_map, appendix/B_split_class_share
        slides_v2/tables/figure_data_data.json (numbers recorded for the manifest)
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sv2_style as V  # noqa: E402  (imports A's slide_style rcParams only)
import matplotlib.pyplot as plt  # noqa: E402

A, ARC, TAB = V.A, V.ARCHIVE, V.TAB
TAB.mkdir(parents=True, exist_ok=True)
INFO: dict = {}

meta = pd.read_csv(A / "outputs/v2/patch_meta.csv")
counts = np.load(A / "outputs/v2/cache/per_patch_counts.npz")["counts"].astype(np.int64)
assert len(meta) == len(counts) == 8768
code2name = {int(c): n for n, c in
             [ln.split("\t") for ln in (ARC / "gtruth_codes_512.tsv").read_text().strip().splitlines()[1:]]}
BLUT = V.b_lut()
name_set, name_site = meta.set.values, meta.site.values
name_col = meta.name.values


def _b_map_mask(raw: np.ndarray) -> np.ndarray:
    return BLUT[np.clip(raw, 0, 255)]


def _mask_rgb_b(mapped: np.ndarray) -> np.ndarray:
    rgb = np.zeros(mapped.shape + (3,), dtype=np.float32)
    for k, cl in enumerate(V.B_CLASSES):
        rgb[mapped == k] = to_rgb(V.COL[cl])
    # ignored stays black (0,0,0)
    return rgb


# ================================================================ s04 sample triplet (B 5-class map)
def s04() -> None:
    summ_a = json.loads((A / "outputs/slides/tables/summary_a.json").read_text())
    f1_name = summ_a["F1"]["filename"]

    def ok_b(name: str) -> dict:
        idx = int(np.where(name_col == name)[0][0])
        c = counts[idx]
        valid = int(c[1:].sum() - c[7] - c[15])  # B-valid = not codes 0,7,15 (0 excluded via [1:])
        frac = {cl: float(sum(int(c[code]) for code in range(22) if BLUT[code] == k) / max(valid, 1))
                for k, cl in enumerate(V.B_CLASSES)}
        ign = float((c[0] + c[7] + c[15]) / max(c.sum(), 1))
        return {"frac": frac, "ignored": ign, "valid_px": valid}

    pick = f1_name
    stats = ok_b(pick)
    crit = all(stats["frac"][cl] >= 0.05 for cl in ["tumor", "stroma", "inflammatory", "necrosis"]) and stats["ignored"] <= 0.10
    how = "A's F1 patch (summary_a.json), re-checked under B's 5-class map"
    if not crit:
        # same selection procedure as A's pick_f1 but with B's map, seed 7
        rng = np.random.RandomState(7)
        cand = []
        for i in range(len(meta)):
            if name_set[i] != "train":
                continue
            s = ok_b(name_col[i])
            if s["ignored"] <= 0.10 and all(s["frac"][cl] >= 0.05 for cl in ["tumor", "stroma", "inflammatory", "necrosis"]):
                cand.append(i)
        pick = name_col[int(rng.choice(cand))]
        stats = ok_b(pick)
        how = "re-picked with seed 7 under B's 5-class map (A's F1 failed the thresholds under B's map)"

    img = np.asarray(Image.open(ARC / "BCSS_512/train_512" / pick).convert("RGB"), dtype=np.float32) / 255.0
    raw = np.asarray(Image.open(ARC / "BCSS_512/train_mask_512" / pick).convert("L"))
    mapped = _b_map_mask(raw)
    gt_rgb = _mask_rgb_b(mapped)
    overlay = img.copy()
    valid = mapped != 255
    overlay[valid] = 0.5 * img[valid] + 0.5 * gt_rgb[valid]

    fig, axes = plt.subplots(1, 3, figsize=(12.1, 4.0))
    for ax in axes:
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    for ax, im, lab in zip(axes, [img, gt_rgb, overlay],
                           ["Image", "Ground truth (5-class)", "Overlay (alpha 0.5)"]):
        ax.imshow(im, aspect="equal")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel(lab, fontsize=14)
    handles = [Patch(facecolor=V.COL[c], label=l) for c, l in zip(V.B_CLASSES, V.B_LABELS)]
    handles.append(Patch(facecolor="#000000", label="ignored (0,7,15)"))
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 0.03),
               fontsize=14, handlelength=1.4, columnspacing=1.0)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.98, bottom=0.22, wspace=0.06)
    files = V.save(fig, "s04/s04_sample_triplet")
    INFO["s04_sample_triplet"] = {"files": files, "patch": pick, "site": str(meta.loc[name_col == pick, "site"].iloc[0]),
                                  "selection": how, "frac_of_valid": stats["frac"], "ignored": stats["ignored"]}
    print("s04:", pick, how, {k: round(v, 3) for k, v in stats["frac"].items()}, round(stats["ignored"], 3))


# ================================================================ s06 site gallery (A F2a picks re-rendered)
def s06() -> None:
    summ_a = json.loads((A / "outputs/slides/tables/summary_a.json").read_text())
    picks = summ_a["F2a"]["picks"]
    assert len(picks) == 6
    fig, axes = plt.subplots(2, 3, figsize=(7.6, 5.3))
    for ax in axes.ravel():
        ax.grid(False); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    for ax, p in zip(axes.ravel(), picks):
        sub = "train_512" if p["split"] == "train" else "val_512"
        img = np.asarray(Image.open(ARC / "BCSS_512" / sub / p["filename"]).convert("RGB"))
        ax.imshow(img, aspect="equal")
        ax.set_xlabel(f"Site {p['site']} ({'train' if p['split'] == 'train' else 'test'})", fontsize=14)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.085, wspace=0.08, hspace=0.24)
    files = V.save(fig, "s06/s06_site_gallery")
    INFO["s06_site_gallery"] = {"files": files, "picks": picks}
    print("s06:", [p["site"] + ":" + p["split"] for p in picks])


# ================================================================ s07 audit_224
def s07() -> None:
    a_info = json.loads((TAB / "v5_a_audit_recomputed.json").read_text())
    v5 = pd.read_csv(TAB / "v5_audit_verification.csv")
    corr = v5[v5.check == "corrupted_stroma_tiles"].iloc[0]
    code0 = v5[v5.check == "code0_pixels_pool"].iloc[0]
    n_pairs = int(corr.n_with_stroma_512); k = int(corr.n_stroma_dropped)
    p = k / n_pairs
    z = 1.959963984540054
    den = 1 + z * z / n_pairs
    cen = (p + z * z / (2 * n_pairs)) / den
    half = z * np.sqrt(p * (1 - p) / n_pairs + z * z / (4 * n_pairs ** 2)) / den
    lo, hi = cen - half, cen + half

    fig, axes = plt.subplots(1, 3, figsize=(12.1, 4.0), gridspec_kw={"width_ratios": [1.1, 1.15, 1.0]})
    # (a) cases per split and overlap with the 45 official test cases
    ax = axes[0]
    splits = ["train", "val", "test"]
    unique = [a_info["cases"][s] for s in splits]
    ovl = [a_info["overlap_val512_test"][s] for s in splits]
    x = np.arange(3)
    ax.bar(x - 0.19, unique, width=0.36, color="#9E9E9E", label="unique cases")
    ax.bar(x + 0.19, ovl, width=0.36, color=V.COL["test"], label="in val_512 test")
    for i, (u, o) in enumerate(zip(unique, ovl)):
        ax.text(i - 0.19, u + 3, str(u), ha="center", va="bottom", fontsize=14)
        ax.text(i + 0.19, o + 3, str(o), ha="center", va="bottom", fontsize=14)
    ax.set_xticks(x); ax.set_xticklabels(["train", "val", "test"], fontsize=14)
    ax.set_ylim(0, 235)
    ax.set_ylabel("cases (224 export)", fontsize=14)
    ax.legend(fontsize=14, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    ax.text(0.02, 0.98, "(a) same 151 cases in every split", transform=ax.transAxes, fontsize=14,
            va="top", ha="left")
    ax.grid(axis="y", alpha=0.3)

    # (b) corrupted-mask rate
    ax = axes[1]
    ax.bar([0], [100 * p], width=0.55, color="#7F7F7F", label="recomputed (strict rule)")
    ax.errorbar([0], [100 * p], yerr=[[100 * (p - lo)], [100 * (hi - p)]], fmt="none", ecolor="black", capsize=5, lw=2)
    ax.axhspan(7, 9, color="#E76F51", alpha=0.25, label="B report claim 7-9%")
    ax.text(0, 9.3, "B report: 7-9%", ha="center", va="bottom", fontsize=14, color="#B23A1E")
    ax.text(0, 100 * p + 1.4, f"{100*p:.1f}%", ha="center", va="bottom", fontsize=14)
    ax.text(0.02, 0.98, f"(b) stroma→0 tiles (n={n_pairs})", transform=ax.transAxes, fontsize=14,
            va="top", ha="left")
    ax.set_xticks([0]); ax.set_xticklabels(["stroma tiles"], fontsize=14)
    ax.set_ylim(0, 13)
    ax.set_ylabel("% stroma erased to 0", fontsize=14)
    ax.grid(axis="y", alpha=0.3)

    # (c) code-0 pixels tissue vs glass (our rule)
    ax = axes[2]
    tissue = float(code0["tissue_frac_lum0.86"]); glass = 1 - tissue
    ax.pie([tissue, glass], colors=["#C98B8B", "#F2F2F2"], startangle=90, counterclock=False,
           wedgeprops=dict(width=0.42, edgecolor="white"),
           autopct=lambda v: f"{v:.1f}%" if v > 5 else "", pctdistance=0.79, textprops={"fontsize": 14})
    ax.text(0, 0, f"{int(code0.value/1e6)}M\ncode-0 px", ha="center", va="center", fontsize=14)
    ax.legend([Patch(facecolor="#C98B8B"), Patch(facecolor="#F2F2F2")],
              ["tissue", "glass"], fontsize=14, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.02), ncol=2)
    ax.text(0.5, 0.98, "(c) tissue vs glass", transform=ax.transAxes, ha="center", va="top", fontsize=14)
    ax.text(0.5, -0.20, "our rule: lum>0.86, sat<0.12\n(350 patches; B's rule not stored)",
            transform=ax.transAxes, ha="center", va="top", fontsize=14)
    ax.set_axis_off()
    fig.subplots_adjust(left=0.06, right=0.99, top=0.97, bottom=0.36, wspace=0.26)
    files = V.save(fig, "s07/s07_audit_224")
    INFO["s07_audit_224"] = {"files": files, "a_unique": unique, "a_overlap_test": ovl,
                             "corruption_rate": round(float(p), 4), "corruption_ci": [round(float(lo), 4), round(float(hi), 4)],
                             "corruption_n": n_pairs, "tissue_frac_our_rule": round(tissue, 4),
                             "code0_pixels": int(code0.value)}
    print(f"s07: corruption {100*p:.2f}% n={n_pairs}; tissue {100*tissue:.1f}%")


# ================================================================ s08 copy A F3
def s08() -> None:
    src = A / "outputs/slides/figures"
    dst = V.V2 / "s08"
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src / "F3_class_distribution.png", dst / "s08_class_distribution.png")
    shutil.copyfile(src / "F3_class_distribution.svg", dst / "s08_class_distribution.svg")
    INFO["s08_class_distribution"] = {"files": ["slides_v2/s08/s08_class_distribution.png",
                                                "slides_v2/s08/s08_class_distribution.svg"],
                                      "copied_from": "bcss_study/outputs/slides/figures/F3_class_distribution.{png,svg}"}
    print("s08 copied")


# ================================================================ s09 split map
def s09() -> None:
    src = (V.B / "src/constants.py").read_text(encoding="utf-8")
    val_b = set(eval(re.search(r"VAL_INSTITUTES = (\{[^}]+\})", src).group(1)))
    test_b = set(eval(re.search(r"TEST_INSTITUTES = (\{[^}]+\})", src).group(1)))
    all_sites = set(meta.site.unique())
    train_b = all_sites - val_b - test_b
    official_train = set(meta[meta.set == "train"].site.unique())
    official_test = set(meta[meta.set == "val"].site.unique())
    assert test_b == official_test, (test_b, official_test)
    assert val_b <= official_train and train_b == official_train - val_b
    assert len(train_b) == 11 and len(val_b) == 4 and len(test_b) == 6

    s1 = json.loads((A / "splits/S1.json").read_text())
    fold_test_sites = []
    for f in s1["folds"]:
        if "test_sites" in f:
            fold_test_sites.append(sorted(f["test_sites"]))
        else:
            fold_test_sites.append(sorted({n.split("_xmin")[0].split("-DX")[0].split("-")[1] for n in f["test"]}))

    cases_per_site = meta.groupby("site").case.nunique().to_dict()
    sites = sorted(all_sites, key=lambda s: (-cases_per_site[s], s))
    rows = [("B Train", {s: ("train" if s in train_b else ("val" if s in val_b else "test")) for s in sites}),
            ("B Val", {s: ("train" if s in train_b else ("val" if s in val_b else "test")) for s in sites}),
            ("B Test", {s: ("train" if s in train_b else ("val" if s in val_b else "test")) for s in sites}),
            ("A S2", {s: ("train" if s in official_train else "test") for s in sites})]
    for i, ts in enumerate(fold_test_sites):
        rows.append((f"A S1 f{i+1}", {s: ("test" if s in ts else "train") for s in sites}))

    R, C = len(rows), len(sites)
    im = np.zeros((R, C, 3))
    for r, (_, mapping) in enumerate(rows):
        for c, s in enumerate(sites):
            im[r, c] = to_rgb(V.COL[mapping[s]])
    fig, ax = plt.subplots(figsize=(12.1, 4.2))
    ax.imshow(im, aspect="auto")
    ax.set_xticks(range(C)); ax.set_xticklabels(sites, fontsize=14)
    ax.set_yticks(range(R)); ax.set_yticklabels([r[0] for r in rows], fontsize=14)
    ax.set_xlabel("site (sorted by cases)", fontsize=14)
    ax.grid(False)
    for r in range(R):
        for c, s in enumerate(sites):
            ax.text(c, r, str(cases_per_site[s]), ha="center", va="center", fontsize=14, color="white")
    ax.set_xticks(np.arange(-0.5, C, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, R, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    handles = [Patch(facecolor=V.COL[k], label=k) for k in ("train", "val", "test")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False, fontsize=14)
    fig.subplots_adjust(left=0.10, right=0.995, top=0.99, bottom=0.22)
    files = V.save(fig, "s09/s09_split_map")
    INFO["s09_split_map"] = {"files": files, "sites_order": sites, "cases_per_site": {s: int(cases_per_site[s]) for s in sites},
                             "B_train": sorted(train_b), "B_val": sorted(val_b), "B_test": sorted(test_b),
                             "S1_fold_test_sites": fold_test_sites}
    print("s09: B train/val/test =", len(train_b), len(val_b), len(test_b), "| fold test sites ok")


# ================================================================ s10 HED augmentation using B's HEDStainJitter
def s10() -> None:
    sys.path.insert(0, str(V.B))
    import src.transforms as BT  # B's module (needs albumentations, installed)
    patch = INFO["s04_sample_triplet"]["patch"]
    img = np.asarray(Image.open(ARC / "BCSS_512/train_512" / patch).convert("RGB"))
    variants = [("original", img)]
    params_log = []
    for seed in (0, 1, 2, 3):
        np.random.seed(seed)
        aug = BT.HEDStainJitter(alpha_range=0.15, beta_range=0.05, p=1.0)
        params = aug.get_params()
        out = aug.apply(img, **params)
        variants.append((f"HED jitter (seed {seed})", out))
        params_log.append({"seed": seed, "alpha": [round(float(a), 3) for a in params["alpha"]],
                           "beta": [round(float(b), 3) for b in params["beta"]]})
    fig, axes = plt.subplots(2, 3, figsize=(6.2, 4.2))
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    for ax, (lab, im) in zip(axes.ravel(), variants):
        ax.imshow(im, aspect="equal")
        ax.set_xlabel(lab, fontsize=14)
    axes.ravel()[-1].axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.10, wspace=0.06, hspace=0.28)
    files = V.save(fig, "s10/s10_hed_augmentation")
    INFO["s10_hed_augmentation"] = {"files": files, "patch": patch, "params": params_log,
                                    "source": "BCSS-Histopathology-Segmentation/src/transforms.py::HEDStainJitter (alpha_range 0.15, beta_range 0.05)"}
    print("s10: HED variants on", patch)


# ================================================================ appendix A_label_map
def a_label_map() -> None:
    # groups from the tsv names; assert against B's constants LUT
    groups_b = {k: [c for c in range(22) if BLUT[c] == k] for k in range(5)}
    expect = {"tumor": [1, 19, 20], "stroma": [2], "inflammatory": [3, 10, 11], "necrosis": [4]}
    for k, cl in enumerate(V.B_CLASSES[:4]):
        assert groups_b[k] == expect[cl], (cl, groups_b[k])
    assert sorted(groups_b[4]) == [5, 6, 8, 9, 12, 13, 14, 16, 17, 18, 21]
    assert sorted(c for c in range(22) if BLUT[c] == 255) == [0, 7, 15]

    fig, axes = plt.subplots(1, 5, figsize=(12.1, 3.4), gridspec_kw={"width_ratios": [1.25, 0.75, 2.45, 1.85, 2.75]})
    for k, (ax, cl) in enumerate(zip(axes, V.B_CLASSES)):
        ax.set_facecolor(V.COL[cl])
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        lines = [V.B_LABELS[k]] + [f"{c} {code2name[c]}" for c in groups_b[k]]
        ax.text(0.5, 0.97, "\n".join(lines), transform=ax.transAxes, ha="center", va="top", fontsize=14,
                color="white" if cl in ("tumor", "inflammatory", "other_tissue") else "black")
    fig.text(0.5, 0.03, "ignored (255): 0 outside_roi, 7 exclude, 15 undetermined", ha="center", va="bottom",
             fontsize=14, color="#555555")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.10, wspace=0.04)
    files = V.save(fig, "appendix/A_label_map")
    INFO["A_label_map"] = {"files": files, "groups": {V.B_CLASSES[k]: [code2name[c] for c in groups_b[k]] for k in range(5)},
                           "ignored": [code2name[c] for c in (0, 7, 15)]}
    print("A_label_map: asserted against B LUT_5CLS")


# ================================================================ appendix B_split_class_share (recomputed from BCSS_512)
def b_split_class_share() -> None:
    cache = TAB / "B_split_class_share.csv"
    src = (V.B / "src/constants.py").read_text(encoding="utf-8")
    val_b = set(eval(re.search(r"VAL_INSTITUTES = (\{[^}]+\})", src).group(1)))
    test_b = set(eval(re.search(r"TEST_INSTITUTES = (\{[^}]+\})", src).group(1)))
    if cache.exists():
        df = pd.read_csv(cache)
    else:
        acc = {s: np.zeros(5, dtype=np.int64) for s in ("Train", "Val", "Test")}
        for sub, split in (("train_512", "train_512"), ("val_512", "val_512")):
            d_img, d_msk = ARC / "BCSS_512" / sub, ARC / f"BCSS_512/{sub.replace('512', 'mask_512')}"
            for name in sorted(p.name for p in d_img.iterdir() if p.suffix == ".png"):
                raw = np.asarray(Image.open(d_msk / name).convert("L"))
                m = BLUT[np.clip(raw, 0, 255)]
                site = name.split("_xmin")[0].split("-DX")[0].split("-")[1]
                if sub == "val_512":
                    group = "Test"
                else:
                    group = "Val" if site in val_b else "Train"
                for r in range(2):
                    for c in range(2):
                        tile = m[r * 256:(r + 1) * 256, c * 256:(c + 1) * 256]
                        valid = tile != 255
                        vf = valid.mean()
                        if group == "Test":
                            if vf == 0:
                                continue
                        elif vf < 0.05:
                            continue
                        acc[group] += np.bincount(tile[valid], minlength=5)
        rows = []
        for g, arr in acc.items():
            tot = arr.sum()
            rows.append({"split": g, **{cl: round(float(100 * arr[k] / tot), 2) for k, cl in enumerate(V.B_CLASSES)},
                         "valid_px": int(tot)})
        df = pd.DataFrame(rows)
        df.to_csv(cache, index=False)

    fig, ax = plt.subplots(figsize=(12.1, 3.4))
    x = np.arange(3)
    width = 0.15
    splits = ["Train", "Val", "Test"]
    for k, cl in enumerate(V.B_CLASSES):
        vals = [float(df.loc[df.split == s, cl].iloc[0]) for s in splits]
        bars = ax.bar(x + (k - 2) * width, vals, width=width, color=V.COL[cl], label=V.B_LABELS[k])
        for xb, v in zip(x + (k - 2) * width, vals):
            ax.text(xb, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=14)
    ax.set_xticks(x); ax.set_xticklabels(splits, fontsize=14)
    ax.set_ylabel("% of valid pixels", fontsize=14)
    ax.set_ylim(0, 50)
    ax.legend(fontsize=14, frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    ax.grid(axis="y", alpha=0.3)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.86, bottom=0.14)
    files = V.save(fig, "appendix/B_split_class_share")
    INFO["B_split_class_share"] = {"files": files, "table": df.round(2).to_dict(orient="records"),
                                   "source": "recomputed from BCSS_512 masks with B/src/constants.py LUT_5CLS and the <5% valid-tissue tile filter (train/val) / 0% (test)"}
    print("B_split_class_share:\n", df.round(2).to_string(index=False))


if __name__ == "__main__":
    s04(); s06(); s07(); s08(); s09(); s10(); a_label_map(); b_split_class_share()
    out = TAB / "figure_data_data.json"
    prev = json.loads(out.read_text()) if out.exists() else {}
    prev.update(INFO)
    out.write_text(json.dumps(prev, indent=1, default=str))
    print("wrote", out)
