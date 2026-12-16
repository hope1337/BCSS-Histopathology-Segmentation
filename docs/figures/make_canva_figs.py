import os
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, FancyBboxPatch
from PIL import Image

OUT_DIR = "docs/figures/canva_edits"
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CCCCCC",
    "axes.linewidth": 0.9,
})

# ==========================================================
# 1. Slide 06 Figure: 6 neutral H&E patches across hospitals
# ==========================================================
# Pick 6 clean, diverse-hospital 512x512 patches (A2, C8, E2, D8, AN, GM)
def find_patch(site, folder):
    cands = sorted(glob.glob(f"data/BCSS_512/{folder}/TCGA-{site}-*.png"))
    # pick one near middle with rich tissue (non-white, decent variance)
    best = cands[len(cands)//2]
    best_score = -1
    step = max(1, len(cands)//25)
    for p in cands[::step]:
        arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)
        white_frac = ((arr > 225).all(axis=2)).mean()
        if white_frac < 0.15:
            score = arr.std() - white_frac * 100
            if score > best_score:
                best_score = score
                best = p
    return best

specs = [
    ("A2", "train_512"),
    ("C8", "train_512"),
    ("E2", "val_512"),
    ("D8", "train_512"),
    ("AN", "train_512"),
    ("GM", "val_512"),
]

fig, axes = plt.subplots(2, 3, figsize=(7.6, 5.2), dpi=300)
fig.patch.set_facecolor("white")
border_col = "#7C5CE6"

for ax, (site, folder) in zip(axes.ravel(), specs):
    path = find_patch(site, folder)
    img = np.asarray(Image.open(path).convert("RGB"))
    ax.imshow(img)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(border_col)
        sp.set_linewidth(2.2)
    ax.set_xlabel(f"Hospital {site}", fontsize=13, fontweight="bold", color="#4A389E", labelpad=5)

fig.subplots_adjust(left=0.02, right=0.98, top=0.97, bottom=0.09, wspace=0.10, hspace=0.22)
p6 = os.path.join(OUT_DIR, "s06_bcss_intro_gallery.png")
fig.savefig(p6, dpi=300, facecolor="white")
plt.close(fig)
print("Saved", p6)

# ==========================================================
# 2. Slide 07 Figure: Data Audit (BOTH 224x224 & 512x512)
# ==========================================================
fig = plt.figure(figsize=(12.6, 3.95), dpi=300)
fig.patch.set_facecolor("white")
gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.0, 1.45], wspace=0.28, left=0.055, right=0.985, top=0.86, bottom=0.19)

# --- Panel (a): 224x224 Patient Leakage ---
ax1 = fig.add_subplot(gs[0])
splits = ["Train\n(30,786)", "Val\n(5,403)", "Test\n(4,021)"]
vals = [151, 151, 151]
cols = ["#2B6CB0", "#2A9D8F", "#E76F51"]
bars = ax1.bar(splits, vals, width=0.52, color=cols, edgecolor="none")
for b, v in zip(bars, vals):
    ax1.text(b.get_x() + b.get_width()/2, v + 5, f"{v}/151", ha="center", va="bottom", fontsize=11, fontweight="bold", color="#222")
ax1.text(2, 75, "No masks!", ha="center", va="center", fontsize=10.5, fontweight="bold", color="white",
         bbox=dict(boxstyle="round,pad=0.25", facecolor="#B23A1E", edgecolor="none"))
ax1.set_ylim(0, 198)
ax1.set_ylabel("Unique patients (out of 151)", fontsize=10.5, color="#333")
ax1.set_title("(a) 224×224: 100% Case Leakage", fontsize=12, fontweight="bold", color="#1E1E2F", pad=10)
ax1.grid(axis="y", alpha=0.25, linestyle="--")
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.tick_params(axis="both", labelsize=10)

# --- Panel (b): 224x224 Mask Corruption ---
ax2 = fig.add_subplot(gs[1])
wedges, texts, autotexts = ax2.pie(
    [78.6, 21.4],
    colors=["#C87D7D", "#EDEDED"],
    startangle=90,
    counterclock=False,
    wedgeprops=dict(width=0.38, edgecolor="white", linewidth=1.8),
    autopct="%1.1f%%",
    pctdistance=0.80,
    textprops={"fontsize": 10.5, "fontweight": "bold", "color": "#222"},
)
ax2.text(0, 0.05, "50.1M\nlabel 0 px", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#333")
ax2.set_title("(b) 224×224: Hidden Label Loss", fontsize=12, fontweight="bold", color="#1E1E2F", pad=10)
ax2.legend(
    [Patch(facecolor="#C87D7D"), Patch(facecolor="#EDEDED", edgecolor="#CCC")],
    ["Real tissue (78.6%)", "White glass (21.4%)"],
    loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=1, frameon=False, fontsize=9.8
)
# Callout pill at top-right/bottom inside panel
ax2.text(0.5, 0.96, "Stroma erased → 0 in 7–9% of patches", transform=ax2.transAxes,
         ha="center", va="top", fontsize=9.3, fontweight="bold", color="#9B2C2C",
         bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF0F0", edgecolor="#E5A5A5", linewidth=0.9))

# --- Panel (c): 512x512 Raw 22-Code Imbalance & Ignore/Split Issues ---
ax3 = fig.add_subplot(gs[2])
labels_512 = [
    "tumor (1)",
    "stroma (2)",
    "outside_roi (0) [ign]",
    "lymphocyte (3)",
    "necrosis (4)",
    "exclude (7) [ign]",
    "fat (9)",
    "blood_vessel (18)",
    "dcis (20)*",
    "mucoid (12)",
    "nerve (16)*",
    "other (21) [empty]",
]
pcts_512 = [31.576, 28.547, 20.087, 8.469, 5.285, 2.145, 1.286, 0.452, 0.055, 0.003, 0.001, 0.0002]
bar_cols = [
    "#7C5CE6", "#7C5CE6", "#4A5568", "#7C5CE6", "#7C5CE6", "#4A5568",
    "#A78BFA", "#A78BFA", "#E76F51", "#A78BFA", "#E76F51", "#CBD5E0"
]
y_pos = np.arange(len(labels_512))[::-1]
ax3.barh(y_pos, pcts_512, color=bar_cols, height=0.68)
ax3.set_xscale("log")
ax3.set_xlim(1e-4, 200)
ax3.set_yticks(y_pos)
ax3.set_yticklabels(labels_512, fontsize=9.2)
ax3.set_xlabel("% of pixels in BCSS_512 (log scale)", fontsize=10, color="#333")
ax3.set_title("(c) 512×512: 1:32,242 Imbalance & 22.3% Ignore", fontsize=12, fontweight="bold", color="#1E1E2F", pad=10)
ax3.grid(axis="x", alpha=0.25, linestyle="--")
ax3.spines["top"].set_visible(False)
ax3.spines["right"].set_visible(False)
ax3.tick_params(axis="x", labelsize=9.5)

for y, v, lbl in zip(y_pos, pcts_512, labels_512):
    txt = "0.000%" if "empty" in lbl else (f"{v:.1f}%" if v >= 1 else f"{v:.3f}%")
    ax3.text(v * 1.28, y, txt, va="center", ha="left", fontsize=8.4, color="#222", fontweight="bold" if v >= 20 or v <= 0.001 else "normal")

# Legend note for red bars (*)
ax3.text(0.99, 0.04, "*4 rare codes split-exclusive\nOnly train_512 / val_512 (no val)",
         transform=ax3.transAxes, ha="right", va="bottom", fontsize=8.5, color="#9B2C2C",
         bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF5F5", edgecolor="#E5A5A5", linewidth=0.8))

p7 = os.path.join(OUT_DIR, "s07_audit_224_512.png")
fig.savefig(p7, dpi=300, facecolor="white")
plt.close(fig)
print("Saved", p7)
