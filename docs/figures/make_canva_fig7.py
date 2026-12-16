import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

OUT_DIR = "docs/figures/canva_edits"
os.makedirs(OUT_DIR, exist_ok=True)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CCCCCC",
    "axes.linewidth": 0.9,
})

fig = plt.figure(figsize=(12.6, 4.5), dpi=300)
fig.patch.set_facecolor("white")
gs = fig.add_gridspec(1, 3, width_ratios=[1.00, 1.02, 1.56], wspace=0.36, left=0.06, right=0.975, top=0.87, bottom=0.19)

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
ax1.set_title("(a) 224×224: 100% Case Leakage", fontsize=11.6, fontweight="bold", color="#1E1E2F", pad=12)
ax1.grid(axis="y", alpha=0.25, linestyle="--")
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.tick_params(axis="both", labelsize=10)

# --- Panel (b): 224x224 Mask Corruption ---
ax2 = fig.add_subplot(gs[1])
ax2.pie(
    [78.6, 21.4],
    colors=["#C87D7D", "#EDEDED"],
    startangle=90,
    counterclock=False,
    radius=0.82,
    center=(0, -0.09),
    wedgeprops=dict(width=0.33, edgecolor="white", linewidth=1.8),
    autopct="%1.1f%%",
    pctdistance=0.80,
    textprops={"fontsize": 10, "fontweight": "bold", "color": "#222"},
)
ax2.text(0, -0.09, "50.1M\nlabel 0 px", ha="center", va="center", fontsize=10, fontweight="bold", color="#333")
ax2.set_xlim(-1.1, 1.1)
ax2.set_ylim(-1.05, 1.08)
ax2.set_title("(b) 224×224: Hidden Label Loss", fontsize=11.6, fontweight="bold", color="#1E1E2F", pad=12)
ax2.legend(
    [Patch(facecolor="#C87D7D"), Patch(facecolor="#EDEDED", edgecolor="#CCC")],
    ["Real tissue (78.6%)", "White glass (21.4%)"],
    loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=1, frameon=False, fontsize=9.8
)
ax2.text(0.5, 0.96, "Stroma erased → 0 in 7–9% of patches", transform=ax2.transAxes,
         ha="center", va="top", fontsize=9.0, fontweight="bold", color="#9B2C2C",
         bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF0F0", edgecolor="#E5A5A5", linewidth=0.9))

# --- Panel (c): 512x512 — 12 Representative of 22 Original Classes (Clean 3-color Legend) ---
ax3 = fig.add_subplot(gs[2])
labels_512 = [
    "tumor (1)",
    "stroma (2)",
    "outside_roi (0)",
    "lymphocyte (3)",
    "necrosis (4)",
    "exclude (7)",
    "fat (9)",
    "blood_vessel (18)",
    "dcis (20)*",
    "mucoid (12)",
    "nerve (16)*",
    "other (21) [empty]",
]
pcts_512 = [31.576, 28.547, 20.087, 8.469, 5.285, 2.145, 1.286, 0.452, 0.055, 0.003, 0.001, 0.0002]
C_MAIN = "#7C5CE6"
C_IGN  = "#4A5568"
C_RARE = "#E76F51"
bar_cols = [
    C_MAIN, C_MAIN, C_IGN, C_MAIN, C_MAIN, C_IGN,
    C_RARE, C_RARE, C_RARE, C_RARE, C_RARE, C_RARE
]
y_pos = np.arange(len(labels_512))[::-1]
ax3.barh(y_pos, pcts_512, color=bar_cols, height=0.68)
ax3.set_xscale("log")
ax3.set_xlim(1e-4, 240)
ax3.set_yticks(y_pos)
ax3.set_yticklabels(labels_512, fontsize=9.2)
ax3.set_xlabel("% of pixels in BCSS_512 (log scale)", fontsize=9.8, color="#333")
ax3.set_title("(c) 512×512: 12 of 22 Classes (1:32,242)", fontsize=11.4, fontweight="bold", color="#1E1E2F", pad=12)
ax3.grid(axis="x", alpha=0.25, linestyle="--")
ax3.spines["top"].set_visible(False)
ax3.spines["right"].set_visible(False)
ax3.tick_params(axis="x", labelsize=9.3)

for y, v, lbl in zip(y_pos, pcts_512, labels_512):
    txt = "0.000%" if "empty" in lbl else (f"{v:.1f}%" if v >= 1 else f"{v:.3f}%")
    ax3.text(v * 1.28, y, txt, va="center", ha="left", fontsize=8.4, color="#222",
             fontweight="bold" if v >= 20 or v <= 0.001 else "normal")

# Super clear 3-color legend inside lower-right whitespace of Panel (c)
legend_handles = [
    Patch(facecolor=C_MAIN, label="Main classes (~97% valid)"),
    Patch(facecolor=C_IGN,  label="Ignored (22.3% total)"),
    Patch(facecolor=C_RARE, label="Rare / split-only* / empty"),
]
leg = ax3.legend(
    handles=legend_handles,
    loc="lower right",
    frameon=True,
    facecolor="white",
    edgecolor="#DDD",
    framealpha=0.96,
    fontsize=8.3,
    handlelength=1.1,
    borderpad=0.45,
    labelspacing=0.35,
)
# Tiny footnote right below x-axis of Panel (c)
ax3.text(0.5, -0.23, "*Only in train or val (4 rare classes); no separate val split",
         transform=ax3.transAxes, ha="center", va="top", fontsize=8.3, color="#666", style="italic")

p7 = os.path.join(OUT_DIR, "s07_audit_224_512.png")
fig.savefig(p7, dpi=300, facecolor="white")
plt.close(fig)
print("Saved", p7)
