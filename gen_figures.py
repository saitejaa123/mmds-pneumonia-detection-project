"""
Regenerate architecture figure and resize crosstab/PCA to fix gaps.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import os

# ─────────────────────────────────────────────────────────────────────────────
# 1. Architecture figure — proper pipeline flow with boxes and arrows
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(13, 4.2))
ax.set_xlim(0, 13); ax.set_ylim(0, 4.2)
ax.axis("off")
ax.set_facecolor("#F8F9FA")
fig.patch.set_facecolor("#F8F9FA")

# ── Box definitions ──────────────────────────────────────────────────────────
# (x_center, y_center, width, height, title, body_lines, face_color, text_color)
boxes = [
    (1.1,  2.1, 1.8, 3.6,
     "NIH ChestX-ray14",
     ["112,120 X-rays", "12 tar.gz archives", "~42 GB compressed",
      "14 disease labels", "Data_Entry CSV"],
     "#1A374D", "white"),

    (3.3,  2.1, 1.8, 3.6,
     "DenseNet121",
     ["PyTorch (frozen)", "ImageNet weights", "224×224 input",
      "1,024-d pooled", "output vector"],
     "#6B4226", "white"),

    (5.5,  2.1, 1.8, 3.6,
     "Apache Parquet",
     ["839 MB total", "12 part files", "112,120 × 1,024",
      "Incremental write", "10k row-groups"],
     "#1D6A96", "white"),

    (8.0,  3.3, 1.9, 1.5,
     "Classification",
     ["LR / RF / GBT", "CrossValidator", "AUC 0.604"],
     "#8B0000", "white"),

    (8.0,  2.1, 1.9, 1.5,
     "Clustering + PCA",
     ["KMeans k=2–8", "Silhouette sel.", "2-D PCA proj."],
     "#2D4739", "white"),

    (8.0,  0.9, 1.9, 1.5,
     "FP-Growth Mining",
     ["1,122 itemsets", "963 rules", "GR up to 1.94×"],
     "#4A235A", "white"),

    (11.0, 2.1, 1.8, 3.6,
     "Streamlit Dashboard",
     ["7 navigation pages", "Live demo + gauge", "ROC + CM charts",
      "FP-Growth explorer", "Streamlit Cloud"],
     "#0B3D0B", "white"),
]

for (x, y, w, h, title, lines, fc, tc) in boxes:
    # Shadow
    shadow = FancyBboxPatch((x-w/2+0.06, y-h/2-0.06), w, h,
                            boxstyle="round,pad=0.10",
                            facecolor="#CCCCCC", edgecolor="none",
                            linewidth=0, zorder=1, alpha=0.6)
    ax.add_patch(shadow)
    # Main box
    rect = FancyBboxPatch((x-w/2, y-h/2), w, h,
                          boxstyle="round,pad=0.10",
                          facecolor=fc, edgecolor="white",
                          linewidth=1.8, zorder=2)
    ax.add_patch(rect)
    # Title
    ax.text(x, y + h/2 - 0.28, title,
            ha="center", va="center", fontsize=9.5,
            fontweight="bold", color=tc, zorder=3)
    # Divider line
    ax.plot([x-w/2+0.1, x+w/2-0.1],
            [y + h/2 - 0.48, y + h/2 - 0.48],
            color="white", linewidth=0.8, alpha=0.5, zorder=3)
    # Body lines
    n = len(lines)
    body_top = y + h/2 - 0.65
    spacing  = (h - 0.75) / (n + 0.3)
    for i, line in enumerate(lines):
        ax.text(x, body_top - i * spacing, f"• {line}",
                ha="center", va="top", fontsize=7.6,
                color=tc, alpha=0.92, zorder=3)

# ── Arrows ───────────────────────────────────────────────────────────────────
arrow_style = dict(arrowstyle="-|>", color="#444444",
                   lw=2.2, mutation_scale=14)
def harrow(ax, x1, x2, y):
    ax.annotate("", xy=(x2, y), xytext=(x1, y),
                arrowprops=dict(**arrow_style,
                                connectionstyle="arc3,rad=0"))

harrow(ax, 2.0, 2.4, 2.1)   # NIH → DenseNet
harrow(ax, 4.2, 4.6, 2.1)   # DenseNet → Parquet

# Parquet → three MLlib boxes (fan out)
for ytgt, rad in [(3.3, -0.15), (2.1, 0.0), (0.9, 0.15)]:
    ax.annotate("", xy=(7.05, ytgt), xytext=(6.4, 2.1),
                arrowprops=dict(**arrow_style,
                                connectionstyle=f"arc3,rad={rad}"))

# Three MLlib boxes → Dashboard (fan in)
for ytgt, rad in [(3.3, 0.15), (2.1, 0.0), (0.9, -0.15)]:
    ax.annotate("", xy=(10.1, 2.1), xytext=(8.95, ytgt),
                arrowprops=dict(**arrow_style,
                                connectionstyle=f"arc3,rad={rad}"))

# ── Stage labels ─────────────────────────────────────────────────────────────
for x_lbl, lbl in [(1.1,"Stage 1"), (3.3,"Stage 2"),
                   (5.5,"Stage 3"), (8.0,"Stages 4–5–6"),
                   (11.0,"Output")]:
    ax.text(x_lbl, 0.18, lbl, ha="center", va="center",
            fontsize=7.5, color="#555555",
            fontstyle="italic")

ax.set_title(
    "Large-Scale Pneumonia Detection Pipeline  —  "
    "NIH ChestX-ray14  →  DenseNet121  →  Spark MLlib  →  Streamlit",
    fontsize=10, fontweight="bold", color="#1A374D", pad=6)

fig.tight_layout(pad=0.4)
fig.savefig("report/fig1_architecture.png",   dpi=160, bbox_inches="tight")
fig.savefig("output/figures/fig1_architecture.png", dpi=160, bbox_inches="tight")
plt.close(fig)
print("saved fig1_architecture.png")

# ─────────────────────────────────────────────────────────────────────────────
# 2. Crosstab bar chart — shorter (wider, less tall)
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6.5, 2.8))

clusters = ["Cluster 0", "Cluster 1"]
normal   = [69968, 40721]
pneum    = [664,   767]
x = np.arange(len(clusters))
w = 0.55

b1 = ax.bar(x, normal, w, label="Normal (label=0)", color="#2980B9", alpha=0.88)
b2 = ax.bar(x, pneum,  w, bottom=normal, label="Pneumonia (label=1)",
            color="#E74C3C", alpha=0.88)

ax.set_xticks(x); ax.set_xticklabels(clusters, fontsize=11)
ax.set_ylabel("Image Count", fontsize=10)
ax.set_title("KMeans Cluster vs True Label (k=2)", fontsize=11)
ax.legend(loc="upper right", fontsize=9)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{int(v):,}"))
ax.grid(axis="y", alpha=0.3)

for bar, val in zip(b1, normal):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()/2,
            f"{val:,}", ha="center", va="center",
            fontsize=10, color="white", fontweight="bold")

fig.tight_layout(pad=0.5)
fig.savefig("report/fig6_crosstab.png", dpi=150, bbox_inches="tight")
fig.savefig("output/figures/fig6_crosstab.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("saved fig6_crosstab.png")

# ─────────────────────────────────────────────────────────────────────────────
# 3. Silhouette curve — shorter
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6.5, 2.8))
ks   = [2, 3, 4, 5, 6, 8]
sils = [0.1529, 0.0815, 0.0800, 0.0637, 0.0634, 0.0385]
ax.plot(ks, sils, "o-", color="#E74C3C", linewidth=2, markersize=7)
ax.scatter([2], [0.1529], s=200, color="#E74C3C", zorder=5,
           marker="*", label="Best k=2 (sil=0.153)")
ax.set_xlabel("Number of Clusters k", fontsize=10)
ax.set_ylabel("Silhouette Score", fontsize=10)
ax.set_title("KMeans Silhouette Score vs k (112,120 Images)", fontsize=11)
ax.set_xticks(ks); ax.grid(alpha=0.3); ax.legend(fontsize=9)
fig.tight_layout(pad=0.5)
fig.savefig("report/fig5_silhouette.png", dpi=150, bbox_inches="tight")
fig.savefig("output/figures/fig5_silhouette.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("saved fig5_silhouette.png")

print("All figures done.")
