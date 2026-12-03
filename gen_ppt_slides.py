"""
Generate two presentation slide images:
1. Dataset Overview slide (orange table style)
2. System Architecture flowchart (UML activity diagram style)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.patheffects as pe
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# SLIDE 1 — Dataset Overview Table (orange style)
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(16, 9))
ax.set_xlim(0, 16); ax.set_ylim(0, 9)
ax.axis("off")
fig.patch.set_facecolor("#F5F5F5")

# Title
ax.text(8, 8.55, "Dataset Overview — NIH ChestX-ray14",
        ha="center", va="center", fontsize=22,
        fontweight="bold", color="#8B1A1A",
        fontfamily="serif")

# Colors
HDR_COLOR  = "#E8845A"   # darker orange header
ROW_COLORS = ["#FAC3A0", "#F5B08A"]  # alternating light/medium orange
BORDER     = "white"
TEXT_DARK  = "#1A1A1A"
TEXT_BOLD  = "#1A1A1A"

# Column definitions: (x_start, width, header)
cols = [
    (0.3,  1.5,  "Sl. No."),
    (1.8,  2.8,  "Attribute"),
    (4.6,  2.8,  "Value"),
    (7.4,  8.3,  "Description"),
]

# Header row
hdr_y = 7.85; hdr_h = 0.60
for (x, w, lbl) in cols:
    rect = FancyBboxPatch((x, hdr_y), w, hdr_h,
                          boxstyle="square,pad=0",
                          facecolor=HDR_COLOR, edgecolor=BORDER,
                          linewidth=1.5, zorder=2)
    ax.add_patch(rect)
    ax.text(x + w/2, hdr_y + hdr_h/2, lbl,
            ha="center", va="center",
            fontsize=12, fontweight="bold", color="white", zorder=3)

# Data rows
rows = [
    ("1",
     "Total Images",
     "112,120",
     "Full NIH ChestX-ray14 corpus — 112,120 frontal-view chest X-rays from 30,805 unique\n"
     "patients. Far exceeds the 70,000-image requirement. Processed entirely on Apache Spark."),

    ("2",
     "Disease Labels",
     "14 (multi-label, NLP-mined)",
     "14 thoracic disease labels mined from radiology reports using NLP, including Pneumonia\n"
     "and No Finding (Normal). Multi-label structure — a single image can carry multiple labels."),

    ("3",
     "Training / Test Split",
     "86,524 train  |  25,596 test",
     "Official NIH train/test split (train_val_list.txt, test_list.txt) used throughout.\n"
     "CrossValidator folds drawn from training set only; test set evaluated once."),

    ("4",
     "Pneumonia Images",
     "1,431  (1.3%)",
     "Binary label strategy (presence): label = 1 if 'Pneumonia' appears in Finding Labels,\n"
     "label = 0 otherwise. Produces a severe 77:1 class imbalance requiring inverse-frequency\n"
     "class weighting (Pneumonia weight ≈ 39.2 vs Normal ≈ 0.51)."),

    ("5",
     "Normal Images",
     "110,689  (98.7%)",
     "Normal class dominates the corpus (98.7%). Without class weighting, all classifiers\n"
     "collapse to predicting Normal for every image, achieving high accuracy but zero\n"
     "Pneumonia recall — the classic majority-class collapse at 77:1 imbalance."),

    ("6",
     "Feature Dimension",
     "1,024-d  (DenseNet121 pooled)",
     "Pretrained DenseNet121 (ImageNet weights, frozen) extracts a 1,024-dimensional global\n"
     "average-pooled feature vector per image. 112,120 × 1,024 feature table = 839 MB Parquet\n"
     "stored as 12 part files. Input to every Spark MLlib stage."),
]

row_h = 1.08
start_y = 7.85 - row_h

for i, (sl, attr, val, desc) in enumerate(rows):
    y = start_y - i * row_h
    color = ROW_COLORS[i % 2]
    for j, (x, w, _) in enumerate(cols):
        rect = FancyBboxPatch((x, y - row_h), w, row_h,
                              boxstyle="square,pad=0",
                              facecolor=color, edgecolor=BORDER,
                              linewidth=1.2, zorder=2)
        ax.add_patch(rect)

    # Sl. No.
    ax.text(cols[0][0] + cols[0][1]/2, y - row_h/2, sl,
            ha="center", va="center", fontsize=12,
            fontweight="bold", color=TEXT_BOLD, zorder=3)
    # Attribute
    ax.text(cols[1][0] + 0.12, y - row_h/2, attr,
            ha="left", va="center", fontsize=10.5,
            fontweight="bold", color=TEXT_BOLD, zorder=3)
    # Value
    ax.text(cols[2][0] + 0.12, y - row_h/2, val,
            ha="left", va="center", fontsize=10,
            color=TEXT_DARK, zorder=3)
    # Description
    ax.text(cols[3][0] + 0.15, y - row_h/2, desc,
            ha="left", va="center", fontsize=9,
            color=TEXT_DARK, zorder=3, linespacing=1.4)

# Footer
ax.text(0.3, 0.12,
        "Source: NIH ChestX-ray14 — Wang et al. (2017) CVPR.  Official split files: train_val_list.txt / test_list.txt.",
        ha="left", va="center", fontsize=8, color="#555555", style="italic")

fig.tight_layout(pad=0.3)
fig.savefig("output/figures/slide_dataset.png", dpi=150, bbox_inches="tight")
fig.savefig("report/slide_dataset.png",          dpi=150, bbox_inches="tight")
plt.close(fig)
print("saved slide_dataset.png")


# ─────────────────────────────────────────────────────────────────────────────
# SLIDE 2 — System Architecture Flowchart (UML activity diagram style)
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(11, 18))
ax.set_xlim(0, 11); ax.set_ylim(0, 18)
ax.axis("off")
fig.patch.set_facecolor("white")

ax.text(5.5, 17.6, "System Architecture — Pipeline Flow",
        ha="center", va="center", fontsize=16,
        fontweight="bold", color="#1A1A1A", fontfamily="sans-serif")

# ── Helper functions ──────────────────────────────────────────────────────────
def rounded_box(ax, cx, cy, w, h, text, facecolor="#F0F0F0",
                edgecolor="#555555", fontsize=10, bold=False,
                textcolor="#1A1A1A", lw=1.5):
    rect = FancyBboxPatch((cx - w/2, cy - h/2), w, h,
                          boxstyle="round,pad=0.12",
                          facecolor=facecolor, edgecolor=edgecolor,
                          linewidth=lw, zorder=3)
    ax.add_patch(rect)
    ax.text(cx, cy, text, ha="center", va="center",
            fontsize=fontsize, fontweight="bold" if bold else "normal",
            color=textcolor, zorder=4, wrap=True,
            multialignment="center")

def arrow_down(ax, x, y_top, y_bot, color="#555555"):
    ax.annotate("", xy=(x, y_bot + 0.05),
                xytext=(x, y_top - 0.05),
                arrowprops=dict(arrowstyle="-|>", color=color,
                                lw=1.8, mutation_scale=14))

def section_box(ax, x0, y0, w, h, label, color="#E8E8E8"):
    rect = FancyBboxPatch((x0, y0), w, h,
                          boxstyle="round,pad=0.05",
                          facecolor=color, edgecolor="#999999",
                          linewidth=1.2, zorder=1, alpha=0.5)
    ax.add_patch(rect)
    ax.text(x0 + 0.12, y0 + h - 0.18, label,
            ha="left", va="top", fontsize=9.5,
            fontweight="bold", color="#444444", zorder=2,
            style="italic")

CX = 5.5   # centre x

# ── START node ────────────────────────────────────────────────────────────────
circle_start = plt.Circle((CX, 17.1), 0.18, color="#1A1A1A", zorder=5)
ax.add_patch(circle_start)
arrow_down(ax, CX, 16.92, 16.52)

# ── Box 1: Input ──────────────────────────────────────────────────────────────
rounded_box(ax, CX, 16.3, 7.0, 0.5,
            "NIH ChestX-ray14  |  112,120 PNG X-rays  |  12 tar.gz archives (~42 GB)",
            facecolor="#D6EAF8", edgecolor="#2980B9", fontsize=9.5)
arrow_down(ax, CX, 16.05, 15.65)

# ── STAGE 1 section ───────────────────────────────────────────────────────────
section_box(ax, 1.0, 13.9, 9.0, 1.65, "Stage 1  —  Feature Extraction", "#EBF5FB")
rounded_box(ax, CX, 15.4, 7.0, 0.50,
            "Incremental extraction: one archive at a time  →  peak disk ≤ 4 GB",
            facecolor="#D6EAF8", edgecolor="#2980B9", fontsize=9.5)
arrow_down(ax, CX, 15.15, 14.75)
rounded_box(ax, CX, 14.5, 7.5, 0.60,
            "DenseNet121 (PyTorch, frozen ImageNet weights)  →  1,024-d pooled feature vector per image",
            facecolor="#D6EAF8", edgecolor="#2980B9", fontsize=9.5)
arrow_down(ax, CX, 14.2, 13.8)
rounded_box(ax, CX, 13.55, 7.0, 0.50,
            "Write Parquet part file  |  Delete PNGs  |  Repeat for all 12 archives",
            facecolor="#D6EAF8", edgecolor="#2980B9", fontsize=9.5)
arrow_down(ax, CX, 13.3, 12.9)

# ── STAGE 2 section ───────────────────────────────────────────────────────────
section_box(ax, 1.0, 11.1, 9.0, 1.65, "Stage 2  —  Spark DataFrame Processing", "#E9F7EF")
rounded_box(ax, CX, 12.65, 7.0, 0.50,
            "Load 839 MB Parquet  →  Spark DataFrame  (112,120 × 1,024)",
            facecolor="#D5F5E3", edgecolor="#27AE60", fontsize=9.5)
arrow_down(ax, CX, 12.4, 12.0)
rounded_box(ax, CX, 11.75, 7.5, 0.60,
            "VectorAssembler  →  StandardScaler  |  Inverse-frequency class weighting  (77:1 imbalance)",
            facecolor="#D5F5E3", edgecolor="#27AE60", fontsize=9.5)
arrow_down(ax, CX, 11.45, 11.05)

# ── STAGE 3 section ───────────────────────────────────────────────────────────
section_box(ax, 1.0, 8.4, 9.0, 2.5, "Stage 3  —  Spark MLlib Classification + Tuning", "#FDEDEC")
rounded_box(ax, CX, 10.65, 8.0, 0.60,
            "Train 3 classifiers:  Logistic Regression  |  Random Forest (100 trees)  |  GBT (maxIter=50)",
            facecolor="#FADBD8", edgecolor="#E74C3C", fontsize=9.5)
arrow_down(ax, CX, 10.35, 9.95)
rounded_box(ax, CX, 9.7, 8.0, 0.60,
            "CrossValidator  +  ParamGridBuilder   |   grid: maxIter ∈ {20,50},  maxDepth ∈ {3,5}",
            facecolor="#FADBD8", edgecolor="#E74C3C", fontsize=9.5)
arrow_down(ax, CX, 9.4, 9.0)
rounded_box(ax, CX, 8.75, 8.0, 0.60,
            "Best GBT  →  depth=3, iter=50   |   AUC = 0.604   |   Pneumonia Recall = 49.7%",
            facecolor="#FADBD8", edgecolor="#E74C3C", fontsize=9.5, bold=True)
arrow_down(ax, CX, 8.45, 8.05)

# ── STAGE 4 section ───────────────────────────────────────────────────────────
section_box(ax, 1.0, 5.85, 9.0, 2.05, "Stage 4  —  Unsupervised Clustering + PCA", "#F9EBEA")
rounded_box(ax, CX, 7.65, 8.0, 0.60,
            "KMeans  (k = 2–8)  |  Silhouette evaluation  →  Best k = 2  (sil = 0.1529)",
            facecolor="#F5CBA7", edgecolor="#E67E22", fontsize=9.5)
arrow_down(ax, CX, 7.35, 6.95)
rounded_box(ax, CX, 6.7, 8.0, 0.60,
            "PCA  →  2-D projection  (PC1 = 10.2%, PC2 = 6.1%)  |  Cluster vs Label cross-tabulation",
            facecolor="#F5CBA7", edgecolor="#E67E22", fontsize=9.5)
arrow_down(ax, CX, 6.4, 6.0)

# ── STAGE 5 section ───────────────────────────────────────────────────────────
section_box(ax, 1.0, 3.5, 9.0, 2.35, "Stage 5  —  FP-Growth Pattern Mining + Scalability", "#F5EEF8")
rounded_box(ax, CX, 5.6, 8.5, 0.60,
            "Discretize top-10 features (LOW/MED/HIGH)  →  FP-Growth on full corpus, Pneumonia, Normal",
            facecolor="#E8DAEF", edgecolor="#8E44AD", fontsize=9.5)
arrow_down(ax, CX, 5.3, 4.9)
rounded_box(ax, CX, 4.65, 8.5, 0.60,
            "Emerging patterns  (GR up to 1.94×)  |  Rules: confidence 0.977, lift 2.12",
            facecolor="#E8DAEF", edgecolor="#8E44AD", fontsize=9.5, bold=True)
arrow_down(ax, CX, 4.35, 3.95)
rounded_box(ax, CX, 3.7, 8.5, 0.60,
            "Scalability study: 17 partitions, sub-linear time  |  Structured Streaming: 49,218 rows/s",
            facecolor="#E8DAEF", edgecolor="#8E44AD", fontsize=9.5)
arrow_down(ax, CX, 3.4, 3.0)

# ── OUTPUT ────────────────────────────────────────────────────────────────────
rounded_box(ax, CX, 2.75, 8.0, 0.50,
            "Streamlit Dashboard  —  7 pages  —  Hosted on Streamlit Cloud",
            facecolor="#D7DBDD", edgecolor="#2C3E50",
            fontsize=10, bold=True)
arrow_down(ax, CX, 2.5, 2.1)

# ── END node ──────────────────────────────────────────────────────────────────
circle_out = plt.Circle((CX, 1.85), 0.20, color="#1A1A1A", zorder=5)
circle_ring = plt.Circle((CX, 1.85), 0.32, color="none",
                          edgecolor="#1A1A1A", linewidth=2.5, zorder=4)
ax.add_patch(circle_out)
ax.add_patch(circle_ring)

fig.tight_layout(pad=0.5)
fig.savefig("output/figures/slide_architecture.png", dpi=150, bbox_inches="tight")
fig.savefig("report/slide_architecture.png",          dpi=150, bbox_inches="tight")
plt.close(fig)
print("saved slide_architecture.png")
print("All slides done.")
