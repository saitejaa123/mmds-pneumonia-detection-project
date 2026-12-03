"""
Generate all figure images for the IEEE report.
Run: python generate_figures.py
Writes PNGs to output/figures/
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

FIG_DIR = os.path.join(os.path.dirname(__file__), "output", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

BLUE   = "#2980B9"
GREEN  = "#27AE60"
RED    = "#C0392B"
PURPLE = "#8E44AD"
GRAY   = "#7F8C8D"
DARK   = "#2C3E50"

def save(name):
    plt.savefig(os.path.join(FIG_DIR, name), dpi=180, bbox_inches="tight",
                facecolor="white")
    plt.close()
    print(f"  saved {name}")


# ── Fig 1: System Architecture Block Diagram ─────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 4))
ax.set_xlim(0, 10); ax.set_ylim(0, 4); ax.axis("off")

blocks = [
    (0.3, 1.2, 1.8, 1.6, "#D6EAF8", DARK,
     "STAGE 1\nDenseNet121\nFeature Extraction\n(PyTorch)"),
    (2.5, 1.2, 1.8, 1.6, "#D5F5E3", DARK,
     "STAGE 2\nSpark DataFrame\n112,120 rows\n1,024 features"),
    (4.7, 1.2, 1.8, 1.6, "#FDEDEC", DARK,
     "STAGE 3\nSpark MLlib\nClassification\n(LR / RF / GBT)"),
    (6.9, 1.2, 1.8, 1.6, "#F5EEF8", DARK,
     "STAGE 4\nSpark MLlib\nClustering\n(KMeans + PCA)"),
    (4.7, 0.0, 1.8, 0.9, "#FEF9E7", DARK,
     "OUTPUT\nMetrics & Predictions"),
    (6.9, 0.0, 1.8, 0.9, "#FEF9E7", DARK,
     "OUTPUT\nClusters & PCA Plot"),
]
for (x, y, w, h, fc, ec, txt) in blocks:
    ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h,
        boxstyle="round,pad=0.08", facecolor=fc,
        edgecolor=ec, linewidth=1.2))
    ax.text(x + w/2, y + h/2, txt, ha="center", va="center",
            fontsize=7.5, color=DARK, fontweight="bold", linespacing=1.4)

arrows = [(2.1, 2.0, 0.35, 0), (4.3, 2.0, 0.35, 0), (6.5, 2.0, 0.35, 0),
          (5.6, 1.2, 0, -0.25), (7.8, 1.2, 0, -0.25)]
for (x, y, dx, dy) in arrows:
    ax.annotate("", xy=(x+dx, y+dy), xytext=(x, y),
                arrowprops=dict(arrowstyle="->", color=DARK, lw=1.5))

ax.text(5.0, 3.6, "Large-Scale Pneumonia Detection Pipeline",
        ha="center", fontsize=11, fontweight="bold", color=DARK)

# Input label
ax.text(1.2, 3.0, "112,120 NIH Chest X-Rays\n(images_001…012.tar.gz)",
        ha="center", fontsize=7, color=GRAY)
ax.annotate("", xy=(1.2, 2.82), xytext=(1.2, 2.6),
            arrowprops=dict(arrowstyle="->", color=GRAY, lw=1.2))
save("fig1_architecture.png")


# ── Fig 2: Class Distribution Pie ────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(5, 4))
sizes  = [110689, 1431]
labels = ["Normal\n(110,689 — 98.7%)", "Pneumonia\n(1,431 — 1.3%)"]
colors = [BLUE, RED]
wedges, texts, autotexts = ax.pie(
    sizes, labels=labels, autopct="%1.1f%%",
    colors=colors, startangle=90,
    wedgeprops=dict(edgecolor="white", linewidth=1.5),
    pctdistance=0.75, labeldistance=1.12,
    textprops=dict(fontsize=9))
for at in autotexts:
    at.set_color("white"); at.set_fontsize(9); at.set_fontweight("bold")
ax.set_title("NIH ChestX-ray14 Class Distribution\n(112,120 total images)",
             fontsize=10, fontweight="bold", color=DARK, pad=10)
save("fig2_class_distribution.png")


# ── Fig 3: Classification Metrics Grouped Bar ─────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 4.5))
models  = ["Logistic Regression", "Random Forest", "GBT"]
metrics = ["AUC", "Accuracy", "F1-Score", "Precision", "Recall"]
data = [
    [0.600, 0.692, 0.799, 0.962, 0.692],
    [0.591, 0.759, 0.844, 0.960, 0.759],
    [0.574, 0.873, 0.913, 0.959, 0.873],
]
x   = np.arange(len(metrics))
w   = 0.22
bar_colors = [BLUE, GREEN, RED]
for i, (model, vals, clr) in enumerate(zip(models, data, bar_colors)):
    bars = ax.bar(x + i*w - w, vals, w, label=model, color=clr,
                  edgecolor="white", linewidth=0.5)
    for bar in bars:
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                f"{bar.get_height():.3f}", ha="center", va="bottom",
                fontsize=6.5, color=DARK)
ax.set_xticks(x); ax.set_xticklabels(metrics, fontsize=9)
ax.set_ylim(0, 1.12)
ax.set_ylabel("Score", fontsize=9); ax.set_xlabel("Metric", fontsize=9)
ax.set_title("Spark MLlib Classification Results — All Models vs All Metrics",
             fontsize=10, fontweight="bold", color=DARK, pad=8)
ax.legend(fontsize=8, loc="upper left")
ax.grid(axis="y", linestyle="--", alpha=0.4)
ax.spines[["top","right"]].set_visible(False)
save("fig3_classification_bars.png")


# ── Fig 4: Radar / Spider Chart ───────────────────────────────────────────────
metrics_r = ["AUC", "Accuracy", "F1", "Precision", "Recall"]
data_r = {
    "Logistic Regression": [0.600, 0.692, 0.799, 0.962, 0.692],
    "Random Forest":        [0.591, 0.759, 0.844, 0.960, 0.759],
    "GBT":                  [0.574, 0.873, 0.913, 0.959, 0.873],
}
N = len(metrics_r)
angles = [n/float(N)*2*np.pi for n in range(N)] + [0]
fig, ax = plt.subplots(figsize=(5, 5), subplot_kw=dict(polar=True))
ax.set_theta_offset(np.pi/2); ax.set_theta_direction(-1)
ax.set_rlabel_position(30)
plt.yticks([0.2,0.4,0.6,0.8,1.0], ["0.2","0.4","0.6","0.8","1.0"],
           color=GRAY, size=7)
ax.set_ylim(0, 1.0)
ax.set_xticks(angles[:-1])
ax.set_xticklabels(metrics_r, fontsize=9, color=DARK)
for (name, vals), clr in zip(data_r.items(), bar_colors):
    v = vals + [vals[0]]
    ax.plot(angles, v, "o-", linewidth=1.8, color=clr, label=name)
    ax.fill(angles, v, alpha=0.1, color=clr)
ax.legend(loc="upper right", bbox_to_anchor=(1.4, 1.1), fontsize=8)
ax.set_title("Model Comparison — Radar Chart",
             fontsize=10, fontweight="bold", color=DARK, y=1.12)
save("fig4_radar.png")


# ── Fig 5: Silhouette Score vs k ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 3.8))
ks   = [2, 3, 4, 5, 6, 8]
sils = [0.1529, 0.0815, 0.0800, 0.0637, 0.0634, 0.0385]
ax.plot(ks, sils, "o-", color=RED, linewidth=2, markersize=8,
        markerfacecolor="white", markeredgewidth=2)
ax.scatter([2], [0.1529], zorder=5, s=140, color=RED, marker="*",
           label="Best k=2 (silhouette=0.1529)")
for k, s in zip(ks, sils):
    ax.annotate(f"{s:.4f}", (k, s), textcoords="offset points",
                xytext=(0, 10), ha="center", fontsize=8, color=DARK)
ax.set_xticks(ks); ax.set_xlabel("Number of Clusters (k)", fontsize=9)
ax.set_ylabel("Silhouette Score", fontsize=9)
ax.set_title("KMeans Silhouette Score vs k\n(112,120 images, squared-Euclidean distance)",
             fontsize=10, fontweight="bold", color=DARK, pad=8)
ax.legend(fontsize=8); ax.grid(linestyle="--", alpha=0.4)
ax.spines[["top","right"]].set_visible(False)
save("fig5_silhouette.png")


# ── Fig 6: Cluster Cross-Tab Stacked Bar ─────────────────────────────────────
fig, ax = plt.subplots(figsize=(5.5, 3.8))
clusters = ["Cluster 0", "Cluster 1"]
normal   = [69968, 40721]
pneumo   = [664,   767]
x2 = np.arange(len(clusters))
ax.bar(x2, normal, label="Normal (label=0)",    color=BLUE,  edgecolor="white")
ax.bar(x2, pneumo, bottom=normal, label="Pneumonia (label=1)", color=RED, edgecolor="white")
for i, (n, p) in enumerate(zip(normal, pneumo)):
    ax.text(i, n/2,   f"{n:,}", ha="center", va="center",
            fontsize=9, color="white", fontweight="bold")
    ax.text(i, n+p/2, f"{p:,}", ha="center", va="center",
            fontsize=9, color="white", fontweight="bold")
ax.set_xticks(x2); ax.set_xticklabels(clusters, fontsize=10)
ax.set_ylabel("Image Count", fontsize=9)
ax.set_title("KMeans Cluster vs True Label (k=2)\n"
             "(Labels used for analysis only — not for training)",
             fontsize=10, fontweight="bold", color=DARK, pad=8)
ax.legend(fontsize=8); ax.grid(axis="y", linestyle="--", alpha=0.3)
ax.spines[["top","right"]].set_visible(False)
save("fig6_crosstab.png")


# ── Fig 7: Dashboard Overview Screenshot mock ────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
ax.set_facecolor("#F8F9FA"); ax.axis("off")
# Sidebar
ax.add_patch(plt.Rectangle((0,0), 0.14, 1, transform=ax.transAxes,
             facecolor="#2C3E50", zorder=1))
sidebar_items = ["🏠 Overview","📊 Classification","🔵 Clustering",
                 "🖼️ PCA Visualisation","📁 Dataset","📄 Report"]
for i, item in enumerate(sidebar_items):
    ax.text(0.07, 0.88 - i*0.12, item, transform=ax.transAxes,
            color="white", fontsize=7, ha="center", va="center")
# Header
ax.add_patch(plt.Rectangle((0.15,0.82), 0.84, 0.17, transform=ax.transAxes,
             facecolor="#2E4057", zorder=1))
ax.text(0.57, 0.91, "🫁  Large-Scale Pneumonia Detection from Chest X-Rays",
        transform=ax.transAxes, color="white", fontsize=10,
        fontweight="bold", ha="center")
ax.text(0.57, 0.85, "MMDS Project  |  DenseNet121  +  Apache Spark MLlib  |  112,120 NIH Chest X-Rays",
        transform=ax.transAxes, color="#AEB6BF", fontsize=7.5, ha="center")
# Metric cards
card_data = [("112,120","Total Images"),("1,024","DenseNet121\nFeatures"),
             ("87.3%","Best Accuracy\n(GBT)"),("0.913","Best F1\n(GBT)"),("k=2","Optimal\nClusters")]
for i,(val,lbl) in enumerate(card_data):
    cx = 0.17 + i*0.165; cy = 0.60
    ax.add_patch(mpatches.FancyBboxPatch((cx, cy), 0.14, 0.17,
        transform=ax.transAxes, boxstyle="round,pad=0.01",
        facecolor="white", edgecolor="#D5D8DC", linewidth=0.8))
    ax.text(cx+0.07, cy+0.11, val, transform=ax.transAxes,
            fontsize=11, fontweight="bold", ha="center", color=DARK)
    ax.text(cx+0.07, cy+0.03, lbl, transform=ax.transAxes,
            fontsize=6.5, ha="center", color=GRAY)
# Pipeline boxes
pipe_colors = [BLUE, GREEN, RED, PURPLE]
pipe_labels = ["1️⃣ Feature\nExtraction","2️⃣ Spark\nDataFrame",
               "3️⃣ Classification","4️⃣ Clustering\n+ PCA"]
for i,(lbl,clr) in enumerate(zip(pipe_labels, pipe_colors)):
    px = 0.17 + i*0.21; py = 0.33
    ax.add_patch(mpatches.FancyBboxPatch((px,py), 0.18, 0.22,
        transform=ax.transAxes, boxstyle="round,pad=0.01",
        facecolor=clr, edgecolor="none"))
    ax.text(px+0.09, py+0.11, lbl, transform=ax.transAxes,
            color="white", fontsize=8, ha="center", va="center",
            fontweight="bold")
ax.text(0.57, 0.26, "Class Distribution: 98.7% Normal (110,689)  |  1.3% Pneumonia (1,431)  |  Imbalance ratio: 77:1",
        transform=ax.transAxes, fontsize=8, ha="center", color=GRAY)
ax.set_title("Fig. 7 — Dashboard Overview Page",
             fontsize=9, fontstyle="italic", color=DARK, pad=4)
save("fig7_dashboard_overview.png")


# ── Fig 8: Dashboard Classification Page ─────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
# Left — table
ax = axes[0]; ax.axis("off")
table_data = [
    ["Model","AUC","Accuracy","F1","Precision","Recall"],
    ["Logistic Regression","0.600","69.2%","0.799","0.962","0.692"],
    ["Random Forest",      "0.591","75.9%","0.844","0.960","0.759"],
    ["GBT ★",             "0.574","87.3%","0.913","0.959","0.873"],
]
t = ax.table(cellText=table_data[1:], colLabels=table_data[0],
             cellLoc="center", loc="center")
t.auto_set_font_size(False); t.set_fontsize(9); t.scale(1.3, 1.8)
for j in range(len(table_data[0])):
    t[(0,j)].set_facecolor(DARK); t[(0,j)].set_text_props(color="white", fontweight="bold")
for j in range(len(table_data[0])):
    t[(3,j)].set_facecolor("#FDEDEC"); t[(3,j)].set_text_props(fontweight="bold")
ax.set_title("Classification Results Table", fontsize=10,
             fontweight="bold", color=DARK, pad=8)
# Right — bar
ax2 = axes[1]
metrics2 = ["AUC","Acc","F1","Prec","Rec"]
vals_lr = [0.600, 0.692, 0.799, 0.962, 0.692]
vals_rf = [0.591, 0.759, 0.844, 0.960, 0.759]
vals_gb = [0.574, 0.873, 0.913, 0.959, 0.873]
x3 = np.arange(len(metrics2)); w3 = 0.24
ax2.bar(x3-w3, vals_lr, w3, label="LR",  color=BLUE,  edgecolor="white")
ax2.bar(x3,    vals_rf, w3, label="RF",  color=GREEN, edgecolor="white")
ax2.bar(x3+w3, vals_gb, w3, label="GBT", color=RED,   edgecolor="white")
ax2.set_xticks(x3); ax2.set_xticklabels(metrics2)
ax2.set_ylim(0, 1.1); ax2.legend(fontsize=8)
ax2.set_title("Metric Comparison Bar Chart", fontsize=10,
              fontweight="bold", color=DARK)
ax2.grid(axis="y", linestyle="--", alpha=0.4)
ax2.spines[["top","right"]].set_visible(False)
fig.suptitle("Fig. 8 — Dashboard Classification Results Page",
             fontsize=9, fontstyle="italic", color=DARK)
plt.tight_layout(rect=[0,0,1,0.95])
save("fig8_dashboard_classification.png")


# ── Fig 9: Dashboard Clustering Page ─────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
ax1, ax2 = axes
ax1.plot(ks, sils, "o-", color=RED, lw=2, ms=8, markerfacecolor="white", markeredgewidth=2)
ax1.scatter([2],[0.1529], s=120, color=RED, zorder=5, marker="*")
ax1.set_xticks(ks); ax1.set_xlabel("k"); ax1.set_ylabel("Silhouette")
ax1.set_title("Silhouette Score vs k", fontweight="bold")
ax1.grid(linestyle="--", alpha=0.4); ax1.spines[["top","right"]].set_visible(False)
ax2.bar(clusters, normal, color=BLUE, label="Normal"); 
ax2.bar(clusters, pneumo, bottom=normal, color=RED, label="Pneumonia")
ax2.set_ylabel("Count"); ax2.legend(fontsize=8)
ax2.set_title("Cluster vs True Label (k=2)", fontweight="bold")
ax2.grid(axis="y", linestyle="--", alpha=0.3); ax2.spines[["top","right"]].set_visible(False)
fig.suptitle("Fig. 9 — Dashboard Clustering Results Page",
             fontsize=9, fontstyle="italic", color=DARK)
plt.tight_layout(rect=[0,0,1,0.93])
save("fig9_dashboard_clustering.png")

print("\nAll figures saved to:", FIG_DIR)
