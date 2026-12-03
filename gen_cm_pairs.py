import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os

def load_cm(mdir):
    df = pd.read_parquet(f"output/results/classification/predictions_{mdir}")
    y = df["label"].astype(int).values
    p = df["prediction"].astype(int).values
    tn = int(((y==0)&(p==0)).sum())
    fp = int(((y==0)&(p==1)).sum())
    fn = int(((y==1)&(p==0)).sum())
    tp = int(((y==1)&(p==1)).sum())
    return np.array([[tn, fp], [fn, tp]])

def draw_cm(ax, mat, title, color):
    ax.imshow(mat, cmap="Blues", vmin=0, vmax=mat.max()*1.4)
    cell_labels = [["TN","FP"],["FN","TP"]]
    for (i,j), v in np.ndenumerate(mat):
        lbl = cell_labels[i][j]
        ax.text(j, i, f"{lbl}\n{v:,}", ha="center", va="center",
                fontsize=11, fontweight="bold",
                color="white" if v > mat.max()*0.55 else "#1a1a2e")
    n_pos  = mat[1].sum()
    rec    = mat[1,1]/n_pos if n_pos else 0
    prec_d = mat[1,1]+mat[0,1]
    prec   = mat[1,1]/prec_d if prec_d else 0
    ax.set_xticks([0,1])
    ax.set_xticklabels(["Pred Normal","Pred Pneumonia"], fontsize=9)
    ax.set_yticks([0,1])
    ax.set_yticklabels(["Act Normal","Act Pneumonia"], fontsize=9)
    ax.set_title(f"{title}\nRecall={rec:.1%}  Prec={prec:.1%}",
                 fontsize=10, fontweight="bold", color=color, pad=6)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)

pairs = [
    [("LogisticRegression","Logistic Regression","#2980B9"),
     ("RandomForest","Random Forest","#27AE60")],
    [("GBT","GBT Baseline (depth=5)","#E74C3C"),
     ("GBT_tuned","GBT Tuned (depth=3)","#8E44AD")],
]
outnames = ["cm_pair1.png","cm_pair2.png"]

for pair, fname in zip(pairs, outnames):
    (m1,t1,c1),(m2,t2,c2) = pair
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    draw_cm(axes[0], load_cm(m1), t1, c1)
    draw_cm(axes[1], load_cm(m2), t2, c2)
    fig.tight_layout(pad=1.2)
    fig.savefig(f"report/{fname}", dpi=150, bbox_inches="tight")
    fig.savefig(f"output/figures/{fname}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {fname}")
