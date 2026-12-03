"""
Post-hoc evaluation figures: ROC curves + confusion matrices.

Reads the saved prediction Parquets from the classification stage
(LR / RF / GBT / GBT-tuned) and produces:

  output/figures/roc_curves.png          — ROC overlay, all models
  output/figures/confusion_matrices.png  — 2x2 grid of confusion matrices

Uses only pandas / numpy / matplotlib (no Spark, no sklearn) so it runs
in seconds on the 25,596 test rows.

Usage:
    python spark_pipeline/evaluate_curves.py
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import config  # noqa: E402

CLS_DIR = config.CLASSIFICATION_RESULTS_DIR
FIG_DIR = os.path.join(config.BASE_DIR, "output", "figures")
MODELS = [
    ("LogisticRegression", "Logistic Regression"),
    ("RandomForest", "Random Forest"),
    ("GBT", "GBT"),
    ("GBT_tuned", "GBT (tuned)"),
]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_predictions(model_dir):
    """Load one prediction Parquet dir, unpacking the Spark probability
    struct into a plain 'score' column (P of the positive class)."""
    path = os.path.join(CLS_DIR, f"predictions_{model_dir}")
    df = pd.read_parquet(path)
    # Spark VectorUDT -> struct{values: [p0, p1]}; p1 = P(pneumonia)
    df["score"] = df["probability"].apply(
        lambda s: float(s["values"][1]) if s["values"] is not None else np.nan
    )
    df["pred"] = df["prediction"].astype(int)
    df["y"] = df["label"].astype(int)
    return df[["y", "pred", "score"]].dropna()


# ---------------------------------------------------------------------------
# ROC (computed from first principles: sort by score, sweep threshold)
# ---------------------------------------------------------------------------
def roc_curve(y, score):
    """Return (fpr, tpr, auc) for the given labels and scores."""
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    n_pos = (y == 1).sum()
    n_neg = (y == 0).sum()
    order = np.argsort(-score)
    y_sorted = y[order]
    tpr = np.cumsum(y_sorted == 1) / n_pos
    fpr = np.cumsum(y_sorted == 0) / n_neg
    # Prepend origin
    tpr = np.concatenate([[0.0], tpr])
    fpr = np.concatenate([[0.0], fpr])
    auc = np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr)
    return fpr, tpr, float(auc)


def confusion(y, pred):
    """Return a 2x2 array [[TN, FP], [FN, TP]] for labels 0/1."""
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tp = int(((y == 1) & (pred == 1)).sum())
    return np.array([[tn, fp], [fn, tp]])


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    colors = ["#2980B9", "#27AE60", "#E74C3C", "#8E44AD"]

    preds = {}
    aucs = {}
    for i, (mdir, label) in enumerate(MODELS):
        p = os.path.join(CLS_DIR, f"predictions_{mdir}")
        if not os.path.isdir(p):
            print(f"[warn] missing {p}; skipping")
            continue
        df = load_predictions(mdir)
        preds[label] = df
        fpr, tpr, a = roc_curve(df["y"], df["score"])
        aucs[label] = a
        print(f"[info] {label:<20} rows={len(df):,}  AUC={a:.3f}")

    # ── ROC overlay ─────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 6))
    for (mdir, label), c in zip(MODELS, colors):
        if label not in preds:
            continue
        df = preds[label]
        fpr, tpr, a = roc_curve(df["y"], df["score"])
        # The bootstrap AUC may differ a hair from Spark's; use ours
        ax.plot(fpr, tpr, color=c, lw=2,
                label=f"{label} (AUC = {a:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#95A5A6", lw=1, label="Chance")
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title("ROC Curves — Pneumonia Detection (25,596 test images)",
                 fontsize=12)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(alpha=0.3)
    roc_path = os.path.join(FIG_DIR, "roc_curves.png")
    fig.tight_layout()
    fig.savefig(roc_path, dpi=150)
    plt.close(fig)
    print(f"[done] {roc_path}")

    # ── Confusion matrices ───────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    for ax, (mdir, label), c in zip(axes.flat, MODELS, colors):
        if label not in preds:
            ax.axis("off")
            continue
        cm = confusion(preds[label]["y"], preds[label]["pred"])
        im = ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v:,}", ha="center", va="center",
                    color="white" if v > cm.max() / 2 else "black",
                    fontsize=12)
        ax.set_xticks([0, 1], ["Pred Normal", "Pred Pneumonia"])
        ax.set_yticks([0, 1], ["True Normal", "True Pneumonia"])
        ax.set_title(f"{label}", fontsize=11)
        n_pos = cm[1].sum()
        if n_pos:
            rec = cm[1, 1] / n_pos
            ax.set_xlabel(f"Pneumonia recall = {rec:.1%}", fontsize=10)
    fig.suptitle("Confusion Matrices (77:1 class imbalance)", fontsize=13)
    fig.tight_layout()
    cm_path = os.path.join(FIG_DIR, "confusion_matrices.png")
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)
    print(f"[done] {cm_path}")

    # ── Numbers summary ──────────────────────────────────────────────────────
    lines = ["ROC / Confusion Matrix Summary", "=" * 40]
    for (mdir, label) in MODELS:
        if label not in preds:
            continue
        df = preds[label]
        cm = confusion(df["y"], df["pred"])
        lines.append(
            f"{label:<20} AUC={aucs[label]:.3f}  "
            f"TP={cm[1,1]}  FP={cm[0,1]}  FN={cm[1,0]}  TN={cm[0,0]}")
    txt = os.path.join(CLS_DIR, "roc_confusion_summary.txt")
    with open(txt, "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print(f"[done] {txt}")


if __name__ == "__main__":
    main()
