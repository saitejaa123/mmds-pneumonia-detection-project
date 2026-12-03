"""
Stage 4 — visualize KMeans clusters on the 2-D PCA projection.

Reads the parquet written by clustering.py (clustering_results/pca_projection/,
columns: filename, split, label, prediction, pca_x, pca_y) and writes a scatter
plot PNG. Points are coloured by cluster (KMeans prediction) and the marker
shape shows the true label (o = Normal, X = Pneumonia) so you can see how the
unsupervised clusters align with the Pneumonia/Normal classes.

Usage:
    python spark_pipeline/visualize.py --input ./output/results/clustering

Needs matplotlib (pip install matplotlib). No Spark required.
"""

import argparse
import glob
import os
import sys

import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import config  # noqa: E402


def load_pca(clustering_dir):
    pca_dir = os.path.join(clustering_dir, "pca_projection")
    files = glob.glob(os.path.join(pca_dir, "*.parquet"))
    if not files:
        raise SystemExit(
            f"No parquet found in {pca_dir}. Run the clustering stage first."
        )
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    if "pca_x" not in df.columns or "pca_y" not in df.columns:
        raise SystemExit(
            "Expected columns 'pca_x'/'pca_y' not found. Re-run clustering.py "
            "(it now writes scalar PCA components)."
        )
    return df.dropna(subset=["pca_x", "pca_y"])


def plot(df, out_path):
    import matplotlib
    matplotlib.use("Agg")  # headless backend -> no display needed
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(9, 7))
    cmap = plt.get_cmap("tab10")
    clusters = sorted(df["prediction"].unique())

    for ci, c in enumerate(clusters):
        color = cmap(ci % 10)
        sub = df[df["prediction"] == c]
        normal = sub[sub["label"] == 0]
        pneumo = sub[sub["label"] == 1]
        ax.scatter(normal["pca_x"], normal["pca_y"], c=[color], marker="o",
                   s=8, alpha=0.4, label=f"cluster {c}")
        ax.scatter(pneumo["pca_x"], pneumo["pca_y"], c=[color], marker="X",
                   s=18, alpha=0.9)

    # Marker-shape legend entries (true label), separate from cluster colours.
    marker_handles = [
        Line2D([0], [0], marker="o", color="gray", linestyle="", markersize=7,
               label="Normal (label 0)"),
        Line2D([0], [0], marker="X", color="gray", linestyle="", markersize=7,
               label="Pneumonia (label 1)"),
    ]
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles=handles + marker_handles, fontsize=8,
              title=f"k={len(clusters)} clusters",
              loc="best", markerscale=2)

    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    ax.set_title("KMeans clusters on PCA-projected DenseNet121 features")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args():
    p = argparse.ArgumentParser(description="Plot KMeans clusters on the PCA projection.")
    p.add_argument("--input", default=config.CLUSTERING_RESULTS_DIR,
                   help="Clustering results directory (contains pca_projection/).")
    p.add_argument("--output", default=None,
                   help="Output PNG path (default: <input>/clusters_pca.png).")
    return p.parse_args()


def main():
    args = parse_args()
    out_path = args.output or os.path.join(args.input, "clusters_pca.png")
    df = load_pca(args.input)
    print(f"[info] plotting {len(df)} points across "
          f"{df['prediction'].nunique()} clusters")
    plot(df, out_path)
    print(f"[done] wrote {out_path}")


if __name__ == "__main__":
    main()
