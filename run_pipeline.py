"""
Orchestrator — run the full pneumonia-detection pipeline end to end.

Stages, in order:
  1. feature_extraction/extract_features.py  (DenseNet121 -> Parquet features)
  2. spark_pipeline/classification.py        (MLlib: Pneumonia vs Normal)
  3. spark_pipeline/clustering.py            (MLlib: KMeans + PCA)
  4. spark_pipeline/visualize.py              (PCA cluster scatter plot)

Each stage runs in its own process so the Spark sessions are isolated.

Usage:
    python run_pipeline.py --limit 2000      # quick end-to-end smoke test
    python run_pipeline.py                    # full 112,120-image corpus
    python run_pipeline.py --skip-extract     # reuse already-extracted features
    python run_pipeline.py --no-visualize     # skip the matplotlib plot
"""

import argparse
import os
import subprocess
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import config  # noqa: E402


def run_stage(cmd):
    print(f"\n{'=' * 72}\n[run] {' '.join(cmd)}\n{'=' * 72}")
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)


def parse_args():
    p = argparse.ArgumentParser(description="Run the full pneumonia-detection pipeline.")
    p.add_argument("--limit", type=int, default=config.MAX_IMAGES,
                   help="Cap images processed during extraction (None = all).")
    p.add_argument("--fresh", action="store_true",
                   help="Re-extract from scratch (clear existing feature parts).")
    p.add_argument("--skip-extract", action="store_true",
                   help="Skip feature extraction (reuse existing Parquet features).")
    p.add_argument("--skip-classify", action="store_true", help="Skip classification stage.")
    p.add_argument("--skip-cluster", action="store_true", help="Skip clustering stage.")
    p.add_argument("--no-visualize", action="store_true", help="Skip the plot stage.")
    return p.parse_args()


def main():
    args = parse_args()
    py = sys.executable
    feats = config.FEATURES_PATH

    # Stage 1 — feature extraction
    if args.skip_extract:
        print(f"[info] skipping extraction; using existing features at {feats}")
        if not os.path.isdir(feats):
            sys.exit(f"[error] no features found at {feats}; run extraction first.")
    else:
        cmd = [py, os.path.join("feature_extraction", "extract_features.py")]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        if args.fresh:
            cmd += ["--fresh"]
        run_stage(cmd)

    # Stage 2 — classification
    if not args.skip_classify:
        run_stage([
            py, os.path.join("spark_pipeline", "classification.py"),
            "--features", feats,
            "--output", config.CLASSIFICATION_RESULTS_DIR,
        ])

    # Stage 3 — clustering
    if not args.skip_cluster:
        run_stage([
            py, os.path.join("spark_pipeline", "clustering.py"),
            "--features", feats,
            "--output", config.CLUSTERING_RESULTS_DIR,
        ])

    # Stage 4 — visualization (optional; needs matplotlib)
    if not args.no_visualize:
        try:
            run_stage([py, os.path.join("spark_pipeline", "visualize.py"),
                       "--input", config.CLUSTERING_RESULTS_DIR])
        except subprocess.CalledProcessError as exc:
            print(f"[warn] visualization failed (is matplotlib installed?): {exc}")

    print("\n[done] pipeline complete")
    print(f"  features:      {feats}")
    print(f"  classification: {config.CLASSIFICATION_RESULTS_DIR}")
    print(f"  clustering:    {config.CLUSTERING_RESULTS_DIR}")


if __name__ == "__main__":
    main()
