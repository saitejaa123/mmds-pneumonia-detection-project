"""
Stage 2b — Spark MLlib clustering (unsupervised grouping of X-rays).

Loads the DenseNet121 feature Parquet into a Spark DataFrame, scales the
1024-dimensional vectors and runs KMeans for several candidate values of k,
selecting the best by silhouette score. Clustering here is *unsupervised* —
the true Pneumonia/Normal labels are deliberately NOT used for training; they
are only joined back afterwards (analysis-only) to see how the discovered
clusters align with the known classes. A 2-D PCA projection is also produced
for later visualisation.

Usage:
    python spark_pipeline/clustering.py \
        --features ./output/features/xray_features.parquet \
        --output   ./output/results/clustering
"""

import argparse
import os
import sys

from pyspark.ml import Pipeline
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import PCA, StandardScaler, VectorAssembler
from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from pyspark.ml.functions import vector_to_array

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import config  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def build_spark():
    config.configure_hadoop()
    return (
        SparkSession.builder.appName(config.APP_NAME + "_Clustering")
        .master("local[*]")
        .config("spark.driver.memory", "5g")
        .config("spark.driver.maxResultSize", "2g")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )


def load_features(spark, features_path):
    df = spark.read.parquet(features_path)
    print(f"[info] loaded {df.count()} feature rows from {features_path}")
    return df


def build_preprocessing_pipeline():
    """Assembler -> StandardScaler. KMeans is distance-based so scaling matters."""
    assembler = VectorAssembler(inputCols=config.feature_columns(), outputCol="rawFeatures")
    scaler = StandardScaler(
        inputCol="rawFeatures", outputCol="features", withMean=True, withStd=True
    )
    return assembler, scaler


def evaluate_kmeans(scaled_df, k):
    """Fit KMeans for a single k and return (model, predictions, silhouette)."""
    kmeans = KMeans(
        featuresCol="features",
        predictionCol="prediction",
        k=k,
        maxIter=config.KMEANS_MAX_ITER,
        seed=config.KMEANS_SEED,
    )
    model = kmeans.fit(scaled_df)
    predictions = model.transform(scaled_df)
    silhouette = ClusteringEvaluator(featuresCol="features", predictionCol="prediction",
                                      metricName="silhouette", distanceMeasure="squaredEuclidean") \
        .evaluate(predictions)
    return model, predictions, float(silhouette)


def run(args):
    spark = build_spark()
    spark.sparkContext.setLogLevel("WARN")

    df = load_features(spark, args.features)

    assembler, scaler = build_preprocessing_pipeline()
    preprocess = Pipeline(stages=[assembler, scaler]).fit(df)
    # Keep only the columns the modelling stages need. Dropping the 1024 scalar
    # columns and the intermediate 'rawFeatures' vector cuts the cached dataset
    # from ~2.7 GB to ~1 GB so repeated KMeans runs + PCA fit in memory.
    scaled_df = preprocess.transform(df).select(
        "filename", "split", "label", "features"
    ).cache()

    # ----- Search over candidate k values ---------------------------------
    print("[info] evaluating KMeans for candidate k values...")
    results = []
    best_k, best_silhouette, best_predictions = None, -1.0, None
    for k in config.KMEANS_CANDIDATES:
        try:
            _, preds, sil = evaluate_kmeans(scaled_df, k)
        except Exception as exc:  # pragma: no cover
            print(f"[warn] k={k} failed: {exc}")
            continue
        results.append((k, sil))
        print(f"  k={k:<2}  silhouette={sil:.4f}")
        if sil > best_silhouette:
            best_silhouette = sil
            best_k = k
            best_predictions = preds

    # ----- Report best model ---------------------------------------------
    print("\n[info] silhouette summary:")
    print(f"  best k = {best_k}  (silhouette = {best_silhouette:.4f})")

    if best_predictions is None:
        print("[error] no KMeans run succeeded; aborting.")
        spark.stop()
        return

    # ----- Analysis-only: compare clusters with true labels ---------------
    # Clustering never used the label; this cross-tab is purely diagnostic.
    print("\n[info] cluster vs true-label cross-tabulation (analysis only):")
    best_predictions.groupBy("prediction", "label").count().orderBy("prediction", "label").show(50)

    # ----- PCA to 2-D for visualisation ----------------------------------
    pca = PCA(k=config.PCA_COMPONENTS, inputCol="features", outputCol="pca_features")
    pca_model = pca.fit(scaled_df)
    # Transform best_predictions (it carries the KMeans 'prediction' cluster
    # column) so the projection can be coloured by cluster alongside the label.
    pca_df = pca_model.transform(best_predictions)
    explained = pca_model.explainedVariance.toArray()
    print(f"[info] PCA explained variance ({config.PCA_COMPONENTS} components): "
          f"{[round(float(v), 4) for v in explained]}")

    # Pull the 2-D vector into scalar columns so the plotter can read the
    # parquet with plain pandas (no Spark VectorUDT parsing needed). Using
    # vector_to_array + element access avoids a Python UDF, which trips over
    # the pandas 3.0 / Arrow path on this PySpark build.
    pca_df = pca_df.withColumn("pca_arr", vector_to_array("pca_features")) \
        .withColumn("pca_x", col("pca_arr")[0].cast("double")) \
        .withColumn("pca_y", col("pca_arr")[1].cast("double"))

    # ----- Persist results -----------------------------------------------
    os.makedirs(args.output, exist_ok=True)

    # Silhouette summary file.
    with open(os.path.join(args.output, "clustering_summary.txt"), "w") as fh:
        fh.write("Pneumonia Detection — KMeans Clustering Results\n")
        fh.write("=" * 48 + "\n")
        fh.write(f"{'k':>4} {'silhouette':>12}\n")
        fh.write("-" * 18 + "\n")
        for k, sil in sorted(results):
            fh.write(f"{k:>4} {sil:>12.4f}\n")
        fh.write("=" * 18 + "\n")
        fh.write(f"best k = {best_k} (silhouette = {best_silhouette:.4f})\n")

    # Cluster assignments (with true labels for analysis).
    best_predictions.select("filename", "split", "label", "prediction") \
        .write.mode("overwrite").parquet(os.path.join(args.output, "cluster_assignments"))

    # PCA projection with cluster + label for plotting.
    pca_df.select("filename", "split", "label", "prediction", "pca_x", "pca_y") \
        .write.mode("overwrite").parquet(os.path.join(args.output, "pca_projection"))

    print(f"[done] clustering results written to {args.output}")
    spark.stop()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Spark MLlib KMeans clustering of X-ray features.")
    p.add_argument("--features", default=config.FEATURES_PATH,
                   help="Input Parquet produced by feature extraction.")
    p.add_argument("--output", default=config.CLUSTERING_RESULTS_DIR,
                   help="Directory for clustering results.")
    return p.parse_args()


if __name__ == "__main__":
    config.ensure_dirs()
    run(parse_args())
