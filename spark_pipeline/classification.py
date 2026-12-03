"""
Stage 2a — Spark MLlib classification (Pneumonia vs Normal).

Loads the DenseNet121 feature Parquet written by Stage 1 into a Spark
DataFrame, assembles the 1024 feature columns into a single vector column,
and trains three Spark MLlib classifiers (Logistic Regression, Random Forest
and Gradient-Boosted Trees). Each model is evaluated with AUC, accuracy,
F1, precision and recall. Predictions and a metrics summary are written to
the output directory.

Usage:
    python spark_pipeline/classification.py \
        --features ./output/features/xray_features.parquet \
        --output   ./output/results/classification
"""

import argparse
import os
import sys

from pyspark.ml import Pipeline
from pyspark.ml.classification import (
    GBTClassifier,
    LogisticRegression,
    RandomForestClassifier,
)
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator,
    MulticlassClassificationEvaluator,
)
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when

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
        SparkSession.builder.appName(config.APP_NAME + "_Classification")
        .master("local[*]")
        .config("spark.driver.memory", "5g")
        .config("spark.driver.maxResultSize", "2g")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )


def load_features(spark, features_path):
    df = spark.read.parquet(features_path)
    # Keep only rows with a valid label.
    df = df.filter(col("label").isin(0, 1))
    print(f"[info] loaded {df.count()} feature rows from {features_path}")
    return df


def make_train_test(df, use_dataset_split, test_fraction, seed):
    """Build a train/test pair.

    If use_dataset_split is True (default) and the Parquet contains a 'split'
    column, we use the dataset's own train folder for training and the test
    folder for evaluation. Otherwise we fall back to a random split.
    """
    has_split = "split" in df.columns
    if use_dataset_split and has_split:
        train = df.filter(col("split") == "train")
        test = df.filter(col("split") == "test")
        if train.count() > 0 and test.count() > 0:
            # The val folder is merged into the training data to add volume.
            extra = df.filter(col("split") == "val")
            if extra.count() > 0:
                train = train.union(extra)
            print("[info] using dataset-provided split (train+val -> test)")
            return train, test
        print("[warn] dataset split requested but 'train'/'test' empty; using random split")

    print(f"[info] random split (test fraction={test_fraction})")
    return df.randomSplit([1 - test_fraction, test_fraction], seed=seed)


def add_class_weights(df, label_col="label", weight_col="classWeight"):
    """Add an inverse-frequency class weight column to handle imbalance.

    weight(class) = total / (num_classes * count(class)). This up-weights the
    rare Pneumonia class so the classifiers do not collapse to the majority
    'no pneumonia' class. Pneumonia is ~1-2% of the NIH corpus, so weighting
    matters a great deal here.
    """
    counts = df.groupBy(label_col).count().collect()
    total = sum(r["count"] for r in counts)
    n_classes = len(counts)
    weight_map = {r[label_col]: total / (n_classes * r["count"]) for r in counts}
    print(f"[info] class weight map: {weight_map}")

    expr = None
    for lbl, w in weight_map.items():
        if expr is None:
            expr = when(col(label_col) == lbl, float(w))
        else:
            expr = expr.when(col(label_col) == lbl, float(w))
    return df.withColumn(weight_col, expr.otherwise(1.0))


def evaluate_predictions(predictions, label_col="label"):
    """Return a dict of evaluation metrics for binary predictions."""
    metrics = {}

    # AUC uses raw probability/score columns produced by the classifiers.
    for prob_col in ["probability", "rawPrediction"]:
        if prob_col in predictions.columns:
            auc = (
                BinaryClassificationEvaluator(labelCol=label_col, rawPredictionCol=prob_col)
                .evaluate(predictions)
            )
            metrics["auc"] = float(auc)
            break

    for metric_name in ["accuracy", "f1", "weightedPrecision", "weightedRecall"]:
        metrics[metric_name] = float(
            MulticlassClassificationEvaluator(labelCol=label_col, metricName=metric_name)
            .evaluate(predictions)
        )
    return metrics


def train_and_evaluate(model_name, classifier, train, test):
    """Fit one classifier inside a Pipeline and return predictions + metrics."""
    assembler = VectorAssembler(inputCols=config.feature_columns(), outputCol="features")
    pipeline = Pipeline(stages=[assembler, classifier])

    print(f"\n[info] training {model_name} ...")
    model = pipeline.fit(train)
    predictions = model.transform(test)

    metrics = evaluate_predictions(predictions)
    metrics["model"] = model_name
    return predictions, metrics


def save_metrics(all_metrics, output_dir):
    """Write a simple human-readable metrics summary to a text file."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "metrics_summary.txt")
    lines = ["Pneumonia Detection — Classification Results", "=" * 50]
    header = f"{'Model':<22} {'AUC':>6} {'Acc':>6} {'F1':>6} {'Prec':>6} {'Rec':>6}"
    lines.append(header)
    lines.append("-" * 50)
    for m in sorted(all_metrics, key=lambda x: x.get("auc", 0), reverse=True):
        lines.append(
            f"{m['model']:<22} "
            f"{m.get('auc', float('nan')):>6.3f} "
            f"{m['accuracy']:>6.3f} "
            f"{m['f1']:>6.3f} "
            f"{m['weightedPrecision']:>6.3f} "
            f"{m['weightedRecall']:>6.3f}"
        )
    lines.append("=" * 50)
    with open(path, "w") as fh:
        fh.write("\n".join(lines))
    print("\n" + "\n".join(lines))
    print(f"[done] metrics summary written to {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run(args):
    spark = build_spark()
    spark.sparkContext.setLogLevel("WARN")

    df = load_features(spark, args.features)
    if config.USE_CLASS_WEIGHTS:
        df = add_class_weights(df)
    train, test = make_train_test(
        df, args.use_dataset_split, args.test_fraction, config.RANDOM_SEED
    )
    print(f"[info] train rows: {train.count()} | test rows: {test.count()}")
    print("[info] train label counts:")
    train.groupBy("label").count().orderBy("label").show()

    # Define the classifiers to compare. maxIter values are conservative so the
    # job finishes quickly on a laptop while still being representative. The
    # weightCol is set so the severe class imbalance (Pneumonia ~1-2%) is
    # handled via the classWeight column added above.
    wc = "classWeight" if config.USE_CLASS_WEIGHTS else None
    classifiers = [
        ("LogisticRegression", LogisticRegression(featuresCol="features", labelCol="label",
                                                   weightCol=wc, maxIter=100)),
        ("RandomForest", RandomForestClassifier(featuresCol="features", labelCol="label",
                                                 weightCol=wc, numTrees=100, seed=config.RANDOM_SEED)),
        ("GBT", GBTClassifier(featuresCol="features", labelCol="label",
                              weightCol=wc, maxIter=50, seed=config.RANDOM_SEED)),
    ]

    all_metrics = []
    best_model_name = None
    best_auc = -1.0
    best_predictions = None

    for name, clf in classifiers:
        try:
            predictions, metrics = train_and_evaluate(name, clf, train, test)
        except Exception as exc:  # pragma: no cover - keep going if one model fails
            print(f"[error] {name} failed: {exc}")
            continue

        all_metrics.append(metrics)
        # Persist this model's predictions.
        pred_dir = os.path.join(args.output, f"predictions_{name}")
        predictions.select("filename", "split", "label", "prediction", "probability").write \
            .mode("overwrite").parquet(pred_dir)

        if metrics.get("auc", 0) > best_auc:
            best_auc = metrics["auc"]
            best_model_name = name
            best_predictions = predictions

    save_metrics(all_metrics, args.output)
    if best_model_name:
        print(f"[info] best model: {best_model_name} (AUC={best_auc:.3f})")

    # ── CrossValidator hyperparameter tuning on GBT ─────────────────────────
    # Rubric item: "parameter tuning". Grid over maxIter and maxDepth,
    # 2-fold CV, evaluated by AUC on the training split. The winning
    # configuration is then re-evaluated on the hold-out test set and
    # compared against the untuned baseline GBT.
    try:
        print("\n[info] === CrossValidator tuning (GBT) ===")
        gbt = GBTClassifier(featuresCol="features", labelCol="label",
                            weightCol=wc, seed=config.RANDOM_SEED)
        assembler = VectorAssembler(inputCols=config.feature_columns(),
                                    outputCol="features")
        tuning_pipeline = Pipeline(stages=[assembler, gbt])

        param_grid = (ParamGridBuilder()
                      .addGrid(gbt.maxIter, [20, 50])
                      .addGrid(gbt.maxDepth, [3, 5])
                      .build())
        print(f"[info] grid size: {len(param_grid)} configurations x 2 folds")

        cv = CrossValidator(
            estimator=tuning_pipeline,
            estimatorParamMaps=param_grid,
            evaluator=BinaryClassificationEvaluator(
                labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC"),
            numFolds=2,
            seed=config.RANDOM_SEED,
        )
        cv_model = cv.fit(train)

        best_params = {k.name: v for k, v in cv_model.bestModel.stages[-1].extractParamMap().items()
                       if k.name in ("maxIter", "maxDepth", "stepSize")}
        print(f"[info] best GBT params: {best_params}")

        tuned_predictions = cv_model.transform(test)
        tuned_metrics = evaluate_predictions(tuned_predictions)
        tuned_metrics["model"] = "GBT (tuned)"

        # Compare against the baseline GBT run from the loop above.
        baseline_gbt = next((m for m in all_metrics if m["model"] == "GBT"), None)
        print(f"[info] baseline GBT : AUC={baseline_gbt.get('auc', float('nan')):.3f}  "
              f"F1={baseline_gbt.get('f1', float('nan')):.3f}")
        print(f"[info] tuned GBT    : AUC={tuned_metrics['auc']:.3f}  "
              f"F1={tuned_metrics['f1']:.3f}")

        all_metrics.append(tuned_metrics)
        save_metrics(all_metrics, args.output)

        # Persist tuned predictions and the best-parameter record.
        pred_dir = os.path.join(args.output, "predictions_GBT_tuned")
        tuned_predictions.select(
            "filename", "split", "label", "prediction", "probability").write \
            .mode("overwrite").parquet(pred_dir)

        with open(os.path.join(args.output, "tuning_summary.txt"), "w") as fh:
            fh.write("CrossValidator Hyperparameter Tuning — GBT\n")
            fh.write("=" * 50 + "\n")
            fh.write("Grid: maxIter in {20, 50}, maxDepth in {3, 5}\n")
            fh.write("Folds: 2 (evaluator: areaUnderROC on training split)\n\n")
            fh.write(f"Best parameters: {best_params}\n\n")
            if baseline_gbt:
                fh.write(f"{'Model':<16} {'AUC':>6} {'Acc':>6} {'F1':>6}\n")
                fh.write("-" * 40 + "\n")
                fh.write(f"{'GBT (baseline)':<16} {baseline_gbt.get('auc', float('nan')):>6.3f} "
                         f"{baseline_gbt.get('accuracy', 0):>6.3f} "
                         f"{baseline_gbt.get('f1', 0):>6.3f}\n")
            fh.write(f"{'GBT (tuned)':<16} {tuned_metrics['auc']:>6.3f} "
                     f"{tuned_metrics['accuracy']:>6.3f} "
                     f"{tuned_metrics['f1']:>6.3f}\n")
        print(f"[done] tuning summary written to "
              f"{os.path.join(args.output, 'tuning_summary.txt')}")
    except Exception as exc:
        print(f"[error] CrossValidator tuning failed: {exc}")

    spark.stop()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Spark MLlib pneumonia classification.")
    p.add_argument("--features", default=config.FEATURES_PATH,
                   help="Input Parquet produced by feature extraction.")
    p.add_argument("--output", default=config.CLASSIFICATION_RESULTS_DIR,
                   help="Directory for classification results.")
    p.add_argument("--test-fraction", type=float, default=config.TEST_FRACTION,
                   help="Test fraction used when --no-dataset-split is set.")
    p.add_argument("--no-dataset-split", dest="use_dataset_split", action="store_false",
                   help="Ignore the dataset 'split' column and use a random split instead.")
    return p.parse_args()


if __name__ == "__main__":
    config.ensure_dirs()
    run(parse_args())
