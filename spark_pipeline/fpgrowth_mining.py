"""
Stage 2c — FP-Growth Frequent Pattern Mining on DenseNet121 features.

This is a core MMDS algorithm: mines frequent itemsets and association rules
from discretized DenseNet121 feature vectors WITHOUT using class labels.
Then compares pattern support between Pneumonia and Normal subpopulations
to discover radiographic feature combinations that discriminate the two classes.

Pipeline:
  1. Load features Parquet (already extracted by Stage 1)
  2. Select top-20 most variable features (by std deviation)
  3. Discretize each into 3 bins: LOW / MED / HIGH  -> item strings
  4. Run Spark MLlib FPGrowth on:
       a) Full corpus (all 112,120 images)
       b) Pneumonia subset (1,431 images)
       c) Normal subset (110,689 images)
  5. Compare support of frequent itemsets across subpopulations
     -> itemsets with HIGH support in Pneumonia but LOW in Normal
        are "emerging patterns" for pneumonia detection
  6. Write summary to output/results/fpgrowth/

Usage:
    python spark_pipeline/fpgrowth_mining.py
"""

import os
import sys

from pyspark.ml.fpm import FPGrowth
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, stddev, mean, udf, array, lit, when
)
from pyspark.sql.types import ArrayType, StringType
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import config  # noqa: E402

OUT_DIR = os.path.join(config.RESULTS_DIR, "fpgrowth")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def build_spark():
    config.configure_hadoop()
    return (
        SparkSession.builder
        .appName(config.APP_NAME + "_FPGrowth")
        .master("local[*]")
        .config("spark.driver.memory", "5g")
        .config("spark.driver.maxResultSize", "2g")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )


def select_top_features(df, feature_cols, top_n=10):
    """Return the top_n feature columns ranked by standard deviation.

    High-std features carry the most discriminative information and produce
    more meaningful frequent patterns than near-constant features.
    """
    print(f"[info] computing std deviation for {len(feature_cols)} features ...")
    # Sample 10k rows for speed — enough for a good std estimate
    n = df.count()
    sample = df.sample(fraction=min(1.0, 10000 / n), seed=42).cache()
    stats = sample.select(
        [stddev(c).alias(c) for c in feature_cols]
    ).collect()[0]
    ranked = sorted(feature_cols, key=lambda c: float(stats[c] or 0), reverse=True)
    top = ranked[:top_n]
    print(f"[info] top {top_n} features by std: {top[:5]} ...")
    return top


def discretize_features(df, feature_cols):
    """Discretize each feature into LOW/MED/HIGH using per-feature percentiles.

    Returns a new DataFrame with an 'items' column (array of strings like
    'f42_HIGH', 'f17_LOW') suitable for FPGrowth.
    """
    print("[info] computing percentile thresholds for discretization ...")
    n = df.count()
    sample = df.sample(fraction=min(1.0, 10000 / n), seed=42).cache()
    thresholds = {}
    for c in feature_cols:
        vals = [row[c] for row in sample.select(c).collect()]
        vals.sort()
        n = len(vals)
        p33 = vals[int(n * 0.33)]
        p66 = vals[int(n * 0.66)]
        thresholds[c] = (p33, p66)

    # Build an items array column: each feature -> one item string
    item_exprs = []
    for c in feature_cols:
        p33, p66 = thresholds[c]
        item_exprs.append(
            when(col(c) <= p33, lit(f"{c}_LOW"))
            .when(col(c) <= p66, lit(f"{c}_MED"))
            .otherwise(lit(f"{c}_HIGH"))
        )

    df2 = df.withColumn("items", array(*item_exprs))
    return df2, thresholds


def run_fpgrowth(df_items, min_support, min_confidence, label):
    """Fit FPGrowth on the items column and return (model, frequent_df, rules_df).
    
    Both DataFrames are cached immediately so downstream .count() calls don't
    re-trigger the full FPGrowth computation.
    """
    print(f"[info] running FPGrowth on {label} "
          f"(min_support={min_support}, min_confidence={min_confidence}) ...")
    fp = FPGrowth(
        itemsCol="items",
        minSupport=min_support,
        minConfidence=min_confidence,
    )
    model = fp.fit(df_items)
    freq  = model.freqItemsets.cache()
    rules = model.associationRules.cache()
    # Materialise once — subsequent counts hit the cache
    n_freq  = freq.count()
    n_rules = rules.count()
    print(f"[info] {label}: {n_freq} frequent itemsets, {n_rules} association rules")
    return model, freq, rules, n_freq, n_rules


def save_text(lines, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run(args):
    spark = build_spark()
    spark.sparkContext.setLogLevel("WARN")
    os.makedirs(OUT_DIR, exist_ok=True)

    # ── Load features ────────────────────────────────────────────────────────
    df = spark.read.parquet(config.FEATURES_PATH)
    df = df.filter(col("label").isin(0, 1)).cache()
    total = df.count()
    n_pneumonia = df.filter(col("label") == 1).count()
    n_normal    = df.filter(col("label") == 0).count()
    print(f"[info] total: {total} | Pneumonia: {n_pneumonia} | Normal: {n_normal}")

    feat_cols = config.feature_columns()

    # ── Select top features ───────────────────────────────────────────────────
    top_feats = select_top_features(df, feat_cols, top_n=10)

    # ── Discretize ────────────────────────────────────────────────────────────
    df_items, thresholds = discretize_features(df, top_feats)
    df_items = df_items.select("label", "items").cache()

    pneumonia_df = df_items.filter(col("label") == 1)
    normal_df    = df_items.filter(col("label") == 0)

    # ── FPGrowth — full corpus ────────────────────────────────────────────────
    # min_support 0.05 = pattern must appear in at least 5% of all images
    _, freq_all, rules_all, n_all_freq, n_all_rules = run_fpgrowth(
        df_items, min_support=0.05, min_confidence=0.6, label="full corpus")

    # ── FPGrowth — Pneumonia subset ───────────────────────────────────────────
    # Lower min_support because Pneumonia is only 1.3% of corpus
    _, freq_pneu, rules_pneu, n_pneu_freq, n_pneu_rules = run_fpgrowth(
        pneumonia_df, min_support=0.10, min_confidence=0.6, label="Pneumonia")

    # ── FPGrowth — Normal subset ──────────────────────────────────────────────
    _, freq_norm, rules_norm, n_norm_freq, n_norm_rules = run_fpgrowth(
        normal_df, min_support=0.05, min_confidence=0.6, label="Normal")

    # ── Compare: Pneumonia-specific patterns ─────────────────────────────────
    # Items that are frequent in Pneumonia but NOT in Normal at same threshold
    # (collect as pandas for small result sets)
    # Collect support per itemset for BOTH subsets so we can compute the
    # GROWTH RATE (emerging-pattern strength):  sup_pneu / sup_norm.
    # A pattern frequent in Pneumonia but rare in Normal has a high growth
    # rate and is a genuine "emerging pattern" for pneumonia detection.
    pneu_support = {
        tuple(sorted(r["items"])): float(r["freq"]) / n_pneumonia
        for r in freq_pneu.collect()
    }
    norm_support = {
        tuple(sorted(r["items"])): float(r["freq"]) / n_normal
        for r in freq_norm.collect()
    }

    set_pneu = set(pneu_support)
    set_norm = set(norm_support)
    pneumonia_specific = set_pneu - set_norm
    normal_specific    = set_norm - set_pneu

    # Growth-rate table for every itemset frequent in Pneumonia.
    # Itemsets absent from the Normal list have sup_norm < 0.05, so their
    # true growth rate is even higher than the floor used here.
    NORM_SUP_FLOOR = 0.05
    growth = []
    for items, sp in pneu_support.items():
        sn = norm_support.get(items)
        if sn is None:
            sn_floor = NORM_SUP_FLOOR  # true normal support is below this
            gr = sp / sn_floor           # lower bound on the growth rate
            absent = True
        else:
            gr = sp / sn if sn > 0 else float("inf")
            absent = False
        growth.append((items, sp, sn, gr, absent))
    growth.sort(key=lambda t: t[3], reverse=True)

    # ── Summary file ──────────────────────────────────────────────────────────
    lines = [
        "Pneumonia Detection — FP-Growth Pattern Mining Results",
        "=" * 60,
        f"Total images       : {total:,}",
        f"Pneumonia images   : {n_pneumonia:,}  ({n_pneumonia/total*100:.1f}%)",
        f"Normal images      : {n_normal:,}  ({n_normal/total*100:.1f}%)",
        f"Top features used  : {len(top_feats)} (ranked by std deviation)",
        "",
        "FP-Growth Results",
        "-" * 60,
        f"Full corpus   (min_sup=0.05): {n_all_freq:,} itemsets, "
        f"{n_all_rules:,} rules",
        f"Pneumonia sub (min_sup=0.10): {n_pneu_freq:,} itemsets, "
        f"{n_pneu_rules:,} rules",
        f"Normal sub    (min_sup=0.05): {n_norm_freq:,} itemsets, "
        f"{n_norm_rules:,} rules",
        "",
        "Pattern Analysis",
        "-" * 60,
        f"Pneumonia-exclusive patterns (not in Normal): {len(pneumonia_specific)}",
        f"Normal-exclusive patterns    (not in Pneumonia): {len(normal_specific)}",
        "",
        "Top 15 Emerging Patterns (ranked by Growth Rate = sup_pneu / sup_norm)",
        "  Growth rate > 1.0 means the pattern is proportionally MORE common",
        "  in Pneumonia X-rays than in Normal X-rays.",
        f"  (sup_norm floor = {NORM_SUP_FLOOR} for patterns absent from Normal list)",
        "",
        f"  {'Itemset':<58} {'sup_pneu':>9} {'sup_norm':>9} {'growth':>8}",
        "  " + "-" * 88,
    ]
    for items, sp, sn, gr, absent in growth[:15]:
        sn_str = f"<{NORM_SUP_FLOOR:.2f}" if absent else f"{sn:.4f}"
        lines.append(
            f"  {str(list(items)):<58} {sp:>9.4f} {sn_str:>9} {gr:>7.2f}x"
        )

    lines += [
        "",
        "Top 10 Association Rules from Pneumonia Subset",
        "  (ordered by confidence; lift > 1 means co-occurrence exceeds chance)",
        f"  {'Antecedent':<48} {'Consequent':<20} {'conf':>5} {'lift':>6}",
        "  " + "-" * 85,
    ]
    top_rules = (rules_pneu
                 .orderBy(col("confidence").desc())
                 .limit(10)
                 .collect())
    for r in top_rules:
        ant = str(list(r["antecedent"]))
        con = str(list(r["consequent"]))
        lines.append(
            f"  {ant:<48} {con:<20} {r['confidence']:>5.3f} {r['lift']:>6.3f}")

    lines += ["", "=" * 60]
    summary_path = os.path.join(OUT_DIR, "fpgrowth_summary.txt")
    save_text(lines, summary_path)
    for l in lines:
        print(l)

    # ── Save growth-rate table as CSV for the report / dashboard ─────────────
    import csv
    csv_path = os.path.join(OUT_DIR, "emerging_patterns.csv")
    with open(csv_path, "w", newline="") as cf:
        w = csv.writer(cf)
        w.writerow(["itemset", "support_pneumonia", "support_normal",
                    "growth_rate", "absent_from_normal"])
        for items, sp, sn, gr, absent in growth:
            w.writerow([str(list(items)), f"{sp:.6f}",
                        f"<{NORM_SUP_FLOOR}" if absent else f"{sn:.6f}",
                        f"{gr:.4f}", absent])
    print(f"[info] emerging-patterns CSV written to {csv_path}")
    print(f"\n[done] FP-Growth results written to {OUT_DIR}")

    # Persist full rule sets as Parquet
    rules_all.write.mode("overwrite").parquet(
        os.path.join(OUT_DIR, "rules_full_corpus"))
    rules_pneu.write.mode("overwrite").parquet(
        os.path.join(OUT_DIR, "rules_pneumonia"))
    rules_norm.write.mode("overwrite").parquet(
        os.path.join(OUT_DIR, "rules_normal"))

    spark.stop()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    config.ensure_dirs()
    run(None)
