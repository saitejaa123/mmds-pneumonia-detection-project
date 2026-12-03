"""
Central configuration for the Pneumonia Detection pipeline (NIH ChestX-ray14).

Defines dataset paths, model parameters, and output locations used by both
the DenseNet121 feature-extraction stage and the Spark MLlib modelling stage.
"""

import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Root of the raw NIH ChestX-ray14 dataset files. The NIH/Kaggle download
# places the manifest CSVs and split files directly in the project root, so
# DATA_DIR points at BASE_DIR by default. Point it elsewhere with --data-dir.
DATA_DIR = BASE_DIR

# Folder holding the 12 images_XXX.tar.gz archives (and, after extraction,
# the extracted PNG files that the feature extractor scans).
IMAGES_DIR = os.path.join(BASE_DIR, "images")

# Where the extracted DenseNet121 features are written. This is a DIRECTORY of
# Parquet part files (one per image archive), which Spark reads as a single
# table. Writing one part per archive lets extraction run incrementally:
# extract an archive -> extract features -> delete the PNGs -> next archive,
# so only one archive's worth of PNGs (~4 GB) is on disk at a time.
FEATURES_DIR = os.path.join(BASE_DIR, "output", "features")
FEATURES_PATH = os.path.join(FEATURES_DIR, "xray_features")

# Where Spark job results (metrics, predictions) are written.
RESULTS_DIR = os.path.join(BASE_DIR, "output", "results")
CLASSIFICATION_RESULTS_DIR = os.path.join(RESULTS_DIR, "classification")
CLUSTERING_RESULTS_DIR = os.path.join(RESULTS_DIR, "clustering")

# ---------------------------------------------------------------------------
# NIH ChestX-ray14 manifest / split files
# ---------------------------------------------------------------------------
# The 2020 re-release names the manifest "Data_Entry_2017_v2020.csv"; the
# original 2017 release used "Data_Entry_2017.csv". We try the primary name
# first and fall back to the alternatives so the pipeline works with either.
DATA_ENTRY_CSV = "Data_Entry_2017_v2020.csv"
DATA_ENTRY_CSV_FALLBACKS = ["Data_Entry_2017.csv"]

# Kaggle's split files use underscores (train_val_list.txt); the NIH release
# used hyphens (train-val-list.txt). Both are handled via fallbacks.
TRAIN_VAL_LIST = "train_val_list.txt"
TRAIN_VAL_LIST_FALLBACKS = ["train-val-list.txt"]

TEST_LIST = "test_list.txt"
TEST_LIST_FALLBACKS = ["test_list.txt"]

# The 14 thoracic disease tags. Pneumonia is the target; "No Finding" is the
# clean normal class. Finding Labels in the CSV are pipe-separated, e.g.
# "Pneumonia|Infiltration" or "No Finding".
PNEUMONIA_LABEL = "Pneumonia"
NORMAL_LABEL = "No Finding"

# Label strategy for building the binary Pneumonia task:
#   "presence"  -> use ALL images; label = 1 if "Pneumonia" in Finding Labels
#                  else 0. Gives the full 112,120-image corpus (>= 70,000).
#                  Class 0 (negative) is "no pneumonia" — predominantly the
#                  ~60k "No Finding" images plus other non-pneumonia findings.
#   "clean"     -> only "No Finding" (Normal) vs images containing "Pneumonia".
#                  A purer Pneumonia-vs-Normal task but smaller (~61k images).
LABEL_STRATEGY = "presence"

# ---------------------------------------------------------------------------
# DenseNet121 feature extraction
# ---------------------------------------------------------------------------
# ImageNet statistics used to normalise inputs for the pretrained backbone.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# DenseNet121 expects 224x224 inputs.
IMAGE_SIZE = 224
RESIZE_SIZE = 256          # Resize shorter side before centre crop.

# Number of features produced by DenseNet121's pooling layer.
FEATURE_DIM = 1024

# Number of images processed per GPU/CPU batch during extraction. 32 is a
# safe default for a 4 GB GPU (DenseNet121 forward in eval/no_grad mode);
# bump to 64 if you have more VRAM.
EXTRACTION_BATCH_SIZE = 32

# Rows accumulated before flushing a row-group to the Parquet writer. Keeps
# memory low when processing the full 112k-image corpus.
EXTRACTION_FLUSH_SIZE = 10000

# Optional cap on the number of images processed (None = all). Useful for a
# quick smoke test on a subset before running the full corpus.
MAX_IMAGES = None

# Use CUDA when available; feature extraction is far faster on GPU. Set the
# FORCE_CPU environment variable to force CPU execution.
DEVICE = "cpu" if os.environ.get("FORCE_CPU") is not None else "cuda"

# ---------------------------------------------------------------------------
# Spark
# ---------------------------------------------------------------------------
APP_NAME = "PneumoniaDetection_MLlib"

# Spark on Windows requires winutils.exe + hadoop.dll and HADOOP_HOME. We keep
# a portable local hadoop/ dir (bin/winutils.exe, bin/hadoop.dll) so the project
# is self-contained. configure_hadoop() wires the env before Spark starts.
HADOOP_HOME = os.path.join(BASE_DIR, "hadoop")


def configure_hadoop():
    """Set HADOOP_HOME / PATH for the Spark JVM if the local winutils.exe exists.

    No-op on non-Windows or if the binaries are absent (Spark will still run,
    but local-file ops may fail on Windows without winutils).
    """
    bin_dir = os.path.join(HADOOP_HOME, "bin")
    if os.path.isfile(os.path.join(bin_dir, "winutils.exe")):
        os.environ["HADOOP_HOME"] = HADOOP_HOME
        os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")

# Feature columns produced by the extraction stage (f0 .. f1023).


def feature_columns():
    """Return the list of feature column names written by the extractor."""
    return [f"f{i}" for i in range(FEATURE_DIM)]


# Classification label mapping (string -> index).
LABEL_MAP = {"NORMAL": 0, "PNEUMONIA": 1}
LABEL_NAMES = ["NORMAL", "PNEUMONIA"]

# Whether to apply inverse-frequency class weighting in the Spark
# classifiers. The NIH corpus is heavily imbalanced (Pneumonia ~1-2%), so this
# is strongly recommended.
USE_CLASS_WEIGHTS = True

# Random seed for reproducible train/test splits and model training.
RANDOM_SEED = 42

# Fraction of the data used for the Spark classification hold-out test set
# (only used when the official NIH split is ignored).
TEST_FRACTION = 0.2

# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------
# Candidate values of k evaluated by silhouette score.
KMEANS_CANDIDATES = [2, 3, 4, 5, 6, 8]
KMEANS_MAX_ITER = 50
KMEANS_SEED = 42

# Number of principal components kept when saving a PCA-reduced view of the
# features (handy for plotting the clusters later).
PCA_COMPONENTS = 2


def ensure_dirs():
    """Create every output directory used by the pipeline if missing."""
    for d in (
        FEATURES_DIR,
        RESULTS_DIR,
        CLASSIFICATION_RESULTS_DIR,
        CLUSTERING_RESULTS_DIR,
    ):
        os.makedirs(d, exist_ok=True)


if __name__ == "__main__":
    ensure_dirs()
    print(f"Base directory : {BASE_DIR}")
    print(f"Data directory : {DATA_DIR}")
    print(f"Features path  : {FEATURES_PATH}")
    print(f"Device         : {DEVICE}")
    print(f"Feature dim    : {FEATURE_DIM}")
    print(f"Label strategy : {LABEL_STRATEGY}")
