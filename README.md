# Pneumonia Detection from Chest X-Rays using Apache Spark

A large-scale machine-learning pipeline that detects **Pneumonia** from chest
X-ray images. Deep-learning features are first extracted from **112,120** X-rays
with a pretrained **DenseNet121** backbone, then **Apache Spark** (DataFrames +
MLlib) performs both **classification** (Pneumonia vs Normal) and **clustering**
(unsupervised grouping of similar X-rays).

```
                         ┌──────────────────────┐
   NIH ChestX-ray14 ─────►│  DenseNet121 feature │──► Parquet features ──►┌─────────────────┐
   112,120 X-rays (PNG)   │  extraction (PyTorch)│                        │  Spark DataFrame │
   Data_Entry_2017.csv     │  (1024-dim vectors)  │                        └────────┬────────┘
   images_001..012/        └──────────────────────┘                                  │
                                          (chunked Parquet writer)                 │
                                              ┌─────────────────────────────────────┼─────────────┐
                                              ▼                                     ▼             ▼
                                     Classification                       Clustering    PCA + report
                                  (LogisticRegression,                   (KMeans,      (silhouette,
                                   RandomForest, GBT,                     silhouette)   2-D projection)
                                   class weighting for imbalance)
```

---

## 1. Recommended dataset

You need **> 70,000 images**. The Kermany pneumonia dataset (5,863 images) is
far too small. The project therefore targets the canonical hospital-scale
benchmark that CheXNet (DenseNet121) was built on:

**NIH ChestX-ray14** — Wang et al. / NIH Clinical Center

- **112,120** frontal-view chest X-rays (PNG, ~1024×1024, single-channel)
- 30,805 unique patients
- **14** thoracic disease labels (multi-label, mined from radiology reports via
  NLP), including **Pneumonia** and **No Finding** (Normal)
- Official train/test split files included (`train-val-list.txt`,
  `test_list.txt`)
- Free and public, hosted on Kaggle and the NIH Box

### Why it fits

- It is the only freely accessible chest X-ray set that comfortably exceeds
  70,000 images with a Pneumonia label, and it is the standard benchmark for
  DenseNet121-based thoracic disease detection.
- The multi-label structure means Pneumonia is a **minority class** (~1–2% of
  images). The pipeline deliberately uses this as a realistic test of class
  imbalance (handled with inverse-frequency class weighting in Spark MLlib).

### Download (Kaggle)

```bash
# From the project root, after configuring your kaggle API token
kaggle datasets download -d nih-chest-xrays/data -p ./data
# The download is ~45 GB and ships as 12 image archives + manifest files.
# Extract everything into ./data/chest_xray so that you end up with:
#   ./data/chest_xray/Data_Entry_2017.csv
#   ./data/chest_xray/train-val-list.txt
#   ./data/chest_xray/test_list.txt
#   ./data/chest_xray/images_001/ ... images_012/   (PNG files)
```

The NIH also hosts the images directly at
https://nihcc.app.box.com/v/ChestXray-NIHCC (same files, no Kaggle account).

### How the binary Pneumonia task is built

NIH labels are multi-label (e.g. `"Pneumonia|Infiltration"` or `"No Finding"`).
The feature extractor derives a binary label (`config.LABEL_STRATEGY`):

| Strategy | Negative class (label=0) | Positive class (label=1) | # images |
|----------|--------------------------|--------------------------|----------|
| `presence` (default) | no Pneumonia in findings (predominantly the ~60k "No Finding" + other non-pneumonia findings) | Pneumonia present | **112,120** ✓ |
| `clean` | "No Finding" only (true Normal) | Pneumonia present | ~61,000 |

`presence` is the default because it uses the full **112,120**-image corpus
(exceeds your 70,000 requirement) and matches the CheXNet multi-label-reduced-
to-binary methodology. Set `LABEL_STRATEGY = "clean"` in `config.py` for a
purer Pneumonia-vs-Normal experiment at the cost of fewer images.

> Note on the "Normal" class: in `presence` mode the negative class is "no
> pneumonia" — it is dominated by the ~60k "No Finding" (Normal) images but
> also contains other non-pneumonia thoracic findings. This is the standard
> way CheXNet-style binary pneumonia detection works on this dataset.

---

## 2. Project structure

```
MMDS PROJECT/
├── config.py                       # paths, NIH manifest names, label strategy, class weighting
├── requirements.txt                # Python dependencies
├── README.md
├── feature_extraction/
│   └── extract_features.py         # parse NIH CSV -> DenseNet121 -> 1024-d vectors (chunked Parquet)
├── spark_pipeline/
│   ├── classification.py            # Spark MLlib: Pneumonia vs Normal (+ class weighting)
│   └── clustering.py               # Spark MLlib: KMeans clustering + PCA
├── data/                           # place the extracted NIH dataset here
└── output/                         # features/  results/
```

---

## 3. Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows

pip install -r requirements.txt
```

> DenseNet121 feature extraction over 112k images is far faster on a GPU.
> Install the PyTorch build matching your CUDA version
> (https://pytorch.org/get-started/locally/). CPU works too — set
> `FORCE_CPU=1` (or `LABEL_STRATEGY` aside, it auto-detects CUDA).

---

## 4. Run the pipeline

### Step 1 — Extract DenseNet121 features

```bash
# Quick smoke test (stop after 2,000 images):
python feature_extraction/extract_features.py --limit 2000

# Full corpus (112,120 images) — processes the 12 archives one at a time:
python feature_extraction/extract_features.py
# Restart from scratch (ignore previously written part files):
python feature_extraction/extract_features.py --fresh
```

This reads the manifest, derives the binary pneumonia label, then processes
the corpus **incrementally, one `images_XXX.tar.gz` archive at a time**: extract
it (~4 GB of PNGs) → run DenseNet121 over its images → write a Parquet **part
file** for that archive → delete the temp PNGs → next archive. This keeps peak
disk use at ~4 GB instead of ~42 GB, so it runs even on a drive with limited
free space. (If the PNGs are already extracted into `images/`, those are used
directly instead.) Each part file is written in fixed-size row groups, so only
a 10k-row buffer sits in RAM at a time. Output columns:

| filename | split | label | f0 | f1 | ... | f1023 |
|----------|-------|-------|----|----|-----|-------|
| 00000001_000.png | train | 0 or 1 | .. | .. | ... | .. |

`split` comes from the official NIH `train_val_list.txt` / `test_list.txt`
(`train` = train+val, `test` = hold-out). `label` is `0 = no pneumonia`,
`1 = pneumonia`. The features land in a **directory** of Parquet part files:
`./output/features/xray_features/part_*.parquet` — Spark reads the whole
directory as one table.

### Step 2 — Spark classification (Pneumonia vs Normal)

```bash
python spark_pipeline/classification.py \
    --features ./output/features/xray_features \
    --output   ./output/results/classification
```

Assembles the 1024 feature columns with `VectorAssembler`, computes
inverse-frequency class weights (Pneumonia is rare), and trains three Spark
MLlib classifiers — **Logistic Regression**, **Random Forest** and
**Gradient-Boosted Trees**. Reports **AUC**, **accuracy**, **F1**, **precision**
and **recall**, and writes predictions plus a metrics summary to the output
folder. Uses the official NIH split by default (`--no-dataset-split` for a
random split).

### Step 3 — Spark clustering (unsupervised)

```bash
python spark_pipeline/clustering.py \
    --features ./output/features/xray_features \
    --output   ./output/results/clustering
```

Scales the feature vectors with `StandardScaler`, runs **KMeans** for several
`k` and picks the best by **silhouette score**, then runs **PCA** to a 2-D
projection. The true labels are deliberately excluded from training and only
joined back afterward for an analysis-only cross-tab of how clusters align with
Pneumonia/Normal — exactly the "groups of similar X-rays without using class
labels" requirement.

---

## 5. Notes on scale

| Item | Value |
|------|-------|
| Images | 112,120 |
| Features per image | 1,024 (DenseNet121 pooled vector) |
| Feature table size | ~460 MB of floats (Parquet, row-group chunked) |
| Pneumonia prevalence | ~1–2% (severely imbalanced → class weighting) |

Every stage uses Spark primitives (`DataFrame`, `VectorAssembler`,
`StandardScaler`, `KMeans`, `LogisticRegression`, `RandomForest`,
`GBTClassifier`) that scale horizontally. Moving from a laptop to a much
larger corpus (e.g. MIMIC-CXR-JPG, 377k images) only requires a Spark cluster
and more feature data — the code is unchanged.
