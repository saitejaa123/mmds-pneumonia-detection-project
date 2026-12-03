"""
Stage 1 — DenseNet121 feature extraction on the NIH ChestX-ray14 corpus.

The NIH ChestX-ray14 dataset (112,120 frontal chest X-rays) ships as:
  - a CSV manifest (Data_Entry_2017_v2020.csv) mapping each image filename to
    its (multi-label) Finding Labels,
  - two split files (train_val_list.txt, test_list.txt),
  - 12 compressed archives (images_001.tar.gz .. images_012.tar.gz).

This script processes the corpus **incrementally, one archive at a time** so
that it works even when there is not enough free disk to extract all ~42 GB of
PNGs at once:

    for each archive:
        1. extract it to a temp folder (~4 GB of PNGs)
        2. run DenseNet121 over its images -> 1024-d feature vectors
        3. write a Parquet part file for that archive
        4. delete the temp PNGs
    Spark later reads the directory of part files as one feature table.

If the images have already been extracted to disk (loose PNGs in --images-dir),
those are used directly instead.

Label derivation (config.LABEL_STRATEGY):
  - "presence" (default): label=1 if "Pneumonia" in Finding Labels else 0
        (uses ALL 112,120 images -> >= 70,000)
  - "clean": only "No Finding" (Normal=0) vs "Pneumonia" (1).

Usage:
    # full corpus, incremental over the 12 archives:
    python feature_extraction/extract_features.py
    # quick smoke test (stop after 2000 images):
    python feature_extraction/extract_features.py --limit 2000
    # restart from scratch, ignoring previously written part files:
    python feature_extraction/extract_features.py --fresh
"""

import argparse
import glob
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import config  # noqa: E402
from tqdm import tqdm  # noqa: E402


# ---------------------------------------------------------------------------
# Manifest + split handling
# ---------------------------------------------------------------------------
def _resolve(data_dir, primary, fallbacks):
    """Return the first existing file among [primary] + fallbacks under data_dir."""
    for name in [primary] + list(fallbacks):
        candidate = os.path.join(data_dir, name)
        if os.path.isfile(candidate):
            return candidate
    return os.path.join(data_dir, primary)


def load_manifest(data_dir):
    """Read the NIH manifest CSV and the official split files.

    Returns a DataFrame with columns: Image Index, Finding Labels, label, split.
    """
    csv_path = _resolve(data_dir, config.DATA_ENTRY_CSV, config.DATA_ENTRY_CSV_FALLBACKS)
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(
            f"Could not find a manifest CSV under '{data_dir}'. Expected "
            f"'{config.DATA_ENTRY_CSV}' (or {config.DATA_ENTRY_CSV_FALLBACKS})."
        )

    df = pd.read_csv(csv_path)
    print(f"[info] manifest: {os.path.basename(csv_path)} | rows: {len(df)}")

    strategy = config.LABEL_STRATEGY
    findings = df["Finding Labels"].fillna("").astype(str)

    if strategy == "presence":
        df["label"] = findings.apply(lambda s: 1 if config.PNEUMONIA_LABEL in s.split("|") else 0)
    elif strategy == "clean":
        is_pneumonia = findings.apply(lambda s: config.PNEUMONIA_LABEL in s.split("|"))
        is_normal = findings == config.NORMAL_LABEL
        df = df[is_pneumonia | is_normal].copy()
        df["label"] = findings[is_pneumonia | is_normal].apply(
            lambda s: 1 if config.PNEUMONIA_LABEL in s.split("|") else 0
        )
    else:
        raise ValueError(f"Unknown LABEL_STRATEGY '{strategy}'")

    train_val_names = _read_split_file(
        _resolve(data_dir, config.TRAIN_VAL_LIST, config.TRAIN_VAL_LIST_FALLBACKS)
    )
    test_names = _read_split_file(
        _resolve(data_dir, config.TEST_LIST, config.TEST_LIST_FALLBACKS)
    )

    def assign_split(name):
        if name in test_names:
            return "test"
        if name in train_val_names:
            return "train"
        return "unknown"

    df["split"] = df["Image Index"].map(assign_split)
    df.loc[df["split"] == "unknown", "split"] = "train"
    return df


def _read_split_file(path):
    if not os.path.isfile(path):
        return set()
    with open(path) as fh:
        return {line.strip() for line in fh if line.strip()}


# ---------------------------------------------------------------------------
# Image indexing + extraction
# ---------------------------------------------------------------------------
def index_pngs(folder):
    """Walk `folder` recursively and map every PNG filename -> full path."""
    index = {}
    if not os.path.isdir(folder):
        return index
    for root, _dirs, files in os.walk(folder):
        for fname in files:
            if fname.lower().endswith(".png"):
                index[fname] = os.path.join(root, fname)
    return index


def extract_archive(archive_path, dest_dir):
    """tar -xzf an archive into dest_dir (creates dest_dir if needed)."""
    os.makedirs(dest_dir, exist_ok=True)
    subprocess.run(
        ["tar", "-xzf", archive_path, "-C", dest_dir],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
    )


# ---------------------------------------------------------------------------
# Dataset + model
# ---------------------------------------------------------------------------
class ChestXrayDataset(Dataset):
    def __init__(self, manifest_df, image_index, transform):
        self.transform = transform
        self.samples = []
        for _, row in manifest_df.iterrows():
            path = image_index.get(row["Image Index"])
            if path is None:
                continue
            self.samples.append((path, int(row["label"]), row["Image Index"], row["split"]))
        if not self.samples:
            raise RuntimeError("No usable (image, label) pairs for this batch.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label, fname, split = self.samples[idx]
        try:
            img = Image.open(path).convert("L").convert("RGB")
            img = self.transform(img)
        except Exception as exc:  # pragma: no cover - defensive
            print(f"[warn] failed to load {path}: {exc}")
            return torch.zeros(3, config.IMAGE_SIZE, config.IMAGE_SIZE), label, fname, split
        return img, label, fname, split


def build_feature_extractor(device):
    try:
        model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
    except AttributeError:
        model = models.densenet121(pretrained=True)
    model.classifier = nn.Identity()  # 1024-d pooled feature vector
    model.eval()
    return model.to(device)


def build_transform():
    return transforms.Compose(
        [
            transforms.Resize(config.RESIZE_SIZE),
            transforms.CenterCrop(config.IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
        ]
    )


# ---------------------------------------------------------------------------
# Chunked Parquet writer (per archive)
# ---------------------------------------------------------------------------
class ParquetFeatureWriter:
    """Streams feature rows to one Parquet file in fixed-size row groups."""

    def __init__(self, path, flush_size):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path = path
        self.flush_size = flush_size
        self.writer = None
        self.buffer = []
        self.row_count = 0
        self.feature_cols = config.feature_columns()

    def add(self, features, label, filename, split):
        rec = {"filename": filename, "split": split, "label": int(label)}
        for i in range(config.FEATURE_DIM):
            rec[self.feature_cols[i]] = float(features[i])
        self.buffer.append(rec)
        if len(self.buffer) >= self.flush_size:
            self._flush()

    def _flush(self):
        if not self.buffer:
            return
        table = pa.Table.from_pylist(self.buffer)
        if self.writer is None:
            self.writer = pq.ParquetWriter(self.path, table.schema)
        self.writer.write_table(table)
        self.row_count += len(self.buffer)
        self.buffer.clear()

    def close(self):
        self._flush()
        if self.writer is not None:
            self.writer.close()
        return self.row_count


# ---------------------------------------------------------------------------
# Process one group of images -> one Parquet part file
# ---------------------------------------------------------------------------
def process_group(name, manifest, image_index, model, transform, device, args, part_path):
    subset = manifest[manifest["Image Index"].isin(image_index.keys())]
    if len(subset) == 0:
        print(f"[info] {name}: no matching images, skipping")
        return 0

    dataset = ChestXrayDataset(subset, image_index, transform)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )

    writer = ParquetFeatureWriter(part_path, args.flush_size)
    with torch.no_grad():
        for images, labels, filenames, splits in tqdm(loader, desc=name):
            images = images.to(device)
            features = model(images).cpu().numpy().astype(np.float32)
            for i in range(features.shape[0]):
                writer.add(features[i], labels[i], filenames[i], splits[i])
    return writer.close()


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def part_files(parts_dir):
    return sorted(glob.glob(os.path.join(parts_dir, "part_*.parquet")))


def extract(args):
    device = torch.device("cuda" if torch.cuda.is_available() and config.DEVICE == "cuda" else "cpu")
    print(f"[info] device: {device} | label strategy: {config.LABEL_STRATEGY}")

    manifest = load_manifest(args.data_dir)
    print("[info] label distribution:\n" + manifest["label"].value_counts().to_string())
    print("[info] split distribution:\n" + manifest["split"].value_counts().to_string())

    if args.limit:
        manifest = manifest.head(args.limit)
        print(f"[info] --limit {args.limit} applied; manifest now {len(manifest)} rows")

    parts_dir = args.output  # a directory of part files
    os.makedirs(parts_dir, exist_ok=True)
    if args.fresh:
        for f in part_files(parts_dir):
            os.remove(f)
        print(f"[info] --fresh: cleared existing part files in {parts_dir}")

    model = build_feature_extractor(device)
    transform = build_transform()

    total_written = 0
    target = len(manifest)
    limit_reached = False

    # --- Group A: already-extracted loose PNGs in the images dir ------------
    loose_index = index_pngs(args.images_dir)
    # exclude anything inside a temp extraction folder we might create
    loose_index = {k: v for k, v in loose_index.items() if "_tmp" not in v}
    if loose_index:
        part_path = os.path.join(parts_dir, "part_loose.parquet")
        if os.path.exists(part_path):
            print(f"[info] loose PNGs already processed (part exists), skipping")
        else:
            print(f"[info] found {len(loose_index)} loose PNGs in {args.images_dir}; processing")
            n = process_group("loose", manifest, loose_index, model, transform, device, args, part_path)
            total_written += n
            print(f"[done] loose -> {part_path} ({n} rows)")
            if total_written >= target:
                limit_reached = True

    # --- Group B: the 12 compressed archives, one at a time -----------------
    archives = sorted(glob.glob(os.path.join(args.images_dir, "images_*.tar.gz")))
    if not archives and not loose_index:
        raise RuntimeError(
            f"No PNGs and no images_*.tar.gz archives found in '{args.images_dir}'."
        )
    print(f"[info] {len(archives)} archives to process")

    for archive in archives:
        if limit_reached:
            break
        stem = os.path.splitext(os.path.basename(archive))[0]  # e.g. images_001
        part_path = os.path.join(parts_dir, f"part_{stem}.parquet")
        if os.path.exists(part_path):
            print(f"[info] {stem}: part file exists, skipping (resume)")
            continue

        tmp_dir = os.path.join(args.images_dir, "_tmp_" + stem)
        print(f"\n[info] extracting {os.path.basename(archive)} -> {tmp_dir}")
        try:
            extract_archive(archive, tmp_dir)
            local_index = index_pngs(tmp_dir)
            print(f"[info] {stem}: {len(local_index)} PNGs extracted")
            n = process_group(stem, manifest, local_index, model, transform, device, args, part_path)
            total_written += n
            print(f"[done] {stem} -> {part_path} ({n} rows)")
        except Exception as exc:
            print(f"[error] {stem} failed: {exc}")
            if os.path.exists(part_path):
                os.remove(part_path)  # don't leave a half-written part
        finally:
            if os.path.isdir(tmp_dir):
                shutil.rmtree(tmp_dir, ignore_errors=True)

        if total_written >= target:
            limit_reached = True

    print(f"\n[summary] wrote {total_written} feature rows across {len(part_files(parts_dir))} part files")
    print(f"[summary] output directory: {parts_dir}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Extract DenseNet121 features from NIH ChestX-ray14 (incremental).")
    p.add_argument("--data-dir", default=config.DATA_DIR,
                   help="Root containing the manifest CSV and split files.")
    p.add_argument("--images-dir", default=config.IMAGES_DIR,
                   help="Directory holding the images_*.tar.gz archives (and/or extracted PNGs).")
    p.add_argument("--output", default=config.FEATURES_PATH,
                   help="Output directory for the Parquet feature part files.")
    p.add_argument("--batch-size", type=int, default=config.EXTRACTION_BATCH_SIZE,
                   help="Images processed per batch.")
    p.add_argument("--flush-size", type=int, default=config.EXTRACTION_FLUSH_SIZE,
                   help="Rows per Parquet row-group flush (memory bound).")
    p.add_argument("--workers", type=int, default=2,
                   help="Number of DataLoader worker processes.")
    p.add_argument("--limit", type=int, default=config.MAX_IMAGES,
                   help="Cap total images processed (None = all).")
    p.add_argument("--fresh", action="store_true",
                   help="Clear existing part files before running (else resume).")
    return p.parse_args()


if __name__ == "__main__":
    config.ensure_dirs()
    extract(parse_args())
