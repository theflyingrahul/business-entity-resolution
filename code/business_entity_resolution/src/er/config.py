"""Paths and constants used everywhere.

Data is read from <repo>/data by default. Set the ER_DATA_DIR environment variable
to use a different folder (it should have train/ and test/ inside).
"""

import os
from pathlib import Path

# config.py -> er -> src -> business_entity_resolution -> code -> repo
REPO_ROOT = Path(__file__).resolve().parents[4]

DATA_DIR = Path(os.environ.get("ER_DATA_DIR", REPO_ROOT / "data"))
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"
CACHE_DIR = DATA_DIR / "cache"
OUTPUT_DIR = Path(os.environ.get("ER_OUTPUT_DIR", REPO_ROOT / "output"))

MATCHING_FILE = "matching_results.tsv"
CANDIDATE_FILE = "candidate_pairs.tsv"

BETA = 0.5  # F0.5

S1, S2, S3 = "S1-", "S2-", "S3-"


def source_paths(split):
    """Returns {'s1': path, 's2': path, 's3': path} for 'train' or 'test'."""
    base = TRAIN_DIR if split == "train" else TEST_DIR
    return {f"s{i}": base / f"{split}_source{i}.tsv" for i in (1, 2, 3)}


def ground_truth_path():
    return TRAIN_DIR / "train_ground_truth.tsv"


# every dataset file: (header, number of rows without header, size in bytes)
# numbers are from the original student_resource.zip
SOURCE_HEADER = "entity_id\tbusiness_name\tbusiness_address\tcountry"
GT_HEADER = "source1_entity_id\tmatched_entity_ids"
EXPECTED_FILES = {
    "train/train_source1.tsv": (SOURCE_HEADER, 2206821, 210069713),
    "train/train_source2.tsv": (SOURCE_HEADER, 5034616, 489301488),
    "train/train_source3.tsv": (SOURCE_HEADER, 5285603, 503705637),
    "train/train_ground_truth.tsv": (GT_HEADER, 2206821, 127015583),
    "test/test_source1.tsv": (SOURCE_HEADER, 1732544, 175022086),
    "test/test_source2.tsv": (SOURCE_HEADER, 4887273, 509456422),
    "test/test_source3.tsv": (SOURCE_HEADER, 5082316, 506002772),
}


def check_data(splits=("train", "test"), data_dir=None):
    """Call this before loading data. Raises an error saying what to do if files are missing."""
    base = Path(data_dir) if data_dir else DATA_DIR
    missing = [str(base / rel) for rel in EXPECTED_FILES
               if rel.split("/")[0] in splits and not (base / rel).is_file()]
    if missing:
        raise FileNotFoundError(
            "Data files not found:\n  " + "\n  ".join(missing) + "\n\n"
            "Put student_resource.zip in the repo folder and run: python scripts/setup_data.py\n"
            "(see data/README.md)"
        )
