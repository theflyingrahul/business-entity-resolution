"""Train / validation / holdout split of the train S1 ids. Everyone gets the same split.

The split comes from a hash of the S1 id (not random), so it doesn't depend on row order,
machine or seed, and no split file has to be shared.

    train    80%  fit models
    val      10%  compare ideas, tune thresholds
    holdout  10%  only check before a leaderboard submission, never tune on it

Each S1's true matches go with it (every S2/S3 record belongs to at most one S1).
Candidates for val/holdout S1s still come from the full S2/S3 pool, same as on test.
"""

import zlib

import pandas as pd

SALT = "amlc2026"
BUCKETS = 100
VAL = range(80, 90)
HOLDOUT = range(90, 100)


def split_of(s1_id):
    b = zlib.crc32(f"{SALT}:{s1_id}".encode()) % BUCKETS
    return "holdout" if b in HOLDOUT else "val" if b in VAL else "train"


def load_split():
    """DataFrame with s1_id, country, split for every train S1."""
    from .config import source_paths
    from .io import read_source

    s1 = read_source(source_paths("train")["s1"])[["entity_id", "country"]]
    return pd.DataFrame({"s1_id": s1.entity_id, "country": s1.country, "split": [split_of(i) for i in s1.entity_id]})
