"""Fused keys3 + spladee5 candidates (RRF, weights 1 / 0.5, top 40) for the dev-set S1s only (train buckets 0-18, 80-82).
The full train fusion runs out of memory on the laptop and the experiments only need these S1s."""
import sys, zlib
from pathlib import Path
from er.config import REPO_ROOT as ROOT
import numpy as np, pandas as pd
from er.split import SALT
from er.paper_blocking.fuse import rrf


def main():
    C = ROOT / "data/cache"
    s1 = pd.read_parquet(C / "norm_v3_train_s1.parquet", columns=["entity_id"]).entity_id
    b = np.array([zlib.crc32(f"{SALT}:{i}".encode()) % 100 for i in s1])
    ids = s1[(b <= 18) | ((b >= 80) & (b <= 82))].tolist()
    parts = []
    for i in range(0, len(ids), 100_000):
        chunk = ids[i:i + 100_000]
        fr = [pd.read_parquet(C / f"candidates_{n}_train.parquet", columns=["s1_id", "cand_id", "block_score"],
                              filters=[("s1_id", "in", chunk)]) for n in ["spladee5", "keys3"]]
        parts.append(rrf(fr, (1, 0.5), k=40, depth=50))
        print(f"{i + len(chunk):,} / {len(ids):,} S1s", flush=True)
    f = pd.concat(parts, ignore_index=True)
    f.to_parquet(C / "candidates_fused40_train.parquet", index=False)
    print(f"{len(f):,} pairs for {f.s1_id.nunique():,} S1s")


if __name__ == "__main__":
    main()
