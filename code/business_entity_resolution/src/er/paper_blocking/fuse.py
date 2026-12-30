"""Fuse several blockers' candidates into one list of K per S1 (reciprocal rank fusion).

Our teammate's hybrid (exact keys + BM25 + char-3 TF-IDF + dense, 50 each, union) reaches 98.3% recall
but keeps ~155 candidates per S1. Fusion ranks the union instead of keeping all of it:
score(c) = sum over methods of w / (rrf_k + rank of c in that method), then the top K. A candidate that
several methods rank high comes first.

    python -m er.paper_blocking.fuse --runs bm25_full bm25_name_3gram temp_blocker --k 20
    python -m er.paper_blocking.fuse --files a.parquet b.parquet --weights 1 0.5 --k 20 --name my_fusion
    # full scale (all train or test S1s), straight to the matcher's cache file:
    python -m er.paper_blocking.fuse --files splade_train.parquet e5_train.parquet --k 20 --out data/cache/candidates_spladee5_train.parquet
"""

import argparse

import numpy as np
import pandas as pd

from .data import RUNS_DIR, KS, load_queries, load_truth, log, recall_at_k, save_run


def rrf(frames, weights, k, rrf_k=60, depth=50):
    parts = []
    for f, w in zip(frames, weights):
        f = f.sort_values(["s1_id", "block_score"], ascending=[True, False], kind="stable")
        f = f.assign(rank=f.groupby("s1_id").cumcount() + 1)
        f = f[f["rank"] <= depth]
        parts.append(pd.DataFrame({"s1_id": f.s1_id.values, "cand_id": f.cand_id.values,
                                   "s": (w / (rrf_k + f["rank"].values)).astype(np.float32)}))
    allp = pd.concat(parts, ignore_index=True).groupby(["s1_id", "cand_id"], sort=False).s.sum().reset_index()
    allp = allp.sort_values(["s1_id", "s"], ascending=[True, False], kind="stable")
    allp = allp[allp.groupby("s1_id").cumcount() < k]
    return allp.rename(columns={"s": "block_score"}).reset_index(drop=True)


def fuse_full(paths, weights, k, out, rrf_k=60, depth=50, buckets=8):
    """rrf() on whole train/test files: int keys and S1 buckets keep memory low. Writes out atomically."""
    from pathlib import Path
    from ..features import id_to_key, key_to_id

    def load(p):
        d = pd.read_parquet(p, columns=["s1_id", "cand_id", "block_score"])
        return pd.DataFrame({"s1_id": id_to_key(d.s1_id), "cand_id": id_to_key(d.cand_id),
                             "block_score": d.block_score.values.astype(np.float32)})

    frames = [load(p) for p in paths]
    log(f"loaded {[len(f) for f in frames]} pairs")
    parts = []
    for b in range(buckets):
        parts.append(rrf([f[f.s1_id % buckets == b] for f in frames], weights, k, rrf_k, depth))
    del frames
    f = pd.concat(parts, ignore_index=True).sort_values(["s1_id", "block_score"], ascending=[True, False])
    res = pd.DataFrame({"s1_id": key_to_id(f.s1_id.values), "cand_id": key_to_id(f.cand_id.values),
                        "block_score": f.block_score.values})
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_parquet(str(out) + ".tmp", index=False)
    Path(str(out) + ".tmp").replace(out)
    log(f"{len(res):,} pairs for {res.s1_id.nunique():,} S1s -> {out}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[], help="run names under output/paper_blocking")
    ap.add_argument("--files", nargs="*", default=[], help="any candidates parquet files")
    ap.add_argument("--weights", nargs="*", type=float, default=None)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--depth", type=int, default=50, help="ranks used from each method")
    ap.add_argument("--rrf-k", type=int, default=60)
    ap.add_argument("--name", default=None)
    ap.add_argument("--eval", default="val", help="val = score on the 20k val sample, none = just write")
    ap.add_argument("--n-queries", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="full-scale mode: fuse every S1 and write this parquet (no scoring)")
    args = ap.parse_args()
    paths = [RUNS_DIR / r / "candidates.parquet" for r in args.runs] + list(args.files)
    weights = args.weights or [1.0] * len(paths)
    if args.out:
        fuse_full(paths, weights, args.k, args.out, args.rrf_k, args.depth)
        return
    queries = None
    if args.eval != "none":
        queries = load_queries("train", args.eval, args.n_queries, args.seed)
        want = set(queries.entity_id)
    frames = []
    for p in paths:
        f = pd.read_parquet(p, columns=["s1_id", "cand_id", "block_score"])
        if queries is not None:
            f = f[f.s1_id.isin(want)]
        log(f"{p}: {len(f):,} pairs")
        frames.append(f)
    fused = rrf(frames, weights, args.k, args.rrf_k, args.depth)
    name = args.name or "fuse_" + "+".join(args.runs or [str(len(paths))]) + f"_k{args.k}"
    table = None
    if queries is not None:
        table = recall_at_k(fused, queries, load_truth(queries.entity_id), ks=[x for x in KS if x <= args.k])
    save_run(name, fused, table, vars(args) | {"paths": [str(p) for p in paths]})


if __name__ == "__main__":
    main()
