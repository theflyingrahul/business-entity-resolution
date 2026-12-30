"""First pass: cut a big candidate set (e.g. the hybrid blocker's ~155 per S1) down to the top K per S1,
using only the blockers' own scores, before the expensive matcher features.

Input:  data/cache/<cands>_{train,test}.parquet with s1_id, cand_id and any number of numeric score columns
        (bm25, tfidf, dense, exact flags ...). Rows of one S1 must be next to each other, sorting by s1_id
        is the easy way (the file is read in batches).
Output: data/cache/<cands>_top<K>_{train,test}.parquet with s1_id, cand_id, block_score (= first pass probability)
        plus the original score columns. The matcher can use it like any other candidates file.

    python -m er.prefilter --cands hybrid --keep 40

Trains a small LightGBM on train-split S1s (labels from the ground truth), prints how much recall is kept on
val for a few K, then writes train and test. Scores of a method that didn't retrieve a pair are NaN.
"""

import argparse
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .config import CACHE_DIR
from .features import id_to_key

T0 = time.time()
PARAMS = {"objective": "binary", "learning_rate": 0.1, "num_leaves": 63, "min_data_in_leaf": 500,
          "feature_fraction": 0.9, "verbose": -1, "num_threads": 0}


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def score_columns(path):
    schema = pq.read_schema(path)
    return [f.name for f in schema if f.name not in ("s1_id", "cand_id") and
            (str(f.type).startswith(("int", "uint", "float", "double", "bool")))]


def batches_by_s1(path, cols, batch_rows=5_000_000):
    """Yields DataFrames of whole S1s (an S1 is never split between two batches)."""
    pf = pq.ParquetFile(path)
    carry, done = None, set()
    for b in pf.iter_batches(batch_size=batch_rows, columns=["s1_id", "cand_id"] + cols):
        df = b.to_pandas()
        if carry is not None:
            df = pd.concat([carry, df], ignore_index=True)
        last = df.s1_id.values[-1]
        tail = df.s1_id.values == last
        carry, df = df[tail], df[~tail]
        if len(df):
            s = df.s1_id.values
            starts = s[np.r_[True, s[1:] != s[:-1]]]
            if len(set(starts)) != len(starts) or done.intersection(starts):
                raise ValueError(f"{path}: rows of an S1 must be next to each other (sort by s1_id)")
            done.update(starts)
            yield df
    if carry is not None and len(carry):
        yield carry


def make_features(df, cols):
    """Raw scores, rank inside the S1, gap to the S1's best, and how many methods found the pair."""
    X = pd.DataFrame(index=df.index)
    g = df.groupby("s1_id", sort=False)
    for c in cols:
        v = df[c].astype(np.float32)
        X[c] = v
        X[f"{c}_rank"] = g[c].rank(ascending=False, method="min").astype(np.float32)
        X[f"{c}_gap"] = (v - g[c].transform("max")).astype(np.float32)
    X["n_methods"] = df[cols].notna().sum(axis=1).astype(np.float32)
    X["n_cands"] = g.s1_id.transform("size").astype(np.float32)
    return X


def top_k(df, prob, k):
    order = np.lexsort((-prob, df.s1_id.values))
    rank = pd.Series(np.ones(len(df), dtype=np.int32)).groupby(df.s1_id.values[order]).cumsum().values
    keep = np.zeros(len(df), dtype=bool)
    keep[order[rank <= k]] = True
    return keep


def main():
    from .pipeline import load_train_side  # ground truth + split

    ap = argparse.ArgumentParser(description="first pass on a big candidate set")
    ap.add_argument("--cands", required=True, help="data/cache/<cands>_{train,test}.parquet")
    ap.add_argument("--keep", type=int, default=40, help="candidates kept per S1")
    ap.add_argument("--fit-s1", type=int, default=100_000, help="train S1s used to fit the first pass")
    args = ap.parse_args()

    train_path = CACHE_DIR / f"{args.cands}_train.parquet"
    cols = score_columns(train_path)
    log(f"score columns: {cols}")

    s1_keys, split, country, n_true, true_pairs = load_train_side()
    rng = np.random.default_rng(0)
    fit = set(rng.choice(s1_keys[split == "train"], args.fit_s1, replace=False).tolist())
    val = set(s1_keys[split == "val"].tolist())
    true_set = set(zip(true_pairs.s1_key.values.tolist(), true_pairs.cand_key.values.tolist()))

    def label(df):
        return np.array([p in true_set for p in zip(id_to_key(df.s1_id).tolist(), id_to_key(df.cand_id).tolist())])

    # 1. fit on a sample of train S1s
    parts = []
    for df in batches_by_s1(train_path, cols):
        k = id_to_key(df.s1_id)
        sub = df[np.isin(k, list(fit))]
        if len(sub):
            parts.append((make_features(sub, cols), label(sub)))
    X = pd.concat([p[0] for p in parts], ignore_index=True)
    y = np.concatenate([p[1] for p in parts])
    log(f"fit rows {len(X):,}, positives {y.mean():.3f}")
    model = lgb.train(PARAMS, lgb.Dataset(X, y), 200)

    # 2. write train (and measure kept recall on val), then test
    for part in ["train", "test"]:
        path = CACHE_DIR / f"{args.cands}_{part}.parquet"
        out = CACHE_DIR / f"{args.cands}_top{args.keep}_{part}.parquet"
        writer, kept_true, val_true_found, rows_in, rows_out = None, {}, 0, 0, 0
        for df in batches_by_s1(path, cols):
            prob = model.predict(make_features(df, cols)).astype(np.float32)
            rows_in += len(df)
            if part == "train":
                ks = id_to_key(df.s1_id)
                isval = np.isin(ks, list(val))
                if isval.any():
                    lab = label(df[isval])
                    val_true_found += lab.sum()
                    for k in (10, 20, 30, 40, 50, 75, 100):
                        kept_true[k] = kept_true.get(k, 0) + (lab & top_k(df[isval], prob[isval], k)).sum()
            keep = top_k(df, prob, args.keep)
            res = df[keep].copy()
            res.insert(2, "block_score", prob[keep])
            rows_out += len(res)
            table = pa_table(res)
            writer = writer or pq.ParquetWriter(out, table.schema)
            writer.write_table(table)
        if writer:
            writer.close()
        log(f"{part}: {rows_in:,} -> {rows_out:,} pairs, saved {out.name}")
        if part == "train":
            total_true = int(n_true.loc[list(val)].sum())
            print(f"val recall of the input candidates: {val_true_found / total_true:.4f}")
            for k, v in kept_true.items():
                print(f"  kept with top {k}: {v / total_true:.4f}")


def pa_table(df):
    import pyarrow as pa
    return pa.Table.from_pandas(df, preserve_index=False)


if __name__ == "__main__":
    main()
