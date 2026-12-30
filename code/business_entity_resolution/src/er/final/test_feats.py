"""Features of every test candidate pair, cached once in chunks (data/cache/testfeat/<cands>_<i>.parquet), plus
stage-1 / stage-2 probabilities of models/sub6. Safe to rerun: finished chunks are skipped.
  python -m er.final.test_feats.py candidates_keys3"""
import os, sys, time
from pathlib import Path
from er.config import REPO_ROOT as ROOT
import numpy as np, pandas as pd
from er import model as M, rescore as R
from er.features import FEATURES, Records, chunks_by_s1, load_candidates, pair_features_parallel


def main():
    cands = sys.argv[1]
    OUT = ROOT / "data/cache/testfeat"; OUT.mkdir(parents=True, exist_ok=True)
    T0 = time.time()
    log = lambda m: print(f"[{time.time()-T0:6.0f}s] {m}", flush=True)
    c = load_candidates(ROOT / f"data/cache/{cands}_test.parquet")
    import glob
    done = [f for f in sorted(glob.glob(str(OUT / f"{cands}_*.parquet")))]
    if done:  # resume: skip the S1s already saved (chunk size may have changed since)
        have = np.concatenate([pd.read_parquet(f, columns=["s1_key"]).s1_key.unique() for f in done])
        c = c[~c.s1_key.isin(have)].reset_index(drop=True)
    log(f"{len(c):,} pairs left, {len(done)} chunks already saved")
    s1_recs, cand_recs = Records("test", ["s1"]), Records("test", ["s2", "s3"])
    mname = sys.argv[2] if len(sys.argv) > 2 else "sub6"
    m1, _ = M.load(ROOT / f"models/{mname}"); m2, _ = M.load(ROOT / f"models/{mname}_s2")
    log("records + models loaded")
    size = int(os.environ.get("CHUNK", 3_000_000))
    for i, ch in enumerate(chunks_by_s1(c, size=size), start=len(done)):
        p = OUT / f"{cands}_{i:02d}.parquet"
        ch = ch.reset_index(drop=True)
        X = pair_features_parallel(ch, s1_recs, cand_recs)
        p1 = M.predict(m1, X)
        p2 = M.predict(m2, R.stage2_matrix(ch, X, p1, cand_recs))
        X.insert(0, "cand_key", ch.cand_key.values); X.insert(0, "s1_key", ch.s1_key.values)
        for col in ["block_score", "cand_n_s1", "cand_best_block"]:
            X[f"_{col}"] = ch[col].values
        X[f"p1_{mname}"], X[f"p2_{mname}"] = p1.astype(np.float32), p2.astype(np.float32)
        X.to_parquet(str(p) + ".tmp", index=False, compression="zstd")
        Path(str(p) + ".tmp").replace(p)
        log(f"chunk {i}: {len(ch):,} pairs saved")
    log("done")


if __name__ == "__main__":  # windows starts the feature workers by importing this file
    main()
