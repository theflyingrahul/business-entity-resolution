"""Pairs the cross-encoder scores for the final model: the "uncertain band" 0.01 <= stage-1 p <= 0.99 (model e6).
  python -m er.final.ce_band
-> data/cache/ce/ce_test_fused40_band.parquet         every test pair in the band (p1 from test_feats.py ... e6)
   data/cache/ce/ce_extra_train_fused40_band.parquet  fused40 dev_s2 / dev_val pairs in the band that ce_data.py's
                                                      key-blocker pairs don't already cover (from ce_extra.py)"""
import glob
import numpy as np, pandas as pd
from er.config import CACHE_DIR
from er.features import key_to_id

LO, HI = 0.01, 0.99
CE = CACHE_DIR / "ce"


def main():
    parts = []
    for f in sorted(glob.glob(str(CACHE_DIR / "testfeat" / "candidates_fused40_*.parquet"))):
        d = pd.read_parquet(f, columns=["s1_key", "cand_key", "p1_e6"])
        d = d[(d.p1_e6 >= LO) & (d.p1_e6 <= HI)]
        parts.append(pd.DataFrame({"s1_id": key_to_id(d.s1_key.values), "cand_id": key_to_id(d.cand_key.values), "p1": d.p1_e6.values}))
    t = pd.concat(parts, ignore_index=True)
    t.to_parquet(CE / "ce_test_fused40_band.parquet", index=False)
    print("test band pairs", len(t))
    done = pd.concat([pd.read_parquet(CE / f"ce_{n}.parquet", columns=["s1_id", "cand_id"]) for n in ["dev_s2", "dev_val"]])
    done = set(zip(done.s1_id, done.cand_id))
    ex = pd.concat([pd.read_parquet(CE / f"ce_extra_train_fused40_{n}.parquet") for n in ["dev_s2", "dev_val"]], ignore_index=True)
    ex = ex[(ex.p1 >= LO) & (ex.p1 <= HI)]
    ex = ex[[(a, b) not in done for a, b in zip(ex.s1_id, ex.cand_id)]]
    ex.to_parquet(CE / "ce_extra_train_fused40_band.parquet", index=False)
    print("dev extra band pairs", len(ex))


if __name__ == "__main__":
    main()
