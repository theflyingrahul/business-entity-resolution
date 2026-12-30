"""Competitor summaries per candidate record, same definition on train and test (er/final/comp2.py, generalized).
For every record in the fused40 candidates (dev sets on train, all of test): over every S1 whose key-blocker list has it,
core-name token_set, address token_set, same house number, identical core name; kept as top-2 per record + counts.
exp.py --comp turns them into "best other S1" features (own score vs top-1/top-2).
  python -m er.final.comp2.py --split train   -> data/cache/exp/compsum_candidates_fused40.parquet
  python -m er.final.comp2.py --split test    -> data/cache/exp/compsum_test_candidates_fused40.parquet"""
import argparse, glob, sys, time
from pathlib import Path
from er.config import REPO_ROOT as ROOT
import numpy as np, pandas as pd
from rapidfuzz import fuzz, process
from er.config import CACHE_DIR
from er.features import Records, load_candidates
from er.final import exp

T0 = time.time()
log = lambda m: print(f"[{time.time() - T0:6.0f}s] {m}", flush=True)
sims = lambda a, b, s: process.cpdist(a, b, scorer=s, workers=-1, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "test"], required=True)
    args = ap.parse_args()
    if args.split == "train":
        cands = np.unique(np.concatenate([pd.read_parquet(exp.feat_path("candidates_fused40", n), columns=["cand_key"]).cand_key.values
                                          for n in exp.SETS]))
        out_path = CACHE_DIR / "exp" / "compsum_candidates_fused40.parquet"
    else:
        cands = np.unique(np.concatenate([pd.read_parquet(f, columns=["cand_key"]).cand_key.values
                                          for f in sorted(glob.glob(str(ROOT / "data/cache/testfeat/candidates_fused40_*.parquet")))]))
        out_path = CACHE_DIR / "exp" / "compsum_test_candidates_fused40.parquet"
    log(f"{args.split}: {len(cands):,} candidate records")
    allc = load_candidates(CACHE_DIR / f"candidates_keys3_{args.split}.parquet")[["s1_key", "cand_key"]]
    pairs = allc[allc.cand_key.isin(cands)].reset_index(drop=True)
    del allc
    log(f"key-blocker pairs involving them: {len(pairs):,}")
    s1, c = Records(args.split, ["s1"]), Records(args.split, ["s2", "s3"], style=False)
    log("records loaded")
    out = []
    for start in range(0, len(pairs), 5_000_000):
        ch = pairs.iloc[start:start + 5_000_000]
        a, b = s1.take(ch.s1_key.values), c.take(ch.cand_key.values)
        out.append(pd.DataFrame({
            "cand_key": ch.cand_key.values,
            "ctsr": sims(a.name_core.tolist(), b.name_core.tolist(), fuzz.token_set_ratio),
            "atsr": sims(a.addr_norm.tolist(), b.addr_norm.tolist(), fuzz.token_set_ratio),
            "hsame": (a.hnum.to_numpy() == b.hnum.to_numpy()) & (a.hnum.to_numpy() != ""),
            "csame": a.name_core.to_numpy() == b.name_core.to_numpy(),
        }))
        log(f"scored {start + len(ch):,}")
    p = pd.concat(out, ignore_index=True)
    del out, pairs
    p["both"] = p.ctsr + p.atsr
    summ = {}
    for col in ["ctsr", "atsr", "both"]:
        srt = p[["cand_key", col]].sort_values(["cand_key", col], ascending=[True, False])
        r = srt.groupby("cand_key").cumcount().values
        summ[f"{col}_1"] = pd.Series(srt[col].values[r == 0], index=srt.cand_key.values[r == 0])
        summ[f"{col}_2"] = pd.Series(srt[col].values[r == 1], index=srt.cand_key.values[r == 1])
        del srt, r
    g = p.groupby("cand_key")
    summ["n"], summ["hsame_n"], summ["csame_n"] = g.size(), g.hsame.sum(), g.csame.sum()
    res = pd.DataFrame(summ).astype(np.float32)
    res.index.name = "cand_key"
    res.reset_index().to_parquet(out_path, index=False)
    log(f"saved {out_path.name}: {len(res):,} records")


if __name__ == "__main__":
    main()
