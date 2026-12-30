"""
Competition features for the dev-set pairs: how well the candidate fits the OTHER S1s that also have it as a candidate.

For each dev pair (A, j): competitors = every other S1 B with (B, j) in the full train candidate file. Cheap
similarities on (B, j): core-name token_set, address token_set, same house number, identical core name. Aggregated
over B (best / any), plus own minus best competitor.

  python scratch/comp_feats.py --cands candidates_keys3      -> data/cache/exp/comp_<cands>.parquet
"""
import argparse, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "business_entity_resolution" / "src"))
sys.path.insert(0, str(ROOT / "scratch"))
import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

from er.config import CACHE_DIR
from er.features import Records, load_candidates
import exp

T0 = time.time()
log = lambda m: print(f"[{time.time() - T0:6.0f}s] {m}", flush=True)


def sims(a, b, scorer):
    return process.cpdist(a, b, scorer=scorer, workers=-1, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", default="candidates_keys3")
    args = ap.parse_args()

    dev = pd.concat([pd.read_parquet(exp.feat_path(args.cands, n), columns=["s1_key", "cand_key"])
                     for n in exp.SETS], ignore_index=True).drop_duplicates()
    log(f"dev pairs {len(dev):,}")
    allc = load_candidates(CACHE_DIR / f"{args.cands}_train.parquet")[["s1_key", "cand_key"]]
    pairs = allc[allc.cand_key.isin(np.unique(dev.cand_key.values))].reset_index(drop=True)
    del allc
    log(f"pairs involving dev candidates: {len(pairs):,}")

    s1, c = Records("train", ["s1"]), Records("train", ["s2", "s3"])
    log("records loaded")
    out = []
    for start in range(0, len(pairs), 5_000_000):
        ch = pairs.iloc[start:start + 5_000_000]
        a, b = s1.take(ch.s1_key.values), c.take(ch.cand_key.values)
        ac, bc, aa, ba = a.name_core.tolist(), b.name_core.tolist(), a.addr_norm.tolist(), b.addr_norm.tolist()
        out.append(pd.DataFrame({
            "s1_key": ch.s1_key.values, "cand_key": ch.cand_key.values,
            "ctsr": sims(ac, bc, fuzz.token_set_ratio), "atsr": sims(aa, ba, fuzz.token_set_ratio),
            "hsame": (a.hnum.to_numpy() == b.hnum.to_numpy()) & (a.hnum.to_numpy() != ""),
            "csame": a.name_core.to_numpy() == b.name_core.to_numpy(),
        }))
        log(f"scored {start + len(ch):,}")
    p = pd.concat(out, ignore_index=True)
    p["both"] = p.ctsr + p.atsr

    # per-candidate summary: top-2 of each score over all S1s that have it, counts. The competitor value for a pair is
    # top2 if the pair itself is the top, else top1 (computed later from the pair's own score in the feature cache).
    del out
    summ = {}
    for col in ["ctsr", "atsr", "both"]:
        srt = p[["cand_key", col]].sort_values(["cand_key", col], ascending=[True, False])
        r = srt.groupby("cand_key").cumcount().values
        summ[f"{col}_1"] = pd.Series(srt[col].values[r == 0], index=srt.cand_key.values[r == 0])
        summ[f"{col}_2"] = pd.Series(srt[col].values[r == 1], index=srt.cand_key.values[r == 1])
        del srt, r
    g = p.groupby("cand_key")
    summ["n"] = g.size()
    summ["hsame_n"] = g.hsame.sum()
    summ["csame_n"] = g.csame.sum()
    res = pd.DataFrame(summ).astype(np.float32)
    res.index.name = "cand_key"
    out_path = CACHE_DIR / "exp" / f"compsum_{args.cands}.parquet"
    res.reset_index().to_parquet(out_path, index=False)
    log(f"saved {out_path.name}: {len(res):,} candidates")


if __name__ == "__main__":
    main()
