"""Submission files from cached test scores (data/cache/testfeat/<cands>_*.parquet), no feature recompute.
  python -m er.final.make_sub.py --cands candidates_keys3 --prob p2_sub6 --threshold 0.725 --out sub6_check
  --prob can also be a parquet with s1_key, cand_key, prob (e.g. a stage 2 with cross-encoder scores)."""
import argparse, glob, sys
from pathlib import Path
from er.config import REPO_ROOT as ROOT
import numpy as np, pandas as pd
from er import model as M
from er.features import id_to_key, key_to_id
from er.io import write_rows
from er.normalize import load_normalized


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", default="candidates_keys3")
    ap.add_argument("--prob", default="p2_sub6", help="column of the cached chunks, or a parquet file")
    ap.add_argument("--threshold", type=float, required=True)
    ap.add_argument("--out", required=True, help="name, files go to output/submissions/<out>.tsv (+ _cands.tsv)")
    args = ap.parse_args()

    files = sorted(glob.glob(str(ROOT / f"data/cache/testfeat/{args.cands}_*.parquet")))
    if Path(args.prob).suffix == ".parquet":
        d = pd.read_parquet(args.prob, columns=["s1_key", "cand_key", "prob"])
    else:
        d = pd.concat([pd.read_parquet(f, columns=["s1_key", "cand_key", args.prob]) for f in files],
                      ignore_index=True).rename(columns={args.prob: "prob"})
    d = d.sort_values(["s1_key", "cand_key"], ignore_index=True)
    keep = M.one_s1_per_cand(d.s1_key.values, d.cand_key.values, d.prob.values) & (d.prob.values >= args.threshold)
    print(f"{len(d):,} pairs from {len(files)} chunks, {keep.sum():,} kept at threshold {args.threshold}")

    s1 = load_normalized("test", "s1", columns=["entity_id", "country"])
    ids, keys = s1.entity_id.tolist(), id_to_key(s1.entity_id)
    s1k, ck = d.s1_key.values, d.cand_key.values
    cut = np.flatnonzero(np.r_[True, s1k[1:] != s1k[:-1], True])
    where = dict(zip(s1k[cut[:-1]].tolist(), zip(cut[:-1].tolist(), cut[1:].tolist())))

    def rows(matched_only):
        for sid, k in zip(ids, keys.tolist()):
            a, b = where.get(k, (0, 0))
            sel = ck[a:b][keep[a:b]] if matched_only else ck[a:b]
            yield sid, key_to_id(sel) if len(sel) else []

    out = ROOT / "output/submissions"
    write_rows(rows(True), out / f"{args.out}.tsv", kind="matching")
    write_rows(rows(False), out / f"{args.out}_cands.tsv", kind="candidate")
    n = pd.Series(keep).groupby(s1k).sum().reindex(keys, fill_value=0).values
    for c in s1.country.unique():
        m = (s1.country == c).values
        print(f"  {c}: {n[m].mean():.3f} matches per S1, no match predicted for {(n[m] == 0).mean() * 100:.1f}%")
    print(f"wrote output/submissions/{args.out}.tsv and {args.out}_cands.tsv")


if __name__ == "__main__":
    main()
