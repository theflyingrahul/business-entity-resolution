"""Adds the cross-encoder to a finished model's test probabilities (low RAM, no feature recompute).

For each model (e6 for US/India, e6ns for France): a small logistic combiner of logit(p) and the cross-encoder logit,
fit on that model's dev_val pairs inside the band 0.01 <= p <= 0.99 (outside the band, or without a cross-encoder
score, p is kept), then the threshold is tuned on dev_val. Test pairs get the same treatment. France's scores are
rescaled so its threshold lands on the US/India one (same factor for all French pairs, order inside France unchanged).
  python scratch/fresh/apply_ce.py --out sub9_e6_ce
Needs data/cache/ce/ce_scores_dev_val.parquet (+ ce_scores_extra_train_*.parquet) and ce_scores_test_*.parquet."""
import argparse, glob, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/business_entity_resolution/src")); sys.path.insert(0, str(ROOT / "scratch"))
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from er import model as M
from er.features import id_to_key
from er.normalize import load_normalized
from er.pipeline import load_train_side
import exp as E

LO, HI = 0.01, 0.99
CE = ROOT / "data/cache/ce"


def ce_series(files):
    d = pd.concat([pd.read_parquet(f) for f in files]).drop_duplicates(["s1_id", "cand_id"])
    return pd.Series(d.ce.values, index=pd.MultiIndex.from_arrays([id_to_key(d.s1_id), id_to_key(d.cand_id)]))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def combine(m, p, ce):
    q = np.asarray(p, dtype=np.float64).copy()
    use = (q >= LO) & (q <= HI) & ~np.isnan(ce)
    if use.any():
        q[use] = m.predict_proba(np.c_[logit(q[use]), ce[use]])[:, 1]
    return q


def fit(name, ce_dev, nt):
    p = pd.read_parquet(ROOT / f"scratch/exp/{name}/val_pairs.parquet")
    c = ce_dev.reindex(pd.MultiIndex.from_arrays([p.s1_key.values, p.cand_key.values])).values
    use = (p.prob.values >= LO) & (p.prob.values <= HI) & ~np.isnan(c)
    m = LogisticRegression().fit(np.c_[logit(p.prob.values[use]), c[use]], p.label.values[use])
    q = combine(m, p.prob.values, c)
    t, f, _ = M.tune_threshold(p.s1_key.values, p.cand_key.values, q, p.label.values, nt)
    t0, f0, _ = M.tune_threshold(p.s1_key.values, p.cand_key.values, p.prob.values, p.label.values, nt)
    print(f"{name}: dev_val {f0:.5f} (t {t0}) -> with cross-encoder {f:.5f} (t {t}), band coverage {use.sum() / ((p.prob >= LO) & (p.prob <= HI)).sum():.2f}, "
          f"coef {m.coef_.round(3).tolist()} (in-sample, the split-half check in ce_quick.py is the honest number)")
    return m, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", default="candidates_fused40")
    ap.add_argument("--base", default="e6")
    ap.add_argument("--france", default="e6ns", help="model for France ('' = base everywhere)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    _, _, _, n_true, _ = load_train_side()
    nt = n_true.loc[E.set_keys()["dev_val"]]
    ce_dev = ce_series([CE / "ce_scores_dev_val.parquet", *sorted(CE.glob("ce_scores_extra_train_*.parquet"))])
    mb, tb = fit(args.base, ce_dev, nt)
    mf, tf = fit(args.france, ce_dev, nt) if args.france else (mb, tb)
    test_files = sorted(CE.glob("ce_scores_test_*.parquet")) or sorted((CE / "parts").glob("test_*.parquet"))  # parts = partial laptop run
    ce_test = ce_series(test_files)
    s1 = load_normalized("test", "s1", columns=["entity_id", "country"])
    fr = set(id_to_key(s1.entity_id[s1.country == "France"]).tolist())
    out = []
    for f in sorted(glob.glob(str(ROOT / f"data/cache/testfeat/{args.cands}_*.parquet"))):
        cols = ["s1_key", "cand_key", f"p2_{args.base}"]
        d = pd.read_parquet(f, columns=cols)
        c = ce_test.reindex(pd.MultiIndex.from_arrays([d.s1_key.values, d.cand_key.values])).values
        q = combine(mb, d[f"p2_{args.base}"].values, c)
        out.append(pd.DataFrame({"s1_key": d.s1_key.values, "cand_key": d.cand_key.values, "prob": q.astype(np.float32)}))
    res = pd.concat(out, ignore_index=True)
    if args.france:
        # France: the e6ns probabilities saved by score_country.py (rescaled there to the base threshold) -> undo, combine
        frp = pd.read_parquet(ROOT / "data/cache/testfeat/fr_e6ns.parquet")
        t_base, t_fr = M.load_meta(ROOT / f"models/{args.base}_s2")["threshold"], M.load_meta(ROOT / f"models/{args.france}_s2")["threshold"]
        is_fr = frp.s1_key.isin(fr).values
        assert (frp.s1_key.values == res.s1_key.values).all() and (frp.cand_key.values == res.cand_key.values).all()
        raw = np.clip(frp.prob.values[is_fr] * t_fr / t_base, 0, 1)
        c = ce_test.reindex(pd.MultiIndex.from_arrays([frp.s1_key.values[is_fr], frp.cand_key.values[is_fr]])).values
        res.loc[is_fr, "prob"] = np.clip(combine(mf, raw, c) * tb / tf, 0, 1).astype(np.float32)
    covered = ce_test.reindex(pd.MultiIndex.from_arrays([res.s1_key.values, res.cand_key.values])).notna().sum()
    res.to_parquet(ROOT / f"data/cache/testfeat/{args.out}.parquet", index=False)
    print(f"test: {covered:,} pairs have a cross-encoder score; wrote data/cache/testfeat/{args.out}.parquet, "
          f"use make_sub.py --prob that --threshold {tb}")


if __name__ == "__main__":
    main()
