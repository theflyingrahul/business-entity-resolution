"""Stage 2 (with cross-encoder features) on the cached test features, one model for most countries and another for
France. Writes data/cache/testfeat/<out>.parquet (s1_key, cand_key, prob) for make_sub.py --threshold <base t>.
  python -m er.final.test_stage2.py --base e7 --france e7ns --out sub10
France's probabilities are rescaled so its own threshold lands on the base one (same factor for all French pairs)."""
import argparse, glob, json, sys
from pathlib import Path
from er.config import REPO_ROOT as ROOT
import numpy as np, pandas as pd
from er import model as M, rescore as R
from er.features import FEATURES, Records, id_to_key
from er.normalize import load_normalized

CE = ROOT / "data/cache/ce"


def load(name):
    m1, _ = M.load(ROOT / f"models/{name}")
    m2, _ = M.load(ROOT / f"models/{name}_s2")
    t = json.loads((ROOT / f"models/{name}_s2/meta.json").read_text())["threshold"]
    return m1, m2, t


def ce_feats(X2, s1, cand, ce):
    v = ce.reindex(pd.MultiIndex.from_arrays([s1, cand])).values.astype(np.float32)
    band = (X2.p1.values >= 0.01) & (X2.p1.values <= 0.99)  # same band as in training (exp.add_ce)
    v = np.where(band, v, np.nan).astype(np.float32)
    s = pd.Series(v).groupby(s1)
    X2["ce"] = v
    X2["ce_rank"] = s.rank(ascending=False, method="min").values
    X2["ce_gap"] = v - s.transform("max").values
    return X2


def add_comp(df, cs):
    """Same as exp.py --comp: the candidate's best fit to OTHER S1s (from comp2.py summaries)."""
    m = cs.reindex(df.cand_key.values)
    own = {"ctsr": df.c_tsr.values, "atsr": df.a_tsr.values, "both": df.c_tsr.values + df.a_tsr.values}
    for col in ["ctsr", "atsr", "both"]:
        t1, t2 = m[f"{col}_1"].values, m[f"{col}_2"].values
        df[f"comp_{col}"] = np.where(own[col] >= t1 - 1e-4, t2, t1)
    df["comp_n"] = m["n"].values - 1
    df.loc[df.comp_n <= 0, ["comp_ctsr", "comp_atsr", "comp_both"]] = np.nan
    df["comp_both_gap"] = own["both"] - df.comp_both.values
    own_h = (df.hnum_rel.values == 1).astype(np.float32)
    own_c = (df.c_ratio.values >= 100).astype(np.float32)
    df["comp_hsame_any"] = (m["hsame_n"].values - own_h > 0).astype(np.float32)
    df["comp_csame_any"] = (m["csame_n"].values - own_c > 0).astype(np.float32)
    return df


COMP = None
ADDR = None
ADDR_COLS = ["s1_addr_n", "s1_hkey_n", "c_addr_s1n", "c_addr_cn", "c_hkey_s1n"]


def score(d, m1, m2, cand_recs, ce):
    feats1 = m1.feature_name()
    if any(f.startswith("comp_") for f in feats1):
        global COMP
        if COMP is None:
            COMP = pd.read_parquet(ROOT / "data/cache/exp/compsum_test_candidates_fused40.parquet").set_index("cand_key")
        d = add_comp(d.copy(), COMP)
    if any(f in ADDR_COLS for f in feats1):  # address counts (addr_counts.py), same transform as exp.py --addr
        global ADDR
        if ADDR is None:
            ADDR = (pd.read_parquet(ROOT / "data/cache/exp/addr_test_s1.parquet"), pd.read_parquet(ROOT / "data/cache/exp/addr_test_c.parquet"))
        d = d.merge(ADDR[0], on="s1_key", how="left").merge(ADDR[1], on="cand_key", how="left")
        for c in ADDR_COLS:
            d[c] = np.log1p(d[c].astype(np.float32))
    kept = [f for f in FEATURES if f in feats1]
    p1 = M.predict(m1, d[feats1])
    X2 = R.stage2_matrix(d[["s1_key", "cand_key"]], d[kept], p1, cand_recs)
    if "ce" in m2.feature_name():
        X2 = ce_feats(X2, d.s1_key.values, d.cand_key.values, ce)
    return M.predict(m2, X2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", default="candidates_fused40")
    ap.add_argument("--base", required=True)
    ap.add_argument("--france", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    b1, b2, tb = load(args.base)
    f1, f2, tf = load(args.france) if args.france else (b1, b2, tb)
    files = sorted(CE.glob("ce_scores_test_*.parquet")) or sorted((CE / "parts").glob("test_*.parquet"))
    c = pd.concat([pd.read_parquet(f) for f in files]).drop_duplicates(["s1_id", "cand_id"])
    ce = pd.Series(c.ce.values, index=pd.MultiIndex.from_arrays([id_to_key(c.s1_id), id_to_key(c.cand_id)]))
    print(f"test cross-encoder scores: {len(ce):,} pairs from {len(files)} files", flush=True)
    s1 = load_normalized("test", "s1", columns=["entity_id", "country"])
    fr = set(id_to_key(s1.entity_id[s1.country == "France"]).tolist())
    cand_recs = Records("test", ["s2", "s3"], style=False)
    out = []
    for f in sorted(glob.glob(str(ROOT / f"data/cache/testfeat/{args.cands}_*.parquet"))):
        d = pd.read_parquet(f, columns=["s1_key", "cand_key", *FEATURES])
        is_fr = d.s1_key.isin(fr).values if args.france else np.zeros(len(d), bool)
        prob = np.empty(len(d), np.float32)
        for mask, (m1, m2, t) in [(~is_fr, (b1, b2, tb)), (is_fr, (f1, f2, tf))]:
            if mask.any():
                x = d.loc[mask].reset_index(drop=True)
                prob[mask] = np.clip(score(x, m1, m2, cand_recs, ce) * tb / t, 0, 1)
        out.append(pd.DataFrame({"s1_key": d.s1_key.values, "cand_key": d.cand_key.values, "prob": prob}))
        print(f"{Path(f).name}: {len(d):,} pairs ({is_fr.sum():,} France)", flush=True)
    pd.concat(out, ignore_index=True).to_parquet(ROOT / f"data/cache/testfeat/{args.out}.parquet", index=False)
    print(f"wrote data/cache/testfeat/{args.out}.parquet -> make_sub.py --prob it --threshold {tb}")


if __name__ == "__main__":
    main()
