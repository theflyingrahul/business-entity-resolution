"""Score one country's test pairs with another model (from the cached test features) and merge with the base scores.
  python scratch/fresh/score_country.py --cands candidates_fused40 --base e6 --country France --model e6ns --out fr_e6ns
Writes data/cache/testfeat/<out>.parquet (s1_key, cand_key, prob) for make_sub.py --prob <file> --threshold <base t>.
Each model keeps its own threshold: the other model's probabilities are rescaled so its threshold lands on the base one
(same factor for every pair of that country, so the order inside the country doesn't change)."""
import argparse, glob, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/business_entity_resolution/src"))
import numpy as np, pandas as pd
from er import model as M, rescore as R
from er.features import FEATURES, Records, id_to_key
from er.normalize import load_normalized


def main():
    ap = argparse.ArgumentParser()
    for a in ["--cands", "--base", "--country", "--model", "--out"]:
        ap.add_argument(a, required=True)
    args = ap.parse_args()
    meta = lambda n: json.loads((ROOT / f"models/{n}/meta.json").read_text())
    t_base, t_new = meta(f"{args.base}_s2")["threshold"], meta(f"{args.model}_s2")["threshold"]
    m1, _ = M.load(ROOT / f"models/{args.model}")
    m2, _ = M.load(ROOT / f"models/{args.model}_s2")
    feats1 = m1.feature_name()
    kept = [f for f in FEATURES if f in feats1]
    s1 = load_normalized("test", "s1", columns=["entity_id", "country"])
    ck = set(id_to_key(s1.entity_id[s1.country == args.country]).tolist())
    cand_recs = Records("test", ["s2", "s3"], style=False)
    out = []
    for f in sorted(glob.glob(str(ROOT / f"data/cache/testfeat/{args.cands}_*.parquet"))):
        d = pd.read_parquet(f, columns=["s1_key", "cand_key", *FEATURES, f"p2_{args.base}"])
        new = d.s1_key.isin(ck).values
        prob = d[f"p2_{args.base}"].values.astype(np.float32)
        if new.any():
            x = d.loc[new].reset_index(drop=True)
            p1 = M.predict(m1, x[feats1])
            p2 = M.predict(m2, R.stage2_matrix(x[["s1_key", "cand_key"]], x[kept], p1, cand_recs))
            prob[new] = np.clip(p2 * t_base / t_new, 0, 1)
        out.append(pd.DataFrame({"s1_key": d.s1_key.values, "cand_key": d.cand_key.values, "prob": prob}))
        print(f"{Path(f).name}: {new.sum():,} {args.country} pairs rescored", flush=True)
    res = pd.concat(out, ignore_index=True)
    res.to_parquet(ROOT / f"data/cache/testfeat/{args.out}.parquet", index=False)
    print(f"thresholds: base {t_base}, {args.model} {t_new}; wrote data/cache/testfeat/{args.out}.parquet")


if __name__ == "__main__":
    main()
