"""Rough value of the cross-encoder on top of e6, from saved dev_val predictions only (low RAM).
Half of the dev_val S1s fit a small logistic combiner of logit(e6 p) and the cross-encoder logit (band 0.01-0.99 of
e6's probability, missing -> e6 alone) and tune the threshold; the other half is scored. Then the halves swap."""
import sys, zlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/business_entity_resolution/src")); sys.path.insert(0, str(ROOT / "scratch"))
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from er import model as M
from er.features import id_to_key
from er.pipeline import load_train_side
import exp as E
p = pd.read_parquet(ROOT / "scratch/exp/e6/val_pairs.parquet")
ce = pd.concat([pd.read_parquet(f) for f in [ROOT / "data/cache/ce/ce_scores_dev_val.parquet", *sorted((ROOT / "data/cache/ce").glob("ce_scores_extra_train_*.parquet"))]]).drop_duplicates(["s1_id", "cand_id"])
ce = pd.Series(ce.ce.values, index=pd.MultiIndex.from_arrays([id_to_key(ce.s1_id), id_to_key(ce.cand_id)]))
p["ce"] = ce.reindex(pd.MultiIndex.from_arrays([p.s1_key.values, p.cand_key.values])).values
band = (p.prob >= 0.01) & (p.prob <= 0.99)
print(f"pairs {len(p):,}; in band {band.sum():,}, of those with a cross-encoder score {p.ce[band].notna().mean():.3f}")
_, _, country, n_true, _ = load_train_side()
nt = n_true.loc[E.set_keys()["dev_val"]]
half = pd.Series([zlib.crc32(str(k).encode()) % 2 for k in nt.index], index=nt.index)
lg = np.log(np.clip(p.prob, 1e-6, 1 - 1e-6) / np.clip(1 - p.prob, 1e-6, 1)).values
use = (band & p.ce.notna()).values
f_base, f_new = [], []
for h in (0, 1):
    fit = p.s1_key.map(half).values == h
    m = LogisticRegression().fit(np.c_[lg, p.ce.values][use & fit], p.label.values[use & fit])
    q = p.prob.values.copy()
    q[use] = m.predict_proba(np.c_[lg, p.ce.values][use])[:, 1]
    for arr, out in [(p.prob.values, f_base), (q, f_new)]:
        sk, ck, y = p.s1_key.values, p.cand_key.values, p.label.values
        ntf = nt[half == h]
        t, _, _ = M.tune_threshold(sk[fit], ck[fit], arr[fit], y[fit], ntf)
        ev = ~fit
        pred = M.one_s1_per_cand(sk[ev], ck[ev], arr[ev]) & (arr[ev] >= t)
        out.append(E.per_s1_f(sk[ev], pred, y[ev], nt[half != h]))
fb, fn = pd.concat(f_base), pd.concat(f_new)
d = (fn - fb.reindex(fn.index))
se = d.std(ddof=1) / np.sqrt(len(d))
print(f"e6 {fb.mean():.5f} -> e6 + cross-encoder {fn.mean():.5f}: {d.mean():+.5f} (95%: {d.mean()-1.96*se:+.5f} .. {d.mean()+1.96*se:+.5f})")
for c in ["US", "India"]:
    m_ = (country.loc[d.index] == c).values
    print(f"  {c}: {d[m_].mean():+.5f}")
