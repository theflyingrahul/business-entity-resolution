"""
Where does an experiment lose F0.5 on dev_val?   python scratch/errors.py e0

Splits the loss (1 - F0.5, averaged over all dev_val S1s) by what went wrong for each S1, then shows examples.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "business_entity_resolution" / "src"))
import numpy as np
import pandas as pd

from er.config import ground_truth_path
from er.features import id_to_key, key_to_id
from er.io import read_ground_truth
from er.normalize import load_normalized

name = sys.argv[1]
d = ROOT / "scratch" / "exp" / name
pairs = pd.read_parquet(d / "val_pairs.parquet")
f = pd.read_parquet(d / "val_f.parquet").set_index("s1_key")

gt = read_ground_truth(ground_truth_path())
ids = key_to_id(f.index.values)
n_true = pd.Series([len(gt[i]) for i in ids], index=f.index)
true_pairs = pd.DataFrame([(k, m) for k, i in zip(f.index.values, ids) for m in gt[i]], columns=["s1_key", "c"])
true_pairs["cand_key"] = id_to_key(true_pairs.c)

g = pairs.groupby("s1_key")
per = pd.DataFrame({
    "n_true": n_true,
    "found_by_blocking": g.label.sum().reindex(f.index, fill_value=0),
    "tp": g.apply(lambda x: (x.pred & x.label).sum()).reindex(f.index, fill_value=0),
    "fp": g.apply(lambda x: (x.pred & ~x.label).sum()).reindex(f.index, fill_value=0),
})
per["missed_by_blocking"] = per.n_true - per.found_by_blocking
per["missed_by_model"] = per.found_by_blocking - per.tp
per["loss"] = 1 - f.f
per["country"] = f.country


def kind(r):
    if r.n_true == 0:
        return "no-match S1 given a match" if r.fp else "ok"
    parts = []
    if r.fp:
        parts.append("wrong match")
    if r.missed_by_model:
        parts.append("model missed")
    if r.missed_by_blocking:
        parts.append("blocking missed")
    return " + ".join(parts) if parts else "ok"


per["kind"] = per.apply(kind, axis=1)
total = per.loss.sum() / len(per)
print(f"dev_val S1s {len(per):,}, F0.5 {1 - total:.4f}, loss {total:.4f}\n")
t = per.groupby("kind").agg(s1=("loss", "size"), loss_points=("loss", "sum"))
t["share_of_loss_%"] = (t.loss_points / per.loss.sum() * 100).round(1)
t["loss_points"] = (t.loss_points / len(per)).round(4)
print(t.sort_values("loss_points", ascending=False).to_string())
print("\nby country:")
print((per.groupby(["country", "kind"]).loss.sum() / len(per)).round(4).unstack(0).fillna(0).to_string())

# examples
cols = ["entity_id", "business_name", "business_address", "country"]
s1 = load_normalized("train", "s1", columns=cols)
s1["key"] = id_to_key(s1.entity_id)
s1 = s1.set_index("key")
recs = pd.concat([load_normalized("train", s, columns=cols) for s in ["s2", "s3"]])
recs["key"] = id_to_key(recs.entity_id)
recs = recs.set_index("key")


def show(title, df, n=10):
    print(f"\n=== {title} ({len(df):,} pairs)")
    df = df.sample(min(n, len(df)), random_state=0)
    for r in df.itertuples():
        a, b = s1.loc[r.s1_key], recs.loc[r.cand_key]
        print(f"  p={r.prob:.2f} | {a.business_name} | {a.business_address} | {a.country}")
        print(f"         -> {b.business_name} | {b.business_address}")


show("wrong matches accepted (false positives)", pairs[pairs.pred & ~pairs.label])
show("true matches in candidates the model rejected", pairs[~pairs.pred & pairs.label])
nm = per.index[(per.n_true == 0) & (per.fp > 0)]
show("no-match S1s that got a match", pairs[pairs.s1_key.isin(nm) & pairs.pred], 8)
