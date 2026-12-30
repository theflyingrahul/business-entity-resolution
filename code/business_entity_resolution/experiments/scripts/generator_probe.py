"""Probe the synthetic generator: (a) can a record alone tell decoy vs true copy? (b) copies per source per S1,
(c) do ids / row order leak matches (only to know, not to use)."""
import re, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "business_entity_resolution" / "src"))
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from er.config import ground_truth_path, source_paths
from er.io import read_ground_truth, read_source

gt = read_ground_truth(ground_truth_path())
owner = {m: a for a, ms in gt.items() for m in ms}

# (b) copies per source per S1
n2 = Counter(); n3 = Counter()
for a, ms in gt.items():
    n2[sum(m.startswith("S2") for m in ms)] += 1
    n3[sum(m.startswith("S3") for m in ms)] += 1
print("S2 matches per S1:", dict(sorted(n2.items())))
print("S3 matches per S1:", dict(sorted(n3.items())))

# (a) record-only decoy detector on a sample of S2/S3
rng = np.random.default_rng(0)
frames = []
for src in ["s2", "s3"]:
    df = read_source(source_paths("train")[src])
    df = df.iloc[rng.choice(len(df), 400_000, replace=False)].copy()
    df["src"] = src
    frames.append(df)
d = pd.concat(frames, ignore_index=True)
d["decoy"] = ~d.entity_id.isin(owner.keys())

INDIC = re.compile("[ऀ-ൿ]")
def feats(df):
    n, a = df.business_name, df.business_address
    f = pd.DataFrame({
        "is_s3": (df.src == "s3").astype(int),
        "india": (df.country == "India").astype(int),
        "n_len": n.str.len(), "a_len": a.str.len(),
        "n_words": n.str.count(" ") + 1, "a_commas": a.str.count(","),
        "n_upper": n.str.count(r"[A-Z]") / n.str.len().clip(lower=1),
        "a_upper": a.str.count(r"[A-Z]") / a.str.len().clip(lower=1),
        "n_digits": n.str.count(r"\d"), "a_digits": a.str.count(r"\d"),
        "a_empty": (a.str.strip() == "").astype(int),
        "a_null": a.str.contains(r"null|NULL|N/A", regex=True).astype(int),
        "n_indic": n.str.contains(INDIC).astype(int), "a_indic": a.str.contains(INDIC).astype(int),
        "n_accent": n.str.contains(r"[À-ɏ]").astype(int),
        "n_domain": n.str.contains(r"\.(com|in|net|org|co)\b", case=False).astype(int),
        "n_bracket": n.str.contains(r"[\[\]()]").astype(int),
        "n_junk": n.str.match(r"^\s*(>>|--|#|\*|\[)").astype(int),
        "n_legal": n.str.contains(r"\b(inc|llc|ltd|limited|pvt|private|corp|llp)\b", case=False).astype(int),
        "n_dba": n.str.contains(r"\b(dba|aka|fka|d\.b\.a)\b", case=False).astype(int),
        "n_hon": n.str.contains(r"\b(m/s|shri|sri|dr|mr|smt)\b", case=False).astype(int),
        "a_hash": a.str.contains("#").astype(int),
        "a_lead0": a.str.contains(r"(^|[\s#])0\d").astype(int),
        "a_range": a.str.contains(r"\b\d+-\d+\b").astype(int),
        "double_space": (n.str.contains("  ") | a.str.contains("  ")).astype(int),
        "n_title": n.str.istitle().astype(int), "n_lower": n.str.islower().astype(int), "n_allcaps": n.str.isupper().astype(int),
        "a_state_code": a.str.contains(r",\s*[A-Z]{2}\s*$").astype(int),
        "id_num": df.entity_id.str[3:].astype(np.int64),
    })
    return f

X = feats(d)
y = d.decoy.values
tr = rng.random(len(d)) < 0.7
cols = [c for c in X.columns if c != "id_num"]
m = lgb.train({"objective": "binary", "learning_rate": 0.05, "num_leaves": 63, "verbose": -1},
              lgb.Dataset(X.loc[tr, cols], y[tr]), 300)
p = m.predict(X.loc[~tr, cols])
print(f"\n(a) decoy rate {y.mean():.3f}; record-only decoy detector AUC {roc_auc_score(y[~tr], p):.4f}")
imp = pd.Series(m.feature_importance("gain"), index=cols).sort_values(ascending=False)
print("top signals:", ", ".join(f"{k} {v/imp.sum()*100:.0f}%" for k, v in imp.head(8).items()))
print("decoy rate by style flag (flag=1 vs 0):")
for c in ["a_empty", "a_null", "n_domain", "n_junk", "n_accent", "n_indic", "double_space", "n_allcaps", "n_lower", "a_state_code"]:
    on = X[c] == 1
    if on.sum() > 1000:
        print(f"  {c:13s} {y[on].mean():.3f} vs {y[~on].mean():.3f}  (share {on.mean():.3f})")

# (c) leak check: id number or row position vs owner
print(f"\n(c) id-only AUC (decoy vs true by id number): {roc_auc_score(y, X.id_num):.4f}")
s1 = read_source(source_paths("train")["s1"])
pos1 = pd.Series(np.arange(len(s1)), index=s1.entity_id)
pairs = [(owner[e], e) for e in d.entity_id if e in owner][:200_000]
a_pos = pos1.loc[[a for a, _ in pairs]].values
ids1 = np.array([int(a[3:]) for a, _ in pairs]); ids2 = np.array([int(b[3:]) for _, b in pairs])
print(f"    corr(S1 id, matched id) = {np.corrcoef(ids1, ids2)[0,1]:+.4f}")
row_pos = {}
for src in ["s2", "s3"]:
    df = read_source(source_paths("train")[src])
    row_pos.update(dict(zip(df.entity_id, np.arange(len(df)))))
b_pos = np.array([row_pos[b] for _, b in pairs])
print(f"    corr(S1 row, matched row) = {np.corrcoef(a_pos, b_pos)[0,1]:+.4f}")
