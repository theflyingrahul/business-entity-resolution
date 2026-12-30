"""Why does the key blocker miss true pairs on dev_val?  python scratch/block_miss.py"""
import json, sys, zlib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "business_entity_resolution" / "src"))
import numpy as np
import pandas as pd

import er.blocking as B
from er.config import CACHE_DIR, ground_truth_path
from er.io import read_ground_truth
from er.normalize import load_normalized
from er.split import SALT

B.TRANSLIT.update(json.loads((CACHE_DIR / "translit_table.json").read_text(encoding="utf-8")))
s1 = load_normalized("train", "s1", columns=B.COLS)
word_df = Counter((c, w) for c, a in zip(s1.country, s1.addr_norm) for w in B.addr_words(a))
dv = s1[[zlib.crc32(f"{SALT}:{i}".encode()) % 100 in (80, 81, 82) for i in s1.entity_id]].set_index("entity_id")
gt = read_ground_truth(ground_truth_path())
cand = pd.read_parquet(CACHE_DIR / "candidates_v2_train.parquet", columns=["s1_id", "cand_id"])
cand = cand[cand.s1_id.isin(set(dv.index))]
found = set(zip(cand.s1_id, cand.cand_id))
miss = [(a, m) for a in dv.index for m in gt[a] if (a, m) not in found]
print(f"dev_val true pairs missed: {len(miss):,}")

need = {m for _, m in miss}
recs = pd.concat([load_normalized("train", s, columns=B.COLS) for s in ["s2", "s3"]])
recs = recs[recs.entity_id.isin(need)].set_index("entity_id")

# how many S1s share each key (for the cap check)
_, k_all = B.record_keys(s1, word_df)
key_df = Counter(k_all)

rows = []
a_df = dv.loc[[a for a, _ in miss]].reset_index()
b_df = recs.loc[[m for _, m in miss]].reset_index()
_, ka = B.record_keys(a_df, word_df)
ia, _ = B.record_keys(a_df, word_df)
ib, kb = B.record_keys(b_df, word_df)
keys_a = pd.Series(ka).groupby(ia).agg(set)
keys_b = pd.Series(kb).groupby(ib).agg(set)
for i in range(len(miss)):
    shared = keys_a.get(i, set()) & keys_b.get(i, set())
    kept = [k for k in shared if key_df[k] <= B.CAPS[k.split("|", 2)[1]]]
    rows.append({
        "country": a_df.country[i],
        "shares_any_key": bool(shared),
        "shares_kept_key": bool(kept),
        "only_capped_keys": bool(shared) and not kept,
        "cand_indic": bool(b_df.is_indic[i]),
        "cand_addr_empty": b_df.addr_norm[i] == "",
        "shared_types": ",".join(sorted({k.split("|", 2)[1] for k in shared})),
    })
r = pd.DataFrame(rows)
print((r.groupby("country")[["shares_any_key", "shares_kept_key", "only_capped_keys", "cand_indic", "cand_addr_empty"]]
       .mean() * 100).round(1).T.to_string())
print("\nshared key types among misses that share a kept key (lost in top-50 ranking):")
print(r[r.shares_kept_key].shared_types.value_counts().head(10).to_string())
print("\nexamples with no shared key at all:")
nk = [i for i in range(len(miss)) if not rows[i]["shares_any_key"]]
for i in np.random.default_rng(0).choice(nk, min(12, len(nk)), replace=False):
    print(f"  {a_df.country[i]} | {a_df.name_core[i]} | {a_df.addr_norm[i]}")
    print(f"      -> {b_df.name_core[i]} | {b_df.addr_norm[i]}")
