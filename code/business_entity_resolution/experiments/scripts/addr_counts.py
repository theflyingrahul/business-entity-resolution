"""Address-uniqueness counts, record level (the address version of the name counts), per country.
  python scratch/fresh/addr_counts.py train|test
-> data/cache/exp/addr_<split>_s1.parquet  (s1_key, s1_addr_n, s1_hkey_n)
   data/cache/exp/addr_<split>_c.parquet   (cand_key, c_addr_s1n, c_addr_cn, c_hkey_s1n)
addr key = address words sorted; hkey = house number + first street word after it. Empty -> NaN."""
import re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/business_entity_resolution/src"))
import numpy as np, pandas as pd
from er.features import id_to_key

split = sys.argv[1]
C = ROOT / "data/cache"
SKIP = {"st", "rd", "ave", "dr", "ln", "blvd", "ct", "cir", "ter", "trl", "sec", "ngr", "n", "s", "e", "w", "rue", "no"}


def keys(df):
    a = df.addr_norm.fillna("").astype(str)
    ak = df.country.astype(str) + "|" + a.map(lambda x: " ".join(sorted(x.split())))
    ak[a.str.strip() == ""] = None

    def hk(addr, h):
        if not h:
            return None
        t = addr.split()
        for i, w in enumerate(t):
            if w.lstrip("0") == h.lstrip("0") or w == h:
                nxt = [x for x in t[i + 1:] if x.isalpha() and x not in SKIP]
                return f"{h} {nxt[0]}" if nxt else None
        return None
    hkey = pd.Series([hk(x, str(h) if h else "") for x, h in zip(a, df.hnum.fillna(""))], index=df.index)
    hkey = df.country.astype(str) + "|" + hkey
    return ak, hkey


s1 = pd.read_parquet(C / f"norm_v3_{split}_s1.parquet", columns=["entity_id", "country", "addr_norm", "hnum"])
rc = pd.concat([pd.read_parquet(C / f"norm_v3_{split}_{s}.parquet", columns=["entity_id", "country", "addr_norm", "hnum"])
                for s in ["s2", "s3"]], ignore_index=True)
s1_ak, s1_hk = keys(s1)
c_ak, c_hk = keys(rc)
n_s1_ak, n_s1_hk, n_c_ak = s1_ak.value_counts(), s1_hk.value_counts(), c_ak.value_counts()
pd.DataFrame({"s1_key": id_to_key(s1.entity_id), "s1_addr_n": s1_ak.map(n_s1_ak).astype("float32").values,
              "s1_hkey_n": s1_hk.map(n_s1_hk).astype("float32").values}).to_parquet(C / f"exp/addr_{split}_s1.parquet", index=False)
pd.DataFrame({"cand_key": id_to_key(rc.entity_id), "c_addr_s1n": c_ak.map(n_s1_ak).fillna(0).where(c_ak.notna()).astype("float32").values,
              "c_addr_cn": c_ak.map(n_c_ak).astype("float32").values,
              "c_hkey_s1n": c_hk.map(n_s1_hk).fillna(0).where(c_hk.notna()).astype("float32").values}).to_parquet(C / f"exp/addr_{split}_c.parquet", index=False)
print(split, "S1 addr shared:", round(float((s1_ak.map(n_s1_ak) > 1).mean()), 4), "hkey shared:", round(float((s1_hk.map(n_s1_hk) > 1).mean()), 4))
