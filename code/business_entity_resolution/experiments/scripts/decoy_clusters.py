import sys; sys.path.insert(0,"code/business_entity_resolution/src")
import pandas as pd, numpy as np
from er.io import read_ground_truth
from er.config import ground_truth_path
gt=read_ground_truth(ground_truth_path())
owner={m:a for a,ms in gt.items() for m in ms}
C="data/cache/"
r=pd.concat([pd.read_parquet(C+f"norm_v3_train_{s}.parquet",columns=["entity_id","country","name_core","addr_norm","hnum"]) for s in ["s2","s3"]],ignore_index=True)
r["owner"]=r.entity_id.map(owner)
r["dec"]=r.owner.isna()
r["nk"]=[" ".join(sorted(str(x).split())) for x in r.name_core]
r["key"]=r.nk+"|"+r.hnum.fillna("")
print("records",len(r),"decoys",r.dec.sum())
# group by exact name+hnum key: composition
g=r[r.hnum.fillna("")!=""].groupby("key").agg(n=("dec","size"),nd=("dec","sum"),no=("owner","nunique"))
print("keys with >=2 records:",(g.n>=2).sum())
print("share of decoys (with hnum) whose name+hnum key is shared with another decoy:",
      (r[r.dec & (r.hnum.fillna("")!="")].key.map(g.nd)>=2).mean())
print("share of true copies whose key is shared with another copy of the same S1:",
      (r[~r.dec & (r.hnum.fillna("")!="")].groupby(["key","owner"]).entity_id.transform("size")>=2).mean())
# pure decoy groups sizes
pure=g[(g.nd==g.n)]
print("pure-decoy key groups size dist:",pure.n.value_counts().sort_index().head(8).to_dict())
mixed=g[(g.nd>0)&(g.nd<g.n)]
print("keys mixing decoys and true copies:",len(mixed))
