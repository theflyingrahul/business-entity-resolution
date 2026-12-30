# recall@K on val S1s when each decoy counts d times in the ranking (test has ~2x decoys per S1)
import sys; sys.path.insert(0,"code/business_entity_resolution/src")
import pandas as pd, numpy as np
from er.split import load_split
from er.io import read_ground_truth
from er.config import ground_truth_path
sp=load_split(); val=sp[sp.split=="val"]
val=val.sample(60000,random_state=0)
gt=read_ground_truth(ground_truth_path())
tp=set((a,m) for a in val.s1_id for m in gt[a])
ntrue=len(tp)
c=pd.read_parquet("data/cache/candidates_keys3_train.parquet",filters=[("s1_id","in",val.s1_id.tolist())])
c["label"]=[(a,m) in tp for a,m in zip(c.s1_id,c.cand_id)]
c=c.sort_values(["s1_id","block_score"],ascending=[True,False])
for d in [1,1.5,2,2.5]:
    w=np.where(c.label,1.0,d)
    # rank of each row = weighted count of rows above it (+1 for itself)
    cw=pd.Series(w,index=c.index).groupby(c.s1_id.values).cumsum().values - w + 1
    out=[f"d={d}:"]
    for K in [10,20,30,40,50]:
        out.append(f"R@{K} {c.label[cw<=K].sum()/ntrue:.4f}")
    print(" ".join(out))
