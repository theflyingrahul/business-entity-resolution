import pandas as pd, numpy as np, sys
C="data/cache/"
country=sys.argv[1]; n=int(sys.argv[2]); seed=int(sys.argv[3])
sp="test"
s1=pd.read_parquet(C+f"norm_v3_{sp}_s1.parquet",columns=["entity_id","business_name","business_address","country"])
s1=s1[s1.country==country].sample(n,random_state=seed)
c=pd.read_parquet(C+f"candidates_keys3_{sp}.parquet",filters=[("s1_id","in",s1.entity_id.tolist())])
rec=pd.concat([pd.read_parquet(C+f"norm_v3_{sp}_{s}.parquet",columns=["entity_id","business_name","business_address"]) for s in ["s2","s3"]]).set_index("entity_id")
sub=pd.read_csv("output/submissions/sub4_rahul_e5.tsv",sep="\t",dtype=str,keep_default_na=False).set_index("source1_entity_id").matched_entity_ids
for _,r in s1.iterrows():
    pred=set(sub.get(r.entity_id,"").split(","))-{""}
    print(f"\n## {r.entity_id} | {r.business_name} | {r.business_address}")
    cc=c[c.s1_id==r.entity_id].sort_values("block_score",ascending=False).head(8)
    ids=list(cc.cand_id)+[p for p in pred if p not in set(cc.cand_id)]
    for cid in ids:
        b=rec.loc[cid]; bs=cc.set_index("cand_id").block_score.get(cid,np.nan)
        print(f"   {'*' if cid in pred else ' '} {cid[:2]} {bs:6.1f} | {b.business_name} | {b.business_address}")
