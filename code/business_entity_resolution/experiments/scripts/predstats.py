import pandas as pd, numpy as np
C="data/cache/"
s1=pd.read_parquet(C+"norm_v3_test_s1.parquet",columns=["entity_id","country"]).set_index("entity_id").country
for f in ["sub4_rahul_e5.tsv","sub5_rahul_retrained_on_e5matcher.tsv","sub6_e4.tsv","sub3_e2_stage1.tsv"]:
    d=pd.read_csv("output/submissions/"+f,sep="\t",dtype=str,keep_default_na=False)
    d["country"]=d.source1_entity_id.map(s1)
    d["n2"]=d.matched_entity_ids.str.count("S2-"); d["n3"]=d.matched_entity_ids.str.count("S3-")
    g=d.groupby("country").agg(n2=("n2","mean"),n3=("n3","mean"),empty=("n2",lambda x: 0))
    g["empty"]=d.groupby("country").apply(lambda x:((x.n2+x.n3)==0).mean(),include_groups=False)
    print(f); print(g.round(4))
