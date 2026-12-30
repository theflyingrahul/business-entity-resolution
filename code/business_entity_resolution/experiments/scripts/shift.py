import pandas as pd, numpy as np
C="data/cache/"
for sp in ["train","test"]:
    s1=pd.read_parquet(C+f"norm_v3_{sp}_s1.parquet",columns=["entity_id","country"])
    s2=pd.read_parquet(C+f"norm_v3_{sp}_s2.parquet",columns=["country"])
    s3=pd.read_parquet(C+f"norm_v3_{sp}_s3.parquet",columns=["country"])
    t=pd.DataFrame({"s1":s1.country.value_counts(),"s2":s2.country.value_counts(),"s3":s3.country.value_counts()}).fillna(0)
    t["s2_per_s1"]=t.s2/t.s1; t["s3_per_s1"]=t.s3/t.s1
    print(sp); print(t.round(3))
gt=pd.read_csv("data/train/train_ground_truth.tsv",sep="\t",dtype=str,keep_default_na=False)
s1=pd.read_parquet(C+"norm_v3_train_s1.parquet",columns=["entity_id","country"]).set_index("entity_id").country
gt["country"]=gt.source1_entity_id.map(s1)
gt["n2"]=gt.matched_entity_ids.str.count("S2-"); gt["n3"]=gt.matched_entity_ids.str.count("S3-")
print(gt.groupby("country")[["n2","n3"]].mean())
print(gt.groupby("country").apply(lambda d:(d.n2+d.n3==0).mean()))
