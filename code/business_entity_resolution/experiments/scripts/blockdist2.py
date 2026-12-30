import pandas as pd, numpy as np
C="data/cache/"
gt=pd.read_csv("data/train/train_ground_truth.tsv",sep="\t",dtype=str,keep_default_na=False)
for sp in ["train","test"]:
    c=pd.read_parquet(C+f"candidates_keys3_{sp}.parquet",columns=["s1_id","block_score"])
    for t in [30,56,100,150,217]:
        n=(c.block_score>=t).groupby(c.s1_id).sum()
        print(sp,f"score>={t}: per S1 {n.mean():.3f}")
