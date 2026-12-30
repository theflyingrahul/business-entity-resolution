import pandas as pd, numpy as np
C="data/cache/"
for sp in ["train","test"]:
    c=pd.read_parquet(C+f"candidates_keys3_{sp}.parquet",columns=["s1_id","block_score"])
    print(sp, len(c), c.s1_id.nunique(), "cands/S1", round(len(c)/c.s1_id.nunique(),1))
    q=c.block_score.quantile([.5,.75,.9,.95,.99]).round(2).tolist(); print(" score quantiles",q)
    for t in [5,8,10,12,15]:
        n=(c.block_score>=t).groupby(c.s1_id).sum()
        print(f"  score>={t}: mean per S1 {n.mean():.2f}")
