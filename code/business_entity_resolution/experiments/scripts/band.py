# F0.5 on dev_val if pairs with lo<p<hi were labelled perfectly (ceiling for a better model on the uncertain band)
import pandas as pd, numpy as np
p=pd.read_parquet("scratch/exp/e5/val_pairs.parquet")
f=pd.read_parquet("scratch/exp/e5/val_f.parquet")
import sys; sys.path.insert(0,"code/business_entity_resolution/src")
from er.io import read_ground_truth
from er.config import ground_truth_path
from er.features import key_to_id
gt=read_ground_truth(ground_truth_path())
ids=key_to_id(f.s1_key.values); ntrue=pd.Series([len(gt[i]) for i in ids],index=f.s1_key.values)
def F(pred):
    g=p.assign(pr=pred).groupby("s1_key")
    tp=g.apply(lambda x:(x.pr&x.label).sum(),include_groups=False).reindex(ntrue.index,fill_value=0)
    np_=g.pr.sum().reindex(ntrue.index,fill_value=0)
    prec=np.where(np_>0,tp/np_.clip(lower=1),1.0); rec=np.where(ntrue>0,tp/ntrue.clip(lower=1),1.0)
    f=np.where((np_==0)&(ntrue==0),1.0,np.where(tp==0,0.0,1.25*prec*rec/(0.25*prec+rec+1e-12)))
    return f.mean()
print("current", round(F(p.pred.values),5))
for lo,hi in [(0.3,0.9),(0.1,0.95),(0.03,0.98),(0.01,0.99)]:
    band=(p.prob>lo)&(p.prob<hi)
    pr=np.where(band,p.label,p.pred)
    print(f"perfect on {lo}-{hi}: {F(pr):.5f}  band pairs {band.mean()*100:.2f}% ({band.sum():,}), positives in band {p.label[band].mean():.3f}")
print("perfect matcher:", round(F(p.label.values),5))
