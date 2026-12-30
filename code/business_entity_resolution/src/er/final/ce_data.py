"""Pair ids for the cross-encoder (Kaggle GPU). Text is rebuilt there from the raw tsv files.
train: 200k S1s of train buckets 19-79 (no model has seen them): all true matches + top 4 decoys by block score.
dev sets: pairs with stage-1 (models/sub6) p >= 0.001, with p1 and label, for stage 2 and evaluation."""
import sys, zlib
from pathlib import Path
from er.config import REPO_ROOT as ROOT
import numpy as np, pandas as pd
from er import model as M
from er.io import read_ground_truth
from er.config import ground_truth_path
from er.features import FEATURES, key_to_id
from er.split import SALT
from er.final import exp as E


def main():

    OUT = ROOT / "data/cache/ce"
    gt = read_ground_truth(ground_truth_path())
    s1 = pd.read_parquet(ROOT / "data/cache/norm_v3_train_s1.parquet", columns=["entity_id"]).entity_id
    b = np.array([zlib.crc32(f"{SALT}:{i}".encode()) % 100 for i in s1])
    pool = s1[(b >= 19) & (b <= 79)].sample(200_000, random_state=0).tolist()
    c = pd.read_parquet(ROOT / "data/cache/candidates_keys3_train.parquet", filters=[("s1_id", "in", pool)])
    tp = set((a, m) for a in pool for m in gt[a])
    c["label"] = [(a, m) in tp for a, m in zip(c.s1_id, c.cand_id)]
    neg = c[~c.label].sort_values(["s1_id", "block_score"], ascending=[True, False])
    neg = neg[neg.groupby("s1_id").cumcount() < 4]
    pos = pd.DataFrame([(a, m) for a in pool for m in gt[a]], columns=["s1_id", "cand_id"])
    pos["label"] = True
    tr = pd.concat([pos, neg[["s1_id", "cand_id", "label"]]], ignore_index=True).sample(frac=1, random_state=0)
    tr.to_parquet(OUT / "ce_train.parquet", index=False)
    print("train pairs", len(tr), "positives", tr.label.mean().round(3))

    m1, _ = M.load(ROOT / "models/sub6")
    for n in ["dev_s2", "dev_val", "dev_gate"]:
        X = E.load_feats("candidates_keys3", n)
        p = M.predict(m1, X[FEATURES])
        k = p >= 0.001
        d = pd.DataFrame({"s1_id": key_to_id(X.s1_key.values[k]), "cand_id": key_to_id(X.cand_key.values[k]),
                          "p1": p[k].astype(np.float32), "label": X.label.values[k]})
        d.to_parquet(OUT / f"ce_{n}.parquet", index=False)
        band = (d.p1 > 0.01) & (d.p1 < 0.99)
        print(n, "pairs", len(X), "kept", len(d), "band 0.01-0.99", band.sum())


if __name__ == "__main__":
    main()
