"""Pairs of the fused40 dev sets with e6 stage-1 p >= 0.001, for the cross-encoder to score (branch ce-data)."""
import sys
from pathlib import Path
from er.config import REPO_ROOT as ROOT
import numpy as np, pandas as pd
from er import model as M
from er.features import FEATURES, key_to_id
from er.final import exp as E


def main():
    m1, _ = M.load(ROOT / "models/e6")
    for n in ["dev_s2", "dev_val"]:
        X = E.load_feats("candidates_fused40", n)
        p = M.predict(m1, X[FEATURES]); k = p >= 0.001
        d = pd.DataFrame({"s1_id": key_to_id(X.s1_key.values[k]), "cand_id": key_to_id(X.cand_key.values[k]),
                          "p1": p[k].astype(np.float32), "label": X.label.values[k]})
        d.to_parquet(ROOT / f"data/cache/ce/ce_extra_train_fused40_{n}.parquet", index=False)
        print(n, len(X), "kept", len(d))


if __name__ == "__main__":
    main()
