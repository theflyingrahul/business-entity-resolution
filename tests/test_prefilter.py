import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "business_entity_resolution" / "src"))

from er.prefilter import batches_by_s1, make_features, score_columns, top_k  # noqa: E402


def small_file(tmp_path, sort=True):
    df = pd.DataFrame({
        "s1_id": ["S1-1"] * 3 + ["S1-2"] * 4 + ["S1-3"] * 2,
        "cand_id": [f"S2-{i}" for i in range(9)],
        "bm25": [9, 5, 1, 7, 7, 2, np.nan, 3, 4],
        "dense": [0.9, 0.8, 0.1, 0.5, 0.6, 0.2, 0.3, np.nan, 0.7],
    })
    if not sort:
        df = df.iloc[[0, 3, 1, 4, 2, 5, 6, 7, 8]]  # S1-1 and S1-2 rows mixed
    p = tmp_path / "c_train.parquet"
    df.to_parquet(p, index=False, row_group_size=2)
    return p


def test_batches_never_split_an_s1(tmp_path):
    p = small_file(tmp_path)
    cols = score_columns(p)
    assert cols == ["bm25", "dense"]
    seen = [set(b.s1_id) for b in batches_by_s1(p, cols, batch_rows=2)]
    flat = [s for b in seen for s in b]
    assert sorted(flat) == ["S1-1", "S1-2", "S1-3"]  # each S1 in exactly one batch


def test_mixed_file_fails(tmp_path):
    p = small_file(tmp_path, sort=False)
    with pytest.raises(ValueError):
        list(batches_by_s1(p, ["bm25", "dense"], batch_rows=4))


def test_features_and_top_k(tmp_path):
    df = pd.read_parquet(small_file(tmp_path))
    X = make_features(df, ["bm25", "dense"])
    assert X.loc[0, "bm25_rank"] == 1 and X.loc[0, "bm25_gap"] == 0
    assert X.loc[6, "n_methods"] == 1
    keep = top_k(df, df.bm25.fillna(0).values, 2)
    assert keep.reshape(-1).tolist() == [True, True, False, True, True, False, False, True, True]
