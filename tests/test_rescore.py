import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "business_entity_resolution" / "src"))

from er.rescore import _partners, stage2_features  # noqa: E402


def test_partners_other_and_same_source():
    # S1 1 has two S2 (rows 0, 1) and two S3 (rows 2, 3) candidates, S1 2 only S2 ones
    s1 = np.array([1, 1, 1, 1, 2, 2])
    src = np.array([2, 2, 3, 3, 2, 2])
    p = np.array([.9, .2, .5, .8, .3, .6], dtype=np.float32)
    other = _partners(s1, src, p, 2, same=False)
    assert other.tolist() == [[3, 2], [3, 2], [0, 1], [0, 1], [-1, -1], [-1, -1]]
    same = _partners(s1, src, p, 1, same=True)  # never the candidate itself
    assert same[:, 0].tolist() == [1, 0, 3, 2, 5, 4]


class FakeRecords:
    def __init__(self, recs):
        self.recs = recs

    def take(self, keys):
        return pd.DataFrame([self.recs[k] for k in keys], columns=["name_core", "addr_norm", "hnum"])


def test_agreement_with_other_source():
    s2a, s2b, s3a = 2_000000001, 2_000000002, 3_000000001
    recs = FakeRecords({
        s2a: ("acme bakery", "12 main st", "12"),
        s2b: ("zed motors", "90 oak rd", "90"),
        s3a: ("acme bakery", "12 main street", "12"),
    })
    pairs = pd.DataFrame({"s1_key": [1_000000001] * 3, "cand_key": [s2a, s2b, s3a]})
    X = stage2_features(pairs, np.array([0.6, 0.55, 0.9]), recs)
    # the S2 record that agrees with the confident S3 one gets a higher agreement score
    assert X.agree_other[0] > X.agree_other[1]
    assert X.o0_hnum_eq.tolist() == [1, 0, 1]
    assert X.rank_s1.tolist() == [2, 3, 1]
