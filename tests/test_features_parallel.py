import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "business_entity_resolution" / "src"))

from er.features import pair_features, pair_features_parallel, token_idf  # noqa: E402
from er.normalize import name_core, normalize_frame  # noqa: E402


class FakeRecs:
    def __init__(self, df):
        df = normalize_frame(df, workers=1)
        df["alt_core"] = [name_core(x) if x else "" for x in df.name_alt]
        df["concat"] = df.name_core.str.replace(" ", "", regex=False)
        self.df = df.set_index("key")
        self.idf = token_idf(self.df.name_core, self.df.addr_norm)
        self.name_vocab = {t for x in self.df.name_core for t in x.split()}
        from collections import Counter
        self._cc = Counter(" ".join(sorted(x.split())) for x in self.df.name_core)

    def take(self, keys):
        return self.df.loc[keys]

    @property
    def core_counts(self):
        return self._cc


def test_parallel_matches_serial():
    s1 = FakeRecs(pd.DataFrame({
        "key": [1_000000001, 1_000000002, 1_000000003],
        "business_name": ["Crystal Staffing Solutions LLC", "Zander Blue Co", "Payne Enterprises"],
        "business_address": ["8706 Kentucky Derby Drive, Waxhaw, NC", "9236 Meadowmont View Drive, Charlotte, NC",
                             "3315 Fremont Street, Peoria, IL"],
        "country": ["US"] * 3}))
    c = FakeRecs(pd.DataFrame({
        "key": [2_000000001, 2_000000002, 3_000000003, 3_000000004],
        "business_name": ["LLC Crystal Sttfrifng Solutions", "zanderblue.com", "Payne Énterprises", "Nyladelta"],
        "business_address": ["8706 KENTUCKY DERBY DR, WAXHAW, NC", "Charlotte, 9236 Meadowmont View Dr, NC",
                             "3315 FREMONT ST, PEORIA, IL", "3315 Fremont St, Peoria, Illinois"],
        "country": ["US"] * 4}))
    pairs = pd.DataFrame({
        "s1_key": [1_000000001, 1_000000001, 1_000000002, 1_000000003, 1_000000003],
        "cand_key": [2_000000001, 3_000000004, 2_000000002, 3_000000003, 3_000000004],
        "block_score": [9.0, 2.0, 7.0, 8.0, 5.0], "cand_n_s1": [1.0, 2.0, 1.0, 1.0, 2.0],
        "cand_best_block": [9.0, 5.0, 7.0, 8.0, 5.0]})
    serial = pair_features(pairs, s1, c)
    par = pair_features_parallel(pairs, s1, c, workers=2, chunk=2)
    pd.testing.assert_frame_equal(serial.reset_index(drop=True), par.reset_index(drop=True))
    assert np.isfinite(serial.n_tsr).all()
