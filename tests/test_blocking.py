import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "business_entity_resolution" / "src"))

from er.blocking import record_keys  # noqa: E402


def recs(rows):
    return pd.DataFrame(rows, columns=["country", "name_core", "name_alt", "addr_norm", "hnum", "addr_nums"])


def test_keys_survive_typos_and_reordering():
    word_df = {("US", "kentucky"): 3, ("US", "waxhaw"): 5, ("US", "derby"): 9}
    s1 = recs([("US", "crystal staffing solutions", "", "8706 kentucky derby dr waxhaw nc", "8706", "8706")])
    s2 = recs([("US", "crystal sttfrifng solutions", "", "nc waxhaw 8706 kentucky derby dr", "8706", "8706")])
    k1, k2 = set(record_keys(s1, word_df)[1]), set(record_keys(s2, word_df)[1])
    shared = k1 & k2
    assert "US|w|crystal" in shared                 # one name word is enough
    assert "US|nw|8706|kentucky" in shared           # house number + rare word, order doesn't matter
    assert "US|c|crystal solutions staffing" not in shared  # the typo breaks the full-name key


def test_keys_stay_inside_country():
    word_df = {}
    a = set(record_keys(recs([("US", "zander blue", "", "", "", "")]), word_df)[1])
    b = set(record_keys(recs([("India", "zander blue", "", "", "", "")]), word_df)[1])
    assert not a & b


def test_dba_name_gets_keys():
    k = set(record_keys(recs([("US", "korbrixx obsidian", "obsidian llc", "", "", "")]), {})[1])
    assert "US|c|obsidian" in k
