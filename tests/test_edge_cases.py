import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "business_entity_resolution" / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from er import edge_cases as E  # noqa: E402


def tags(a, b):
    return {k for k, v in E.pair_tags(a, b).items() if v}


def test_name_cases():
    t = tags(("India Karan Studio Ltd", "Sanap 54 Road, Beed", "India"),
             ("Limited India Karna Stúdio", "Beed, SANAP 54 RD", "India"))
    assert {"name_abbrev", "name_typo", "unicode", "addr_abbrev", "addr_reorder"} <= t
    assert "translit" not in t
    assert "word_order" in tags(("Naon Enterprises Inc", "", "US"), ("Enterprises Naon", "", "US"))
    assert "whitespace" in tags(("Advait Spinners", "", "India"), ("AdvaitSpinners", "", "India"))
    assert "punctuation" in tags(("A.B.C. Traders", "", "India"), ("ABC Traders", "", "India"))
    assert "legal_suffix" in tags(("Tsg Chits Pvt Ltd", "", "India"), ("Tsg Chits", "", "India"))


def test_script_cases_skip_spelling_cases():
    t = tags(("Arihant Builders Private Limited", "11A, Auraiya", "India"),
             ("अरिहंत बिल्डर्स प्राइवेट लिमिटेड", "11A, Auraiya", "India"))
    assert {"translit", "indic", "unit"} <= t
    assert not t & {"name_typo", "legal_suffix", "name_abbrev"}


def test_address_cases():
    t = tags(("X", "12 Main Street, Near City Mall, Pune, Maharashtra", "India"), ("X", "Pune, MH", "India"))
    assert {"addr_part_missing", "landmark", "addr_abbrev"} <= t
    assert "missing_address" in tags(("X", "2 Elm St", "US"), ("X", "", "US"))


def test_report_blocking_and_matcher():
    keys = np.array([1_000000001, 1_000000002, 1_000000003], dtype=np.int64)
    s1_tags = pd.DataFrame({"country": ["US", "US", "India"], "n_true": [2, 0, 1],
                            "zero_matches": [False, True, False]}, index=pd.Index(keys, name="s1_key"))
    pairs = pd.DataFrame({"s1_key": [keys[0], keys[0], keys[2]],
                          "cand_key": [2_000000001, 3_000000001, 2_000000002],
                          "is_s3": [False, True, False], "name_typo": [True, False, False]})
    for c in E.PAIR_CASES - {"name_typo"}:
        pairs[c] = False
    cands = pd.DataFrame({"s1_key": [keys[0], keys[0], keys[1]], "cand_key": [2_000000001, 2_000000009, 2_000000002],
                          "block_score": [2.0, 1.0, 1.0]})
    res = E.report(s1_tags, pairs, cands, pred=np.array([True, False, False]), out=lambda *_: None)
    t = res["cases"].set_index("case")
    assert t.loc["all", "block_recall"] == 1 / 3  # only one of the three true pairs is a candidate
    assert t.loc["name_typo", "match_recall"] == 1.0
    assert t.loc["blocking_miss", "s1"] == 2
    assert t.loc["zero_matches", "f05"] == 1.0  # nothing predicted for the no-match S1


def test_skeleton_matches_transliterations():
    from er.features import skeleton
    assert skeleton("vision power") == skeleton("visn pvr")
    assert skeleton("anand perfect care") == skeleton("anmd prphekt keyr")
    assert skeleton("eastern trading") == skeleton("istrn tredimg")
