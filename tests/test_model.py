import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "business_entity_resolution" / "src"))

from er.features import id_to_key, key_to_id  # noqa: E402
from er.metrics import macro_f_beta  # noqa: E402
from er.model import macro_f_beta_arrays, one_s1_per_cand  # noqa: E402


def test_id_keys_round_trip():
    ids = ["S1-965667", "S2-681193310", "S3-11291185"]
    assert key_to_id(id_to_key(ids)) == ids


def test_one_s1_per_cand():
    # candidate 7 is claimed by S1 1 (0.9) and S1 2 (0.4): only S1 1 keeps it
    keep = one_s1_per_cand(np.array([1, 2, 2]), np.array([7, 7, 8]), np.array([0.9, 0.4, 0.5]))
    assert keep.tolist() == [True, False, True]


def test_fast_f05_matches_reference():
    s1 = np.array([1, 1, 1, 2, 3])
    pred = np.array([True, True, False, True, False])
    label = np.array([True, False, True, False, False])
    n_true = pd.Series({1: 2, 2: 0, 3: 1, 4: 0})  # S1 4 has no candidates and no matches
    fast = macro_f_beta_arrays(s1, pred, label, n_true)
    ref = macro_f_beta(
        {"1": {"a", "b"}, "2": {"c"}},
        {"1": {"a", "x"}, "2": set(), "3": {"y"}, "4": set()},
    )
    assert abs(fast - ref) < 1e-9


def test_expected_f_keep():
    from er.model import expected_f_keep

    # S1 1: sure match + a 0.6 extra (not worth it for F0.5); S1 2: lone 0.7 kept; S1 3: lone 0.3 dropped
    s1 = np.array([1, 1, 2, 3])
    keep = expected_f_keep(s1, np.array([10, 11, 12, 13]), np.array([0.99, 0.6, 0.7, 0.3]))
    assert keep.tolist() == [True, False, True, False]
    # a record claimed by two S1s only counts for its best one
    keep = expected_f_keep(np.array([1, 2]), np.array([7, 7]), np.array([0.9, 0.8]))
    assert keep.tolist() == [True, False]


def test_idf_overlap_weights_rare_words():
    from er.features import _idf_overlap, token_idf

    idf = token_idf(["zanderblue main", "main oak", "main pine", "main elm"])
    # same shape, but sharing the rare word covers more of the name than sharing the common one
    jac, cov, miss = _idf_overlap(["zanderblue main", "zanderblue main"], ["zanderblue x", "main x"], idf)
    assert cov[0] > 0.5 > cov[1] and miss[1] > miss[0]
    assert np.isnan(_idf_overlap([""], ["x"], idf)[0][0])


def test_tune_by_country():
    from er.model import tune_by_country
    # US S1 1: true candidate scored 0.9. India S1 2: true 0.5, decoy 0.45; S1 3 has no match, decoy 0.4
    s1 = np.array([1, 2, 2, 3])
    cand = np.array([10, 20, 21, 30])
    prob = np.array([0.9, 0.5, 0.45, 0.4])
    label = np.array([True, True, False, False])
    n_true = pd.Series({1: 1, 2: 1, 3: 0})
    country = pd.Series({1: "US", 2: "India", 3: "India"})
    out = tune_by_country(s1, cand, prob, label, n_true, country).set_index("country")
    assert out.loc["US", "f05"] == 1.0
    assert out.loc["India", "f05"] == 1.0 and 0.45 < out.loc["India", "threshold"] <= 0.5


def test_extra_word_features():
    from er.features import _DROP, _tok_diff
    # decoy adds a word, typo swaps one, legal words don't count
    extra, missing = _tok_diff(["nav hotels pvt ltd", "maure williams"], ["nav hotels holdings ltd", "maure wilblims"],
                               _DROP)
    assert extra.tolist() == [1, 1] and missing.tolist() == [0, 1]


def test_unknown_share_and_initials():
    from er.features import _initials_match, _unknown_share

    vocab = {"modern", "energy", "zander", "blue"}
    u = _unknown_share(["nyladelta", "zander blue", ""], vocab)
    assert u[0] == 1.0 and u[1] == 0.0 and np.isnan(u[2])
    m = _initials_match(["modern energy", "zander blue", "cozy"], ["meprivate", "zblue", "cozygrill"], ["meprivate", "zb blue", "cozy grill"])
    assert m.tolist() == [1, 1, 0]


def test_load_candidates_keys(tmp_path):
    from er.features import load_candidates

    p = tmp_path / "c.parquet"
    pd.DataFrame({"s1_id": ["S1-965667", "S1-965667", "S1-12"], "cand_id": ["S2-681193310", "S3-11291185", "S3-11291185"],
                  "block_score": [3.0, 1.0, 2.0]}).to_parquet(p, index=False)
    c = load_candidates(p)
    assert c.s1_key.tolist() == id_to_key(["S1-12", "S1-965667", "S1-965667"]).tolist()
    assert set(c.cand_key) == set(id_to_key(["S2-681193310", "S3-11291185"]))
    assert c[c.cand_key == id_to_key(["S3-11291185"])[0]].cand_n_s1.tolist() == [2.0, 2.0]
