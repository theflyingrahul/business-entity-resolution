import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "business_entity_resolution" / "src"))

from er.io import write_id_lists  # noqa: E402
from er.metrics import blocking_recall, f_beta, macro_f_beta  # noqa: E402


def test_example_from_problem_statement():
    # predicted 3, truth 2, both correct -> P = 2/3, R = 1 -> 0.714
    assert f_beta(2, 3, 2) == pytest.approx(0.714, abs=1e-3)


def test_singletons():
    assert f_beta(0, 0, 0) == 1.0
    assert f_beta(0, 1, 0) == 0.0


def test_missing_prediction_counts_as_empty():
    truth = {"S1-1": {"S2-1"}, "S1-2": set()}
    assert macro_f_beta({}, truth) == pytest.approx(0.5)
    assert macro_f_beta({"S1-1": {"S2-1"}}, truth) == pytest.approx(1.0)


def test_blocking_recall():
    truth = {"S1-1": {"S2-1", "S3-1"}, "S1-2": set()}
    assert blocking_recall({"S1-1": {"S2-1", "S2-9"}}, truth) == pytest.approx(0.5)


def test_write_id_lists(tmp_path):
    p = write_id_lists({"S1-1": ["S2-1", "S2-1", "S3-4", "S1-9"]}, ["S1-1", "S1-2"], tmp_path / "m.tsv")
    assert p.read_text(encoding="utf-8") == "source1_entity_id\tmatched_entity_ids\nS1-1\tS2-1,S3-4\nS1-2\t\n"


def test_split_is_stable():
    from er.split import split_of
    # these must never change, otherwise everyone's validation numbers stop being comparable
    assert [split_of(f"S1-{i}") for i in range(1, 11)] == ['train', 'train', 'train', 'train', 'train', 'val', 'train', 'train', 'train', 'train']
    ids = [f"S1-{i}" for i in range(20000)]
    val = sum(split_of(i) == "val" for i in ids) / len(ids)
    assert 0.09 < val < 0.11
