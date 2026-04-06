"""Unit tests for metrics.evaluate_retrieval (Recall@1, Recall@3, MRR)."""

import pytest

from metrics import QAPair, evaluate_retrieval


def test_perfect_rank_one():
    chunks = ["alpha one", "beta two", "gamma three"]
    qa = [QAPair("q", "alpha")]
    res = evaluate_retrieval(qa, [[0, 1, 2]], chunks)
    assert res.recall_at_1 == 1.0
    assert res.recall_at_3 == 1.0
    assert res.mrr == 1.0
    assert res.failures == []


def test_match_at_rank_two_counts_for_r3_not_r1():
    chunks = ["alpha one", "beta two", "gamma three"]
    qa = [QAPair("q", "gamma")]
    res = evaluate_retrieval(qa, [[0, 2, 1]], chunks)
    assert res.recall_at_1 == 0.0
    assert res.recall_at_3 == 1.0
    assert res.mrr == pytest.approx(0.5)


def test_miss_is_recorded_as_failure():
    chunks = ["alpha one", "beta two"]
    qa = [QAPair("q", "omega")]
    res = evaluate_retrieval(qa, [[0, 1]], chunks)
    assert res.recall_at_1 == 0.0
    assert res.recall_at_3 == 0.0
    assert res.mrr == 0.0
    assert len(res.failures) == 1
    assert res.failures[0]["expected"] == "omega"


def test_matching_is_case_insensitive():
    chunks = ["The Cat Sat On The Mat"]
    res = evaluate_retrieval([QAPair("q", "cat sat")], [[0]], chunks)
    assert res.recall_at_1 == 1.0


def test_aggregates_across_queries():
    chunks = ["alpha one", "beta two", "gamma three"]
    qa = [
        QAPair("a", "alpha"),
        QAPair("b", "gamma"),
        QAPair("c", "omega"),
    ]
    top = [[0, 1, 2], [0, 2, 1], [0, 1, 2]]
    res = evaluate_retrieval(qa, top, chunks)
    assert res.recall_at_1 == pytest.approx(1 / 3)
    assert res.recall_at_3 == pytest.approx(2 / 3)
    assert res.mrr == pytest.approx((1.0 + 0.5) / 3)
    assert len(res.failures) == 1
