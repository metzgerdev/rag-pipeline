"""Unit tests for metrics.ir_metrics (Recall/Precision/MRR/MAP/NDCG @k)."""

import math

import pytest

from metrics import ir_metrics


def test_single_relevant_at_rank_one():
    m = ir_metrics([7, 8, 9, 10, 11], [7], k=5)
    assert m["recall"] == 1.0
    assert m["precision"] == pytest.approx(1 / 5)
    assert m["mrr"] == 1.0
    assert m["map"] == 1.0
    assert m["ndcg"] == 1.0


def test_single_relevant_at_rank_three():
    m = ir_metrics([5, 6, 7, 8, 9], [7], k=5)
    assert m["recall"] == 1.0
    assert m["precision"] == pytest.approx(1 / 5)
    assert m["mrr"] == pytest.approx(1 / 3)
    assert m["map"] == pytest.approx(1 / 3)
    assert m["ndcg"] == pytest.approx(1 / math.log2(4))


def test_miss_is_all_zero():
    m = ir_metrics([1, 2, 3], [99], k=3)
    assert m == {"recall": 0.0, "precision": 0.0, "mrr": 0.0, "map": 0.0, "ndcg": 0.0}


def test_relevant_outside_cutoff_is_zero():
    m = ir_metrics([1, 2, 3, 4, 5], [5], k=3)
    assert m["recall"] == 0.0
    assert m["mrr"] == 0.0


def test_multiple_relevant_map_differs_from_mrr():
    m = ir_metrics([1, 2, 3, 4], [1, 4], k=4)
    assert m["recall"] == 1.0
    assert m["precision"] == pytest.approx(2 / 4)
    assert m["mrr"] == 1.0
    assert m["map"] == pytest.approx((1 / 1 + 2 / 4) / 2)
    dcg = 1 / math.log2(2) + 1 / math.log2(5)
    idcg = 1 / math.log2(2) + 1 / math.log2(3)
    assert m["ndcg"] == pytest.approx(dcg / idcg)


def test_no_relevant_returns_zeros():
    assert ir_metrics([1, 2, 3], [], k=3)["ndcg"] == 0.0


def test_negative_relevant_index_treated_as_missing():
    assert ir_metrics([0, 1, 2], [-1], k=3)["recall"] == 0.0
