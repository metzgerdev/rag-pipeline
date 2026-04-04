"""Unit tests for the pure hybrid-retrieval helpers: tokenize + RRF."""

import numpy as np

from hybrid_retriever import reciprocal_rank_fusion, tokenize


def test_tokenize_lowercases_and_strips_punctuation():
    assert tokenize("Hello, WORLD! the of a") == ["hello", "world", "the"]


def test_tokenize_drops_short_tokens():
    assert tokenize("I am ok yes") == ["yes"]


def test_rrf_ranks_items_appearing_in_both_lists_highest():
    dense = np.array([1, 2, 3])
    bm25 = np.array([2, 1, 4])
    scores, indices = reciprocal_rank_fusion(dense, bm25, k=4, rrf_k=60)
    assert set(indices[:2].tolist()) == {1, 2}
    assert list(scores) == sorted(scores, reverse=True)


def test_rrf_respects_k():
    dense = np.array([0, 1, 2, 3, 4])
    bm25 = np.array([4, 3, 2, 1, 0])
    _, indices = reciprocal_rank_fusion(dense, bm25, k=3, rrf_k=60)
    assert len(indices) == 3


def test_rrf_single_list_orders_by_rank():
    dense = np.array([7, 8, 9])
    bm25 = np.array([], dtype=int)
    _, indices = reciprocal_rank_fusion(dense, bm25, k=3, rrf_k=60)
    assert indices.tolist() == [7, 8, 9]
