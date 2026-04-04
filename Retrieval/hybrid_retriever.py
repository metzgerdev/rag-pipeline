"""Hybrid retrieval: BM25 + Dense fused with Reciprocal Rank Fusion."""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    from .dense_retriever import DenseRetriever
except ImportError:
    from dense_retriever import DenseRetriever


def tokenize(text: str) -> list[str]:
    """Lowercase whitespace tokenizer with punctuation stripping."""
    strip_chars = ".,!?;:()[]\"'"
    return [w.lower().strip(strip_chars) for w in text.split() if len(w.strip(strip_chars)) > 2]


def reciprocal_rank_fusion(
    dense_indices: np.ndarray,
    bm25_indices: np.ndarray,
    k: int = 5,
    rrf_k: int = 60,
) -> tuple[np.ndarray, np.ndarray]:
    """Merge two ranked lists with RRF. Returns (scores, indices)."""
    rrf: dict[int, float] = {}
    for rank, idx in enumerate(dense_indices):
        rrf[int(idx)] = rrf.get(int(idx), 0.0) + 1.0 / (rrf_k + rank + 1)
    for rank, idx in enumerate(bm25_indices):
        rrf[int(idx)] = rrf.get(int(idx), 0.0) + 1.0 / (rrf_k + rank + 1)

    sorted_items = sorted(rrf.items(), key=lambda x: x[1], reverse=True)[:k]
    return (
        np.array([s for _, s in sorted_items]),
        np.array([i for i, _ in sorted_items]),
    )


class HybridRetriever:
    """BM25 + Dense retrieval fused with Reciprocal Rank Fusion."""

    def __init__(self, dense_retriever: DenseRetriever, rrf_k: int = 60):
        self.dense = dense_retriever
        self.rrf_k = rrf_k
        self._bm25 = None
        self._tokenized: list[list[str]] = []

    @property
    def chunks(self) -> list[dict]:
        return self.dense.chunks

    @property
    def _chunk_id_to_idx(self) -> dict[str, int]:
        return self.dense._chunk_id_to_idx

    def index(self, chunks: list[dict], verbose: bool = True) -> "HybridRetriever":
        from rank_bm25 import BM25Okapi

        self._tokenized = [tokenize(c["content"]) for c in chunks]
        self._bm25 = BM25Okapi(self._tokenized)
        if verbose:
            avg_len = float(np.mean([len(t) for t in self._tokenized]))
            print(f"BM25 index: {len(self._tokenized)} docs, avg {avg_len:.0f} tokens/doc")
        return self

    def _bm25_retrieve(self, query: str, k: int) -> tuple[np.ndarray, np.ndarray]:
        if self._bm25 is None:
            raise RuntimeError("Call index() first.")
        scores = self._bm25.get_scores(tokenize(query))
        top_indices = np.argsort(scores)[::-1][:k]
        return scores[top_indices], top_indices

    def retrieve(self, query: str, k: int = 5, candidate_k: int = 50) -> tuple[np.ndarray, np.ndarray]:
        """Return (rrf_scores, indices) for the top-k results."""
        d_scores, d_indices = self.dense.retrieve(query, k=candidate_k)
        b_scores, b_indices = self._bm25_retrieve(query, k=candidate_k)
        return reciprocal_rank_fusion(d_indices, b_indices, k=k, rrf_k=self.rrf_k)

    def evaluate(
        self,
        questions: list[dict],
        k: int = 5,
        candidate_k: int = 50,
        verbose: bool = False,
    ) -> dict[str, Any]:
        chunks = self.dense.chunks
        chunk_id_to_idx = self.dense._chunk_id_to_idx
        results = []

        for q in questions:
            expected_idx = chunk_id_to_idx.get(q["chunk_id"], -1)

            d_scores, d_indices = self.dense.retrieve(q["question"], k=candidate_k)
            b_scores, b_indices = self._bm25_retrieve(q["question"], k=candidate_k)
            h_scores, h_indices = reciprocal_rank_fusion(d_indices, b_indices, k=k, rrf_k=self.rrf_k)

            d_hit = expected_idx in d_indices[:k].tolist()
            b_hit = expected_idx in b_indices[:k].tolist()
            h_hit = expected_idx in h_indices.tolist()

            pages = {chunks[int(i)]["page_number"] for i in h_indices if 0 <= int(i) < len(chunks)}
            mods = {chunks[int(i)]["modality"] for i in h_indices if 0 <= int(i) < len(chunks)}

            results.append(
                {
                    "question": q["question"],
                    "dense_hit": d_hit,
                    "bm25_hit": b_hit,
                    "hybrid_hit": h_hit,
                    "hybrid_indices": h_indices.tolist(),
                    "diversity_pages": len(pages),
                    "diversity_modalities": len(mods),
                }
            )
            if verbose:
                marks = ("D" if d_hit else " ") + ("B" if b_hit else " ") + ("H" if h_hit else " ")
                print(f"  [{marks}] {q['question'][:65]}...")

        n = len(results)
        hybrid_hits = sum(1 for r in results if r["hybrid_hit"])
        return {
            "method": "hybrid",
            "precision_at_k": hybrid_hits / n if n else 0.0,
            "recall_at_k": hybrid_hits / n if n else 0.0,
            "avg_diversity_pages": float(np.mean([r["diversity_pages"] for r in results])),
            "avg_diversity_modalities": float(np.mean([r["diversity_modalities"] for r in results])),
            "per_query": results,
        }
