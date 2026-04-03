import re
from typing import List, Tuple

import numpy as np


def _keyword_tokens(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 2]


def keyword_search(query: str, chunk_texts: List[str], k: int = 5) -> Tuple[List[int], List[int]]:
    q_terms = set(_keyword_tokens(query))
    scored = []
    for i, text in enumerate(chunk_texts):
        tl = text.lower()
        score = sum(1 for t in q_terms if t in tl)
        scored.append((score, i))
    scored.sort(key=lambda x: (-x[0], x[1]))
    top = scored[:k]
    return [s for s, _ in top], [i for _, i in top]


class KeywordRetriever:
    def __init__(self):
        self.model_name = "keyword"
        self.device = "cpu"
        self.chunks: List[dict] = []
        self._chunk_id_to_idx: dict = {}
        self._texts: List[str] = []

    def index(self, chunks: List[dict], verbose: bool = True) -> "KeywordRetriever":
        self.chunks = chunks
        self._chunk_id_to_idx = {c["chunk_id"]: i for i, c in enumerate(chunks)}
        self._texts = [c["content"] for c in chunks]
        if verbose:
            print(f"Keyword index ready: {len(chunks)} chunks")
        return self

    def retrieve(self, query: str, k: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        scores, indices = keyword_search(query, self._texts, k=k)
        return np.array(scores, dtype=np.float32), np.array(indices, dtype=np.int64)

    def evaluate(self, questions: List[dict], k: int = 5, verbose: bool = False) -> dict:
        results = []
        for q in questions:
            expected = self._chunk_id_to_idx.get(q["chunk_id"], -1)
            _, indices = self.retrieve(q["question"], k=k)
            retrieved = [int(i) for i in indices]
            hit = expected in retrieved
            rank = retrieved.index(expected) + 1 if hit else -1
            results.append({"question": q["question"], "hit": hit, "rank": rank, "retrieved_indices": retrieved})
        hits = sum(1 for r in results if r["hit"])
        n = len(results)
        return {
            "method": "keyword",
            "precision_at_k": hits / n if n else 0.0,
            "recall_at_k": hits / n if n else 0.0,
            "per_query": results,
        }
