"""LLM-based chain-of-thought reranker over retrieval candidates."""

from __future__ import annotations

import json
from typing import Any


def _build_rerank_prompt(query: str, candidates: list[tuple[int, float]], chunks: list[dict]) -> str:
    n = len(candidates)
    chunk_blocks = []
    for i, (idx, _) in enumerate(candidates):
        chunk = chunks[idx]
        chunk_blocks.append(f"Chunk {i + 1} (page {chunk['page_number']}, {chunk['modality']}):\n{chunk['content'][:600]}")
    chunks_text = "\n\n".join(chunk_blocks)
    return f"""You are a document relevance judge. Given a query and {n} candidate chunks, score EACH chunk's relevance.

QUERY: "{query}"

CHUNKS:
{chunks_text}

SCORING RULES:
- 0.8-1.0: Chunk directly contains the answer or key information the query asks about
- 0.5-0.7: Chunk discusses the same topic but doesn't directly answer the query
- 0.1-0.4: Chunk is only loosely related
- 0.0: Completely irrelevant

IMPORTANT: Score generously — if a chunk contains information that could help answer the query, give it at least 0.5.

Respond in this exact JSON format (include ALL {n} chunks):
{{
    "reranked": [
        {{"chunk": 1, "score": 0.95, "reason": "Directly answers the query about..."}},
        {{"chunk": 2, "score": 0.3, "reason": "Only tangentially related..."}},
        ...
    ]
}}

Return valid JSON only."""


def rerank_with_llm(
    query: str,
    candidates: list[tuple[int, float]],
    chunks: list[dict],
    client,
    model_name: str,
    temperature: float = 0.1,
    max_tokens: int = 2000,
) -> list[dict[str, Any]]:
    """Re-score candidates with an LLM; returns dicts of
    chunk_idx, original_rank, relevance_score, reasoning, original_score."""
    prompt = _build_rerank_prompt(query, candidates, chunks)
    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        text = response.choices[0].message.content.strip()
        j_start = text.find("{")
        j_end = text.rfind("}") + 1
        if j_start == -1 or j_end <= j_start:
            raise ValueError("No JSON in response")
        parsed = json.loads(text[j_start:j_end])
        results = []
        for item in parsed.get("reranked", []):
            chunk_num = item.get("chunk", 1) - 1
            if 0 <= chunk_num < len(candidates):
                orig_idx, orig_score = candidates[chunk_num]
                results.append(
                    {
                        "chunk_idx": orig_idx,
                        "original_rank": chunk_num + 1,
                        "relevance_score": item.get("score", 0.5),
                        "reasoning": item.get("reason", ""),
                        "original_score": orig_score,
                    }
                )
        results.sort(key=lambda x: x["relevance_score"], reverse=True)
        return results
    except Exception as e:
        return [
            {
                "chunk_idx": idx,
                "original_rank": rank + 1,
                "relevance_score": 1.0 - rank * 0.1,
                "reasoning": f"fallback ({e!s:.50})",
                "original_score": score,
            }
            for rank, (idx, score) in enumerate(candidates)
        ]


class LLMReranker:
    """Wrap any retriever with an LLM reranking step."""

    def __init__(self, retriever, client, model_name: str, n_candidates: int = 15):
        self.retriever = retriever
        self.client = client
        self.model_name = model_name
        self.n_candidates = n_candidates

    @property
    def chunks(self) -> list[dict]:
        return self.retriever.chunks

    @property
    def _chunk_id_to_idx(self) -> dict[str, int]:
        return self.retriever._chunk_id_to_idx

    def retrieve(self, query: str, k: int = 5) -> list[dict[str, Any]]:
        """Retrieve candidates then rerank; return top-k reranked results."""
        raw = self.retriever.retrieve(query, k=self.n_candidates)
        if isinstance(raw, tuple):
            scores_arr, indices_arr = raw
            candidates = [(int(i), float(s)) for i, s in zip(indices_arr, scores_arr)]
        else:
            candidates = [(int(i), float(s)) for i, s in raw]

        chunks = self.retriever.chunks
        reranked = rerank_with_llm(query, candidates, chunks, self.client, self.model_name)
        return reranked[:k]

    def evaluate(
        self,
        questions: list[dict],
        k: int = 5,
        verbose: bool = True,
    ) -> dict[str, Any]:
        chunks = self.retriever.chunks
        chunk_id_to_idx = self.retriever._chunk_id_to_idx
        results = []

        for i, q in enumerate(questions):
            expected_idx = chunk_id_to_idx.get(q["chunk_id"], -1)

            raw = self.retriever.retrieve(q["question"], k=self.n_candidates)
            if isinstance(raw, tuple):
                scores_arr, indices_arr = raw
                candidates = [(int(idx), float(s)) for idx, s in zip(indices_arr, scores_arr)]
            else:
                candidates = [(int(i), float(s)) for i, s in raw]

            orig_top5 = [idx for idx, _ in candidates[:k]]
            orig_hit = expected_idx in orig_top5
            orig_rank = orig_top5.index(expected_idx) + 1 if orig_hit else -1

            reranked = rerank_with_llm(q["question"], candidates, chunks, self.client, self.model_name)
            reranked_top5 = [r["chunk_idx"] for r in reranked[:k]]
            reranked_hit = expected_idx in reranked_top5
            reranked_rank = reranked_top5.index(expected_idx) + 1 if reranked_hit else -1

            results.append(
                {
                    "question": q["question"],
                    "original_hit": orig_hit,
                    "original_rank": orig_rank,
                    "reranked_hit": reranked_hit,
                    "reranked_rank": reranked_rank,
                    "top_reasoning": reranked[0]["reasoning"] if reranked else "",
                    "reranked_details": reranked[:k],
                }
            )

            if verbose:
                orig_s = f"rank {orig_rank}" if orig_hit else "MISS"
                rerank_s = f"rank {reranked_rank}" if reranked_hit else "MISS"
                change = ""
                if not orig_hit and reranked_hit:
                    change = " RESCUED"
                elif orig_hit and not reranked_hit:
                    change = " LOST"
                elif orig_hit and reranked_hit and reranked_rank < orig_rank:
                    change = " IMPROVED"
                print(f"  Q{i + 1:2d}: {orig_s:>8s} -> {rerank_s:>8s}{change}  |  {q['question'][:45]}...")

        n = len(results)
        orig_hits = sum(1 for r in results if r["original_hit"])
        reranked_hits = sum(1 for r in results if r["reranked_hit"])
        orig_top1 = sum(1 for r in results if r["original_rank"] == 1)
        reranked_top1 = sum(1 for r in results if r["reranked_rank"] == 1)

        return {
            "method": "reranked",
            "original_top5_hit_rate": orig_hits / n if n else 0.0,
            "reranked_top5_hit_rate": reranked_hits / n if n else 0.0,
            "original_top1_accuracy": orig_top1 / n if n else 0.0,
            "reranked_top1_accuracy": reranked_top1 / n if n else 0.0,
            "per_query": results,
        }
