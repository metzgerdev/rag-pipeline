from types import SimpleNamespace

from llm_reranker import rerank_with_llm


class _RaisingCompletions:
    def create(self, model, messages, **kwargs):
        raise RuntimeError("simulated API failure")


class RaisingClient:
    def __init__(self):
        self.chat = SimpleNamespace(completions=_RaisingCompletions())


def _chunks(n):
    return [{"page_number": 1, "modality": "text", "content": f"chunk {i}"} for i in range(n)]


def test_fallback_returns_all_candidates_not_just_five():
    candidates = [(i, 1.0 - 0.05 * i) for i in range(8)]
    out = rerank_with_llm("q", candidates, _chunks(8), RaisingClient(), "anthropic/claude-sonnet-4-6")
    assert len(out) == 8
    assert [r["chunk_idx"] for r in out] == list(range(8))


def test_fallback_preserves_chunk_idx_mapping():
    candidates = [(5, 0.9), (2, 0.8), (7, 0.7)]
    out = rerank_with_llm("q", candidates, _chunks(8), RaisingClient(), "model")
    assert [r["chunk_idx"] for r in out] == [5, 2, 7]
