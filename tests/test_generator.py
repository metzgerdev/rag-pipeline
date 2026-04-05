"""Unit tests for the generation module using mock retriever + client (no network)."""

from types import SimpleNamespace

import numpy as np

from generator import (
    _normalize_indices,
    answer_with_rag,
    build_prompt,
    format_context,
    generate_answer,
    retrieve_context,
)


def _chunks():
    return [
        {"chunk_id": "c0", "content": "Total assets were $2.4 billion at Dec 31, 2022.", "page_number": 61, "modality": "text"},
        {"chunk_id": "c1", "content": "Cash and equivalents were $66,232 thousand.", "page_number": 103, "modality": "table"},
    ]


class _Completions:
    def __init__(self, content):
        self.content = content
        self.last = None

    def create(self, model, messages, **kwargs):
        self.last = SimpleNamespace(model=model, messages=messages, kwargs=kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))])


class FakeClient:
    def __init__(self, content="Total assets were $2.4 billion. [1]"):
        self.completions = _Completions(content)
        self.chat = SimpleNamespace(completions=self.completions)


class FakeRetriever:
    def __init__(self, chunks):
        self.chunks = chunks

    def retrieve(self, query, k=5):
        idx = np.arange(min(k, len(self.chunks)), dtype=np.int64)
        scores = np.linspace(1.0, 0.1, num=len(idx)).astype(np.float32)
        return scores, idx


def test_normalize_indices_all_shapes():
    assert _normalize_indices((np.array([0.9, 0.5]), np.array([3, 7]))) == [3, 7]
    assert _normalize_indices([{"chunk_idx": 5}, {"chunk_idx": 2}]) == [5, 2]
    assert _normalize_indices([(4, 0.9), (1, 0.3)]) == [4, 1]


def test_format_context_numbers_chunks():
    ctx = format_context(_chunks())
    assert "[1]" in ctx and "[2]" in ctx
    assert "page 61" in ctx
    assert "$2.4 billion" in ctx


def test_build_prompt_contains_question_context_and_grounding_instruction():
    prompt = build_prompt("What were total assets?", _chunks())
    assert "What were total assets?" in prompt
    assert "$2.4 billion" in prompt
    assert "ONLY the CONTEXT" in prompt
    assert "I don't know based on the provided context." in prompt


def test_retrieve_context_returns_chunk_dicts():
    r = FakeRetriever(_chunks())
    ctx = retrieve_context(r, "total assets", k=2)
    assert [c["chunk_id"] for c in ctx] == ["c0", "c1"]


class PaddingRetriever:
    """Mimics FAISS returning -1 padding (and an out-of-range index) when k > ntotal."""

    def __init__(self, chunks):
        self.chunks = chunks

    def retrieve(self, query, k=5):
        return np.array([0.9, 0.8, 0.0, 0.0]), np.array([0, 1, -1, 99])


def test_retrieve_context_drops_padding_and_out_of_range_indices():
    r = PaddingRetriever(_chunks())
    ctx = retrieve_context(r, "anything", k=4)
    assert [c["chunk_id"] for c in ctx] == ["c0", "c1"]


def test_generate_answer_calls_model_with_grounded_prompt():
    client = FakeClient(content="Total assets were $2.4 billion. [1]")
    out = generate_answer("What were total assets?", _chunks(), client, model="anthropic/claude-sonnet-4-6")
    assert out == "Total assets were $2.4 billion. [1]"
    assert client.completions.last.model == "anthropic/claude-sonnet-4-6"
    sent = client.completions.last.messages[0]["content"]
    assert "$2.4 billion" in sent and "What were total assets?" in sent


def test_generate_answer_passes_generation_params():
    client = FakeClient()
    generate_answer("q", _chunks(), client, temperature=0.0, max_tokens=512)
    assert client.completions.last.kwargs["temperature"] == 0.0
    assert client.completions.last.kwargs["max_tokens"] == 512


def test_answer_with_rag_end_to_end():
    client = FakeClient(content="Grounded answer [1][2]")
    r = FakeRetriever(_chunks())
    result = answer_with_rag("What were total assets?", r, client, model="anthropic/claude-sonnet-4-6", k=2)
    assert result["question"] == "What were total assets?"
    assert result["answer"] == "Grounded answer [1][2]"
    assert [c["chunk_id"] for c in result["contexts"]] == ["c0", "c1"]
