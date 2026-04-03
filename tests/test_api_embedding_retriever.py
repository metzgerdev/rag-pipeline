"""Unit tests for APIEmbeddingRetriever using a deterministic mock client (no network)."""

from types import SimpleNamespace

import pytest

from api_embedding_retriever import API_MODELS, APIEmbeddingRetriever


def _embed_text(text: str, dim: int = 16) -> list[float]:
    """Deterministic toy embedding: count of letters a..(a+dim-1), so identical text
    yields identical vectors and the matching chunk is the nearest neighbor."""
    text = text.lower()
    return [float(text.count(chr(ord("a") + i))) for i in range(dim)]


class _FakeEmbeddings:
    def __init__(self):
        self.calls = 0

    def create(self, model, input, **kwargs):
        self.calls += 1
        data = [SimpleNamespace(embedding=_embed_text(t)) for t in input]
        return SimpleNamespace(data=data)


class FakeClient:
    def __init__(self):
        self.embeddings = _FakeEmbeddings()


def _chunks():
    return [
        {"chunk_id": "c0", "content": "alpha alpha alpha", "page_number": 1, "modality": "text"},
        {"chunk_id": "c1", "content": "beta beta zzz", "page_number": 1, "modality": "text"},
        {"chunk_id": "c2", "content": "gamma delta", "page_number": 2, "modality": "text"},
    ]


def test_size_validation():
    with pytest.raises(ValueError):
        APIEmbeddingRetriever(FakeClient(), size="not-a-model")


def test_known_model_resolves():
    r = APIEmbeddingRetriever(FakeClient(), size="text-embedding-3-large")
    assert r.model_name == API_MODELS["text-embedding-3-large"]


def test_index_and_retrieve_finds_matching_chunk():
    r = APIEmbeddingRetriever(FakeClient(), size="text-embedding-3-large").index(_chunks(), verbose=False)
    assert r._index.ntotal == 3
    scores, indices = r.retrieve("alpha alpha alpha", k=3)
    assert int(indices[0]) == 0
    assert len(indices) == 3
    assert scores[0] >= scores[1]


def test_batching_covers_all_chunks():
    client = FakeClient()
    r = APIEmbeddingRetriever(client, size="text-embedding-3-large", batch_size=2).index(_chunks(), verbose=False)
    assert client.embeddings.calls == 2
    assert r.embeddings.shape == (3, 16)


def test_fingerprint_changes_with_chunks_and_dimensions():
    base = APIEmbeddingRetriever(FakeClient(), size="text-embedding-3-large")
    base.chunks = _chunks()
    fp1 = base.fingerprint()

    other = APIEmbeddingRetriever(FakeClient(), size="text-embedding-3-large")
    other.chunks = _chunks()[:2]
    assert other.fingerprint() != fp1

    dimd = APIEmbeddingRetriever(FakeClient(), size="text-embedding-3-large", dimensions=256)
    dimd.chunks = _chunks()
    assert dimd.fingerprint() != fp1


def test_query_embedding_is_cached():
    client = FakeClient()
    r = APIEmbeddingRetriever(client, size="text-embedding-3-large").index(_chunks(), verbose=False)
    calls_after_index = client.embeddings.calls
    r.retrieve("alpha alpha alpha", k=2)
    after_first = client.embeddings.calls
    assert after_first == calls_after_index + 1
    r.retrieve("alpha alpha alpha", k=2)
    assert client.embeddings.calls == after_first


def test_index_empty_raises():
    with pytest.raises(ValueError):
        APIEmbeddingRetriever(FakeClient(), size="text-embedding-3-large").index([], verbose=False)


def test_save_load_roundtrip(tmp_path):
    client = FakeClient()
    r = APIEmbeddingRetriever(client, size="text-embedding-3-large").index(_chunks(), verbose=False)
    r.save(tmp_path, verbose=False)

    loaded = APIEmbeddingRetriever.load(tmp_path, client=client, verbose=False)
    assert loaded.model_name == r.model_name
    assert loaded._index.ntotal == 3
    assert loaded._chunk_id_to_idx == r._chunk_id_to_idx
    s1, i1 = loaded.retrieve("alpha alpha alpha", k=3)
    assert int(i1[0]) == 0


def test_evaluate_shape():
    r = APIEmbeddingRetriever(FakeClient(), size="text-embedding-3-large").index(_chunks(), verbose=False)
    qa = [{"question": "alpha alpha alpha", "chunk_id": "c0"}]
    res = r.evaluate(qa, k=3)
    assert res["method"] == "api-dense"
    assert res["precision_at_k"] == 1.0
    assert "per_query" in res
