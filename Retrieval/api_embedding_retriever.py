"""Dense Vector retrieval via an OpenAI-compatible embeddings API (e.g. OpenRouter)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

API_MODELS = {
    "text-embedding-3-small": "openai/text-embedding-3-small",
    "text-embedding-3-large": "openai/text-embedding-3-large",
}


class APIEmbeddingRetriever:
    """Embed chunks through an OpenAI-compatible embeddings endpoint, index with FAISS."""

    def __init__(
        self,
        client,
        size: str = "text-embedding-3-large",
        model_name: str | None = None,
        dimensions: int | None = None,
        batch_size: int = 128,
        max_workers: int = 8,
    ):
        """Args:
        client:      OpenAI-compatible client (e.g. OpenRouter's `OpenAI`).
        size:        One of API_MODELS keys.
        model_name:  Explicit model id; overrides `size`.
        dimensions:  Optional Matryoshka truncation; None = native dim.
        batch_size:  Inputs per request.
        max_workers: Batches embedded in parallel (1 = sequential).
        """
        if model_name is None:
            if size not in API_MODELS:
                raise ValueError(f"size must be one of {list(API_MODELS)}, got {size!r}")
            model_name = API_MODELS[size]
        self.client = client
        self.model_name = model_name
        self.dimensions = dimensions
        self.batch_size = batch_size
        self.max_workers = max_workers
        self.device = "api"
        self._index = None
        self._chunk_id_to_idx: dict[str, int] = {}
        self.chunks: list[dict] = []
        self.embeddings: np.ndarray | None = None
        self._query_cache: dict[str, np.ndarray] = {}

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        """Embed a single batch via one API call."""
        kwargs: dict[str, Any] = {"model": self.model_name, "input": batch}
        if self.dimensions is not None:
            kwargs["dimensions"] = self.dimensions
        resp = self.client.embeddings.create(**kwargs)
        return [item.embedding for item in resp.data]

    def _embed(self, texts: list[str]) -> np.ndarray:
        """Embed texts via batched, thread-parallel API calls; (n, dim) float32 in input order."""
        batches = [texts[i : i + self.batch_size] for i in range(0, len(texts), self.batch_size)]
        if not batches:
            return np.empty((0, 0), dtype=np.float32)

        if self.max_workers <= 1 or len(batches) == 1:
            per_batch = [self._embed_batch(b) for b in batches]
        else:
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                per_batch = list(pool.map(self._embed_batch, batches))

        vectors = [vec for batch_vecs in per_batch for vec in batch_vecs]
        return np.array(vectors, dtype=np.float32)

    def index(self, chunks: list[dict], verbose: bool = True) -> "APIEmbeddingRetriever":
        """Embed all chunks via the API and build a FAISS inner-product index."""
        import faiss

        if not chunks:
            raise ValueError("index() requires a non-empty chunk list.")
        self.chunks = chunks
        self._chunk_id_to_idx = {c["chunk_id"]: i for i, c in enumerate(chunks)}

        if verbose:
            print(f"Embedding {len(chunks)} chunks with {self.model_name} (API)...")

        embs = self._embed([c["content"] for c in chunks])
        faiss.normalize_L2(embs)
        self.embeddings = embs

        dim = embs.shape[1]
        self._index = faiss.IndexFlatIP(dim)
        self._index.add(embs)

        if verbose:
            print(f"Index ready: {self._index.ntotal} vectors, dim={dim}")
        return self

    def fingerprint(self) -> str:
        """Stable hash of (model + dimensions + chunk ids) to detect a stale cache."""
        import hashlib

        h = hashlib.sha1(self.model_name.encode())
        if self.dimensions is not None:
            h.update(f"dim={self.dimensions}".encode())
        for c in self.chunks:
            h.update(c["chunk_id"].encode())
        return h.hexdigest()[:16]

    def save(self, path: str | Path, verbose: bool = True) -> None:
        """Persist the FAISS index + chunks + metadata to a directory."""
        import json
        import faiss

        if self._index is None:
            raise RuntimeError("Nothing to save — call index() first.")
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(path / "index.faiss"))
        meta = {
            "model_name": self.model_name,
            "dimensions": self.dimensions,
            "batch_size": self.batch_size,
            "fingerprint": self.fingerprint(),
            "chunks": self.chunks,
        }
        (path / "meta.json").write_text(json.dumps(meta))
        if verbose:
            print(f"Saved index ({self._index.ntotal} vectors) to {path}")

    @classmethod
    def load(cls, path: str | Path, client, verbose: bool = True) -> "APIEmbeddingRetriever":
        """Reconstruct a retriever from save(). Needs the client for query embedding."""
        import json
        import faiss

        path = Path(path)
        meta = json.loads((path / "meta.json").read_text())
        self = cls(
            client=client,
            model_name=meta["model_name"],
            dimensions=meta.get("dimensions"),
            batch_size=meta.get("batch_size", 128),
        )
        self._index = faiss.read_index(str(path / "index.faiss"))
        self.chunks = meta["chunks"]
        self._chunk_id_to_idx = {c["chunk_id"]: i for i, c in enumerate(self.chunks)}
        self.embeddings = self._index.reconstruct_n(0, self._index.ntotal)
        if verbose:
            print(f"Loaded index ({self._index.ntotal} vectors, {self.model_name}) from {path}")
        return self

    def retrieve(self, query: str, k: int = 5) -> tuple[np.ndarray, np.ndarray]:
        """Return (scores, indices) arrays of length k."""
        if self._index is None:
            raise RuntimeError("Call index() first.")
        q = self._embed_query(query)
        scores, indices = self._index.search(q, k)
        return scores[0], indices[0]

    def _embed_query(self, query: str) -> np.ndarray:
        """Embed and L2-normalize a query, memoized to avoid re-hitting the API."""
        import faiss

        cached = self._query_cache.get(query)
        if cached is not None:
            return cached
        q = self._embed([query])
        faiss.normalize_L2(q)
        self._query_cache[query] = q
        return q

    def evaluate(self, questions: list[dict], k: int = 5, verbose: bool = False) -> dict[str, Any]:
        """Hit-rate evaluation, mirroring DenseRetriever.evaluate's return shape."""
        results = []
        for q in questions:
            expected_idx = self._chunk_id_to_idx.get(q["chunk_id"], -1)
            scores, indices = self.retrieve(q["question"], k=k)
            retrieved = indices.tolist()
            hit = expected_idx in retrieved
            rank = retrieved.index(expected_idx) + 1 if hit else -1
            results.append(
                {
                    "question": q["question"],
                    "expected_chunk_id": q["chunk_id"],
                    "hit": hit,
                    "rank": rank,
                    "retrieved_indices": retrieved,
                }
            )
            if verbose:
                status = f"HIT rank {rank}" if hit else "MISS"
                print(f"  [{status:10s}] {q['question'][:65]}...")

        hits = sum(1 for r in results if r["hit"])
        n = len(results)
        return {
            "method": "api-dense",
            "precision_at_k": hits / n if n else 0.0,
            "recall_at_k": hits / n if n else 0.0,
            "per_query": results,
        }
