"""Dense single-vector retrieval with FAISS. Supports E5 and BGE embedding models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

MODELS = {
    "bge-small": "BAAI/bge-small-en-v1.5",
    "bge-large": "BAAI/bge-large-en-v1.5",
}

PREFIXES = {
    "e5": ("passage: ", "query: "),
    "bge": ("", "Represent this sentence for searching relevant passages: "),
}


def _best_device() -> str:
    """Prefer Apple Silicon MPS, then CUDA, then CPU."""
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class DenseRetriever:
    """Embed chunks with E5 or BGE, index with FAISS IndexFlatIP (cosine similarity)."""

    def __init__(
        self,
        size: str = "bge-large",
        model_name: str | None = None,
        batch_size: int = 64,
        device: str | None = None,
    ):
        """Args:
        size:       One of MODELS keys: "bge-small", "bge-large".
        model_name: Explicit model id; overrides `size`.
        batch_size: Encode batch size.
        device:     torch device; auto-detected (mps>cuda>cpu) if None.
        """
        if model_name is None:
            if size not in MODELS:
                raise ValueError(f"size must be one of {list(MODELS)}, got {size!r}")
            model_name = MODELS[size]
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device or _best_device()
        family = "bge" if "bge" in model_name.lower() else "e5"
        self.passage_prefix, self.query_prefix = PREFIXES[family]
        self._model = None
        self._index = None
        self._chunk_id_to_idx: dict[str, int] = {}
        self.chunks: list[dict] = []
        self.embeddings: np.ndarray | None = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def index(self, chunks: list[dict], verbose: bool = True) -> "DenseRetriever":
        """Embed all chunks and build FAISS index."""
        self.chunks = chunks
        self._chunk_id_to_idx = {c["chunk_id"]: i for i, c in enumerate(chunks)}

        import faiss

        if verbose:
            print(f"Embedding {len(chunks)} chunks with {self.model_name}...")

        texts = [f"{self.passage_prefix}{c['content']}" for c in chunks]
        embs = self.model.encode(texts, batch_size=self.batch_size, show_progress_bar=verbose)
        embs = embs.astype(np.float32)
        faiss.normalize_L2(embs)
        self.embeddings = embs

        dim = embs.shape[1]
        self._index = faiss.IndexFlatIP(dim)
        self._index.add(embs)

        if verbose:
            print(f"Index ready: {self._index.ntotal} vectors, dim={dim}")
        return self

    def fingerprint(self) -> str:
        """Stable hash of (model + chunk ids) to detect a stale cached index."""
        import hashlib

        h = hashlib.sha1(self.model_name.encode())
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
            "batch_size": self.batch_size,
            "fingerprint": self.fingerprint(),
            "chunks": self.chunks,
        }
        (path / "meta.json").write_text(json.dumps(meta))
        if verbose:
            print(f"Saved index ({self._index.ntotal} vectors) to {path}")

    @classmethod
    def load(cls, path: str | Path, device: str | None = None, verbose: bool = True) -> "DenseRetriever":
        """Reconstruct a retriever from save(). The query encoder lazy-loads on first retrieve()."""
        import json
        import faiss

        path = Path(path)
        meta = json.loads((path / "meta.json").read_text())
        self = cls(model_name=meta["model_name"], batch_size=meta.get("batch_size", 64), device=device)
        self._index = faiss.read_index(str(path / "index.faiss"))
        self.chunks = meta["chunks"]
        self._chunk_id_to_idx = {c["chunk_id"]: i for i, c in enumerate(self.chunks)}
        self.embeddings = self._index.reconstruct_n(0, self._index.ntotal)
        if verbose:
            print(f"Loaded index ({self._index.ntotal} vectors, {self.model_name}) from {path}")
        return self

    def retrieve(self, query: str, k: int = 5) -> tuple[np.ndarray, np.ndarray]:
        """Return (scores, indices) arrays of length k."""
        import faiss

        if self._index is None:
            raise RuntimeError("Call index() first.")
        q = self.model.encode([f"{self.query_prefix}{query}"], convert_to_numpy=True).astype(np.float32)
        faiss.normalize_L2(q)
        scores, indices = self._index.search(q, k)
        return scores[0], indices[0]

    def evaluate(
        self,
        questions: list[dict],
        k: int = 5,
        verbose: bool = False,
    ) -> dict[str, Any]:
        """Evaluate hit rate on a list of question dicts (each with 'chunk_id')."""
        results = []
        for q in questions:
            expected_idx = self._chunk_id_to_idx.get(q["chunk_id"], -1)
            scores, indices = self.retrieve(q["question"], k=k)
            retrieved = indices.tolist()
            hit = expected_idx in retrieved
            rank = retrieved.index(expected_idx) + 1 if hit else -1

            pages = {self.chunks[i]["page_number"] for i in retrieved if 0 <= i < len(self.chunks)}
            modalities = {self.chunks[i]["modality"] for i in retrieved if 0 <= i < len(self.chunks)}

            results.append(
                {
                    "question": q["question"],
                    "expected_chunk_id": q["chunk_id"],
                    "hit": hit,
                    "rank": rank,
                    "scores": scores.tolist(),
                    "retrieved_indices": retrieved,
                    "diversity_pages": len(pages),
                    "diversity_modalities": len(modalities),
                }
            )
            if verbose:
                status = f"HIT rank {rank}" if hit else "MISS"
                print(f"  [{status:10s}] {q['question'][:65]}...")

        hits = sum(1 for r in results if r["hit"])
        n = len(results)
        return {
            "method": "dense",
            "precision_at_k": hits / n if n else 0.0,
            "recall_at_k": hits / n if n else 0.0,
            "avg_diversity_pages": float(np.mean([r["diversity_pages"] for r in results])),
            "avg_diversity_modalities": float(np.mean([r["diversity_modalities"] for r in results])),
            "per_query": results,
        }
