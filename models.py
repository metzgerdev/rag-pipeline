"""Pydantic schemas for pipeline data (Chunk, QAPair, QARecord) and configuration
(EmbeddingConfig, RetrievalConfig, PipelineConfig). QAPair doubles as the Instructor
response model for structured QA generation.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

Modality = Literal["text", "table", "image"]
Difficulty = Literal["direct", "paraphrased", "inferential"]
ChunkStrategyName = Literal["sentence", "sliding_window", "semantic"]


class QAPair(BaseModel):
    """A generated question and its verbatim supporting answer (Instructor response_model)."""

    question: str = Field(..., description="A question answerable from the given content.")
    answer: str = Field(
        ...,
        description="A SHORT excerpt copied VERBATIM from the content that answers the question.",
    )


class Chunk(BaseModel):
    """One parsed unit of a document (text passage, table, or figure OCR)."""

    chunk_id: str
    doc_id: str
    content: str
    modality: Modality
    page_number: int = Field(..., ge=1)
    metadata: dict = Field(default_factory=dict)


class QARecord(BaseModel):
    """A generated eval item, aligned to the chunk it was drawn from."""

    question_id: str
    question: str
    chunk_id: str
    doc_id: str
    page_number: int = Field(..., ge=1)
    modality: Modality
    difficulty: Difficulty
    expected_answer: str
    generation_method: str


class EmbeddingConfig(BaseModel):
    """Which embedding model to use and how to run it."""

    name: str
    provider: Literal["local", "api"] = "local"
    dimensions: int | None = Field(default=None, gt=0)
    batch_size: int = Field(default=64, gt=0)


class RetrievalConfig(BaseModel):
    """Retrieval knobs shared across methods."""

    method: Literal["keyword", "dense", "hybrid", "reranked"] = "dense"
    k: int = Field(default=5, gt=0)
    candidate_k: int = Field(default=50, gt=0)
    rrf_k: int = Field(default=60, gt=0)


class PipelineConfig(BaseModel):
    """Top-level configuration the benchmark grid is built from (validated at construction)."""

    chunk_strategy: ChunkStrategyName = "sentence"
    max_chunk_length: int = Field(default=500, gt=0)
    semantic_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    embedding: EmbeddingConfig = Field(default_factory=lambda: EmbeddingConfig(name="BAAI/bge-large-en-v1.5"))
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    sample_size: int = Field(default=10, gt=0)
    difficulties: list[Difficulty] = Field(default_factory=lambda: ["direct", "paraphrased", "inferential"])

    @field_validator("difficulties")
    @classmethod
    def _non_empty(cls, v: list[Difficulty]) -> list[Difficulty]:
        if not v:
            raise ValueError("difficulties must list at least one difficulty level")
        return v
