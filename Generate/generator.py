from __future__ import annotations

from typing import Any

DEFAULT_MODEL = "anthropic/claude-sonnet-4-6"

_PROMPT_TEMPLATE = """You are a precise question-answering assistant. Answer the QUESTION \
using ONLY the CONTEXT below. If the context does not contain enough information to answer, \
reply exactly: "I don't know based on the provided context." Cite the chunks you used by \
their [n] number.

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""


def _normalize_indices(raw: Any) -> list[int]:
    """Map any retriever's return shape to a flat list of chunk indices."""
    if isinstance(raw, tuple):
        return [int(i) for i in raw[1]]
    if raw and isinstance(raw[0], dict):
        return [int(r["chunk_idx"]) for r in raw]
    return [int(i) for i, _ in raw]


def retrieve_context(retriever, question: str, k: int = 5) -> list[dict]:
    chunks = retriever.chunks
    indices = _normalize_indices(retriever.retrieve(question, k=k))
    return [chunks[i] for i in indices if 0 <= i < len(chunks)]


def format_context(chunks: list[dict]) -> str:
    blocks = []
    for i, c in enumerate(chunks, 1):
        page = c.get("page_number", "?")
        modality = c.get("modality", "text")
        blocks.append(f"[{i}] (page {page}, {modality})\n{c['content']}")
    return "\n\n".join(blocks)


def build_prompt(question: str, chunks: list[dict]) -> str:
    """Assemble the grounded answer prompt from a question and its retrieved chunks."""
    return _PROMPT_TEMPLATE.format(context=format_context(chunks), question=question)


def generate_answer(
    question: str,
    chunks: list[dict],
    client,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.0,
    max_tokens: int = 1000,
) -> str:
    prompt = build_prompt(question, chunks)
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content.strip()


def answer_with_rag(
    question: str,
    retriever,
    client,
    model: str = DEFAULT_MODEL,
    k: int = 5,
    **gen_kwargs,
) -> dict[str, Any]:
    chunks = retrieve_context(retriever, question, k=k)
    answer = generate_answer(question, chunks, client, model=model, **gen_kwargs)
    return {"question": question, "answer": answer, "contexts": chunks}
