"""Synthetic question generation at three difficulty levels."""

from __future__ import annotations

import random
from typing import Any

import instructor

from models import QAPair


_DIFFICULTY_PROMPTS = {
    "direct": (
        "Generate a specific factual question that can be answered directly "
        "from this content. Use the same terminology and key phrases that appear in the text. "
        "The question should have a clear, specific answer found in the content."
    ),
    "paraphrased": (
        "Generate a question about the same information, but rephrase it using "
        "DIFFERENT words and synonyms. Do NOT reuse the key terms from the text — "
        "describe the concepts in an alternative way. Someone should be able to answer "
        "this from the content, but the question should not share obvious keywords with it."
    ),
    "inferential": (
        "Generate a question that requires UNDERSTANDING or INTERPRETING the content, "
        "not just finding a keyword match. Ask about implications, significance, "
        "comparisons, or 'why' something matters. The answer should be derivable from "
        "the content but the question should not be a simple lookup."
    ),
}

_MODALITY_LABELS = {
    "text": "text passage",
    "table": "table data",
    "image": "figure/chart (OCR-extracted text)",
}


def _build_prompt(chunk: dict, difficulty: str) -> str:
    content = chunk["content"][:500]
    page = chunk["page_number"]
    label = _MODALITY_LABELS.get(chunk["modality"], "content")
    return (
        f"Based on this {label} from page {page} of a document:\n\n"
        f"'{content}'\n\n"
        f"{_DIFFICULTY_PROMPTS[difficulty]}\n\n"
        "For the answer, provide a SHORT excerpt (a phrase or sentence) copied VERBATIM "
        "from the content above. It must appear character-for-character in the content."
    )


def _fallback_question(chunk: dict, difficulty: str) -> str:
    page = chunk["page_number"]
    if difficulty == "direct":
        return f"What specific information is presented on page {page}?"
    if difficulty == "paraphrased":
        return f"How would you describe the main findings shown on page {page}?"
    return f"Why is the information on page {page} significant?"


def sample_chunks(
    chunks: list[dict],
    n: int = 10,
    seed: int | None = None,
) -> list[dict]:
    """Sample chunks proportionally from each modality."""
    rng = random.Random(seed)
    by_modality: dict[str, list[dict]] = {}
    for chunk in chunks:
        by_modality.setdefault(chunk["modality"], []).append(chunk)

    selected: list[dict] = []
    for mod_chunks in by_modality.values():
        proportion = len(mod_chunks) / len(chunks)
        count = min(max(2, int(n * proportion)), len(mod_chunks))
        selected.extend(rng.sample(mod_chunks, count))

    if len(selected) > n:
        selected = rng.sample(selected, n)
    return selected


def _generate_one(chunk: dict, difficulty: str, client, model_name: str) -> dict[str, Any]:
    """Generate one {question, answer} pair of the given difficulty from a chunk."""
    prompt = _build_prompt(chunk, difficulty)
    try:
        pair: QAPair = client.chat.completions.create(
            model=model_name,
            response_model=QAPair,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=250,
            temperature=0.7,
        )
        question = pair.question.strip()
        answer = pair.answer.strip()
        if not question or not answer:
            raise ValueError("empty question or answer")
        if not question.endswith("?"):
            question += "?"

        if answer.lower() not in chunk["content"].lower():
            answer = chunk["content"][:200]
            method = "llm_answer_not_verbatim"
        else:
            method = "llm"
    except Exception:
        question = _fallback_question(chunk, difficulty)
        answer = chunk["content"][:200]
        method = "fallback"

    return {
        "question_id": f"{chunk['chunk_id']}_{difficulty}_q",
        "question": question,
        "chunk_id": chunk["chunk_id"],
        "doc_id": chunk["doc_id"],
        "page_number": chunk["page_number"],
        "modality": chunk["modality"],
        "difficulty": difficulty,
        "expected_answer": answer,
        "generation_method": method,
    }


def generate_questions(
    chunks: list[dict],
    client,
    model_name: str,
    sample_size: int = 10,
    difficulties: list[str] | None = None,
    difficulty_mix: dict[str, int] | None = None,
    seed: int | None = None,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Generate synthetic questions from sampled chunks."""
    if difficulties is None:
        difficulties = ["direct", "paraphrased", "inferential"]

    client = instructor.from_openai(client, mode=instructor.Mode.JSON)

    tasks: list[tuple[dict, str]] = []
    if difficulty_mix:
        rng = random.Random(seed)
        for offset, (difficulty, count) in enumerate(difficulty_mix.items()):
            if count <= 0:
                continue
            picks = sample_chunks(chunks, n=count, seed=None if seed is None else seed + offset)
            while len(picks) < count:
                picks.append(rng.choice(chunks))
            for chunk in picks[:count]:
                tasks.append((chunk, difficulty))
    else:
        selected = sample_chunks(chunks, n=sample_size, seed=seed)
        for chunk in selected:
            for difficulty in difficulties:
                tasks.append((chunk, difficulty))

    questions: list[dict[str, Any]] = []
    for i, (chunk, difficulty) in enumerate(tasks):
        q = _generate_one(chunk, difficulty, client, model_name)
        q["question_id"] = f"{chunk['chunk_id']}_{difficulty}_q{i}"
        questions.append(q)
        if verbose:
            print(
                f"  {i + 1:3d}/{len(tasks)} [{difficulty[:4].upper()}] "
                f"p{chunk['page_number']} {chunk['modality'][:3]}: {q['question'][:60]}..."
            )

    return questions
