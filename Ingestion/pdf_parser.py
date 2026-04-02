"""Multi-modal PDF parser: text blocks, tables, and image OCR."""

from __future__ import annotations

import io
import json
import uuid
from pathlib import Path
from typing import Any, Callable, Literal

Backend = Literal["pymupdf", "pdfplumber", "pypdf"]
ChunkStrategy = Callable[[str], list[str]]

_NLTK_READY: bool | None = None


def _ensure_punkt() -> bool:
    """Ensure NLTK's Punkt model is available (downloading once); False if it can't load."""
    global _NLTK_READY
    if _NLTK_READY is not None:
        return _NLTK_READY
    try:
        import nltk

        for resource in ("punkt_tab", "punkt"):
            try:
                nltk.data.find(f"tokenizers/{resource}")
            except LookupError:
                try:
                    nltk.download(resource, quiet=True)
                except Exception:
                    pass
        from nltk.tokenize import sent_tokenize

        sent_tokenize("Warm up. Second one.")
        _NLTK_READY = True
    except Exception:
        _NLTK_READY = False
    return _NLTK_READY


def split_sentences(text: str) -> list[str]:
    """Sentence tokenizer via NLTK Punkt (handles "Dr.", decimals); ". " split fallback offline."""
    text = text.replace("\n", " ").strip()
    if not text:
        return []
    if _ensure_punkt():
        from nltk.tokenize import sent_tokenize

        return [s.strip() for s in sent_tokenize(text) if s.strip()]
    return [s.strip() for s in text.split(". ") if s.strip()]


def sentence_chunks(text: str, max_length: int = 500) -> list[str]:
    """Split at sentence boundaries (NLTK Punkt); no chunk exceeds max_length characters."""
    if len(text) <= max_length:
        return [text]

    chunks: list[str] = []
    current = ""

    for sentence in split_sentences(text):
        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= max_length:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = sentence

    if current:
        chunks.append(current)

    return chunks or [text]


def sliding_window_chunks(text: str, window: int = 400, stride: int = 200) -> list[str]:
    """Fixed-size character sliding window; stride < window gives overlap."""
    text = text.replace("\n", " ")
    if len(text) <= window:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + window
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start += stride

    return [c for c in chunks if c]


_SEMANTIC_MODELS: dict = {}


def _get_semantic_model(model_name: str):
    if model_name not in _SEMANTIC_MODELS:
        import torch
        from sentence_transformers import SentenceTransformer

        device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        _SEMANTIC_MODELS[model_name] = SentenceTransformer(model_name, device=device)
    return _SEMANTIC_MODELS[model_name]


def semantic_chunks(
    text: str,
    model_name: str = "BAAI/bge-small-en-v1.5",
    threshold: float = 0.55,
    max_length: int = 500,
    min_sentences: int = 2,
) -> list[str]:
    """Split where meaning shifts: start a new chunk when neighbour-sentence cosine
    similarity drops below `threshold` or the chunk would exceed `max_length`.
    """
    import numpy as np

    sentences = split_sentences(text)
    if len(sentences) <= min_sentences:
        return [text.strip()] if text.strip() else []

    model = _get_semantic_model(model_name)
    embs = model.encode(sentences, normalize_embeddings=True, convert_to_numpy=True)

    chunks: list[str] = []
    current = [sentences[0]]
    cur_len = len(sentences[0])
    for i in range(1, len(sentences)):
        sim = float(np.dot(embs[i - 1], embs[i]))
        s = sentences[i]
        if sim < threshold or cur_len + len(s) + 1 > max_length:
            chunks.append(" ".join(current).strip())
            current = [s]
            cur_len = len(s)
        else:
            current.append(s)
            cur_len += len(s) + 1

    if current:
        chunks.append(" ".join(current).strip())

    return [c for c in chunks if c]


def _make_chunk(doc_id: str, content: str, modality: str, page_number: int, metadata: dict) -> dict:
    return {
        "chunk_id": str(uuid.uuid4()),
        "doc_id": doc_id,
        "content": content,
        "modality": modality,
        "page_number": page_number,
        "metadata": metadata,
    }


def _parse_pymupdf(
    pdf_path: Path,
    doc_id: str,
    chunk_strategy: ChunkStrategy,
    ocr: bool,
    ocr_reader,
    min_text_length: int,
    min_image_size: int,
    verbose: bool,
) -> list[dict]:
    import fitz

    doc = fitz.open(str(pdf_path))
    chunks: list[dict] = []

    if ocr and ocr_reader is None:
        import easyocr
        import torch

        ocr_reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available())

    for page_num in range(len(doc)):
        page = doc[page_num]

        text = page.get_text("text")
        if text.strip():
            for piece in chunk_strategy(text.strip()):
                if len(piece.strip()) >= min_text_length:
                    chunks.append(
                        _make_chunk(
                            doc_id,
                            piece.strip(),
                            "text",
                            page_num + 1,
                            {"backend": "pymupdf", "extraction_method": "get_text"},
                        )
                    )

        for table_idx, table in enumerate(page.find_tables()):
            table_data = table.extract()
            if not table_data:
                continue
            rows = [" | ".join(str(c).strip() if c else "" for c in row) for row in table_data if any(row)]
            if rows:
                chunks.append(
                    _make_chunk(
                        doc_id,
                        "Table:\n" + "\n".join(rows),
                        "table",
                        page_num + 1,
                        {"backend": "pymupdf", "extraction_method": "find_tables", "table_index": table_idx, "num_rows": len(rows)},
                    )
                )

        if ocr and ocr_reader is not None:
            import numpy as np
            from PIL import Image

            seen: set[int] = set()
            for img_idx, img_info in enumerate(page.get_images(full=True)):
                xref = img_info[0]
                if xref in seen:
                    continue
                seen.add(xref)
                try:
                    base_image = doc.extract_image(xref)
                    if not base_image:
                        continue
                    w, h = base_image.get("width", 0), base_image.get("height", 0)
                    if w < min_image_size or h < min_image_size:
                        continue
                    pil_img = Image.open(io.BytesIO(base_image["image"])).convert("RGB")
                    ocr_results = ocr_reader.readtext(np.array(pil_img))
                    if not ocr_results:
                        continue
                    ocr_text = " ".join(r[1] for r in ocr_results)
                    avg_conf = sum(r[2] for r in ocr_results) / len(ocr_results)
                    if ocr_text.strip():
                        chunks.append(
                            _make_chunk(
                                doc_id,
                                f"[Figure on page {page_num + 1}] Content: {ocr_text.strip()}",
                                "image",
                                page_num + 1,
                                {
                                    "backend": "pymupdf",
                                    "extraction_method": "easyocr",
                                    "image_index": img_idx,
                                    "width": w,
                                    "height": h,
                                    "ocr_confidence": round(avg_conf, 3),
                                },
                            )
                        )
                except Exception:
                    pass

        if verbose:
            print(f"  [pymupdf] Page {page_num + 1}/{len(doc)}", flush=True)

    doc.close()
    return chunks


def _parse_pdfplumber(
    pdf_path: Path,
    doc_id: str,
    chunk_strategy: ChunkStrategy,
    min_text_length: int,
    verbose: bool,
) -> list[dict]:
    import pdfplumber

    chunks: list[dict] = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page_num, page in enumerate(pdf.pages):
            text = page.extract_text(x_tolerance=3, y_tolerance=3) or ""
            if text.strip():
                for piece in chunk_strategy(text.strip()):
                    if len(piece.strip()) >= min_text_length:
                        chunks.append(
                            _make_chunk(
                                doc_id,
                                piece.strip(),
                                "text",
                                page_num + 1,
                                {"backend": "pdfplumber", "extraction_method": "extract_text"},
                            )
                        )

            for table_idx, table in enumerate(page.extract_tables() or []):
                rows = [" | ".join(str(c).strip() if c else "" for c in row) for row in table if any(row)]
                if rows:
                    chunks.append(
                        _make_chunk(
                            doc_id,
                            "Table:\n" + "\n".join(rows),
                            "table",
                            page_num + 1,
                            {
                                "backend": "pdfplumber",
                                "extraction_method": "extract_tables",
                                "table_index": table_idx,
                                "num_rows": len(rows),
                            },
                        )
                    )

            if verbose:
                print(f"  [pdfplumber] Page {page_num + 1}/{len(pdf.pages)}", flush=True)

    return chunks


def _parse_pypdf(
    pdf_path: Path,
    doc_id: str,
    chunk_strategy: ChunkStrategy,
    min_text_length: int,
    verbose: bool,
) -> list[dict]:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    chunks: list[dict] = []

    for page_num, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            for piece in chunk_strategy(text.strip()):
                if len(piece.strip()) >= min_text_length:
                    chunks.append(
                        _make_chunk(
                            doc_id,
                            piece.strip(),
                            "text",
                            page_num + 1,
                            {"backend": "pypdf", "extraction_method": "extract_text"},
                        )
                    )

        if verbose:
            print(f"  [pypdf] Page {page_num + 1}/{len(reader.pages)}", flush=True)

    return chunks


def parse_pdf(
    pdf_path: str | Path,
    backend: Backend = "pymupdf",
    chunk_strategy: ChunkStrategy = sentence_chunks,
    ocr: bool = True,
    ocr_reader=None,
    min_text_length: int = 20,
    min_image_size: int = 100,
    output_path: str | Path | None = None,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Parse a PDF into structured chunks.

    Args:
        pdf_path:       Path to the PDF file.
        backend:        Extraction library: "pymupdf" (default), "pdfplumber", or "pypdf".
        chunk_strategy: Callable (text: str) -> list[str] that splits page text into chunks.
                        Defaults to sentence_chunks. Use functools.partial to bind parameters:
                            partial(sliding_window_chunks, window=400, stride=150)
                        Tables and images are always kept as single chunks regardless of strategy.
        ocr:            Run EasyOCR on embedded images (pymupdf only).
        ocr_reader:     Pre-initialised easyocr.Reader (pymupdf only).
        min_text_length: Discard text fragments shorter than this.
        min_image_size: Discard images smaller than this in either dimension (pymupdf only).
        output_path:    If set, also write the chunks to this path as JSON.
        verbose:        Print per-page progress.
    """
    pdf_path = Path(pdf_path)
    doc_id = str(uuid.uuid4())

    if backend == "pymupdf":
        chunks = _parse_pymupdf(pdf_path, doc_id, chunk_strategy, ocr, ocr_reader, min_text_length, min_image_size, verbose)
    elif backend == "pdfplumber":
        chunks = _parse_pdfplumber(pdf_path, doc_id, chunk_strategy, min_text_length, verbose)
    elif backend == "pypdf":
        chunks = _parse_pypdf(pdf_path, doc_id, chunk_strategy, min_text_length, verbose)
    else:
        raise ValueError(f"Unknown backend {backend!r}. Choose from: 'pymupdf', 'pdfplumber', 'pypdf'")

    if output_path is not None:
        output_path = Path(output_path)
        output_path.write_text(json.dumps(chunks, indent=2))
        if verbose:
            print(f"Wrote {len(chunks)} chunks to {output_path}")

    return chunks
