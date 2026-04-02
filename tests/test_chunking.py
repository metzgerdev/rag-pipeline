"""Unit tests for the pure text chunkers in pdf_parser."""

from pdf_parser import sentence_chunks, sliding_window_chunks


def test_sentence_chunks_short_text_returned_whole():
    text = "A single short sentence."
    assert sentence_chunks(text, max_length=500) == [text]


def test_sentence_chunks_splits_and_respects_max_length():
    sentences = [f"This is test sentence number {i} about chunking behavior." for i in range(20)]
    text = " ".join(sentences)
    chunks = sentence_chunks(text, max_length=200)
    assert len(chunks) > 1
    assert all(c.strip() for c in chunks)
    assert all(len(c) <= 200 for c in chunks)


def test_sliding_window_short_text_returned_whole():
    text = "short"
    assert sliding_window_chunks(text, window=400, stride=200) == [text]


def test_sliding_window_overlap_and_coverage():
    text = "a" * 1000
    chunks = sliding_window_chunks(text, window=400, stride=200)
    assert len(chunks) == 4
    assert all(len(c) == 400 for c in chunks)


def test_sliding_window_newlines_flattened():
    text = "line one\nline two\nline three"
    chunks = sliding_window_chunks(text, window=400, stride=200)
    assert "\n" not in chunks[0]
