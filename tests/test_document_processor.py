"""
Unit tests for the document_processor module.

Covers text extraction (PDF/TXT), cleaning, chunking, and the
full process_document pipeline.
"""

import pytest

from document_processor import (
    chunk_text,
    clean_text,
    extract_text_from_pdf,
    extract_text_from_txt,
    process_document,
)


# ── extract_text_from_txt ────────────────────────────────────────────────


class TestExtractTextFromTxt:
    def test_valid(self, sample_text_bytes: bytes):
        """Normal UTF-8 text is decoded correctly."""
        result = extract_text_from_txt(sample_text_bytes)
        assert isinstance(result, str)
        assert len(result) > 0
        assert "Machine learning" in result

    def test_empty_raises(self, empty_text_bytes: bytes):
        """Whitespace-only content raises ValueError."""
        with pytest.raises(ValueError, match="empty"):
            extract_text_from_txt(empty_text_bytes)


# ── extract_text_from_pdf ────────────────────────────────────────────────


class TestExtractTextFromPdf:
    def test_empty_pdf_raises(self, sample_pdf_bytes: bytes):
        """A blank-page PDF with no text raises ValueError."""
        with pytest.raises(ValueError, match="no extractable text"):
            extract_text_from_pdf(sample_pdf_bytes)


# ── clean_text ───────────────────────────────────────────────────────────


class TestCleanText:
    def test_collapses_whitespace(self):
        """Multiple spaces and excessive newlines are collapsed."""
        dirty = "hello   world\n\n\n\nfoo   bar"
        result = clean_text(dirty)
        assert "   " not in result
        # Three+ newlines collapsed to two
        assert "\n\n\n" not in result
        assert "hello world" in result

    def test_strips(self):
        """Leading and trailing whitespace is removed."""
        result = clean_text("   hello world   ")
        assert result == "hello world"


# ── chunk_text ───────────────────────────────────────────────────────────


class TestChunkText:
    def test_basic(self):
        """Produces correct number of chunks with overlap."""
        # 300 words, chunk_size=100, overlap=25 → step=75
        words = [f"word{i}" for i in range(300)]
        text = " ".join(words)
        chunks = chunk_text(text, chunk_size=100, overlap=25)

        # Expected: ceil((300 - 100) / 75) + 1 = ceil(200/75) + 1 = 3 + 1 = 4
        # Actually: start positions 0, 75, 150, 225 → 4 chunks
        assert len(chunks) == 4

        # First chunk should start with word0
        assert chunks[0].startswith("word0")

        # Overlap: last 25 words of chunk 0 should appear in chunk 1
        chunk0_words = chunks[0].split()
        chunk1_words = chunks[1].split()
        overlap_words = set(chunk0_words[-25:]) & set(chunk1_words[:25])
        assert len(overlap_words) == 25

    def test_empty(self):
        """Empty string returns empty list."""
        assert chunk_text("") == []
        assert chunk_text("   ") == []

    def test_small_text(self):
        """Text shorter than chunk_size returns a single chunk."""
        text = "one two three"
        chunks = chunk_text(text, chunk_size=200, overlap=50)
        assert len(chunks) == 1
        assert chunks[0] == "one two three"

    def test_overlap_gte_chunk_size_raises(self):
        """overlap >= chunk_size raises ValueError."""
        with pytest.raises(ValueError, match="overlap"):
            chunk_text("one two three four", chunk_size=2, overlap=2)
        with pytest.raises(ValueError, match="overlap"):
            chunk_text("one two three four", chunk_size=2, overlap=5)


# ── process_document ─────────────────────────────────────────────────────


class TestProcessDocument:
    def test_txt(self, sample_text_bytes: bytes):
        """Full pipeline with a .txt file produces non-empty chunks."""
        chunks = process_document(sample_text_bytes, "notes.txt")
        assert isinstance(chunks, list)
        assert len(chunks) > 0
        assert all(isinstance(c, str) for c in chunks)

    def test_unsupported_raises(self):
        """Unsupported file extension raises ValueError."""
        with pytest.raises(ValueError, match="Unsupported file type"):
            process_document(b"data", "report.docx")

    def test_empty_txt_raises(self, empty_text_bytes: bytes):
        """Empty .txt content raises ValueError."""
        with pytest.raises(ValueError):
            process_document(empty_text_bytes, "empty.txt")
