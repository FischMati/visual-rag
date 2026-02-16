"""
Document processing module for the Visual RAG backend.

Handles text extraction from PDF and TXT files, text cleaning,
and chunking into overlapping segments for embedding generation.
"""

import re
from typing import List

from PyPDF2 import PdfReader


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract all text content from a PDF file.

    Args:
        file_bytes: Raw bytes of the uploaded PDF file.

    Returns:
        Concatenated text from all pages of the PDF.

    Raises:
        ValueError: If the PDF contains no extractable text.
    """
    import io

    reader = PdfReader(io.BytesIO(file_bytes))
    pages: List[str] = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text)

    full_text = "\n".join(pages)
    if not full_text.strip():
        raise ValueError("PDF contains no extractable text.")
    return full_text


def extract_text_from_txt(file_bytes: bytes) -> str:
    """Extract text content from a plain text file.

    Args:
        file_bytes: Raw bytes of the uploaded TXT file.

    Returns:
        Decoded text content.

    Raises:
        ValueError: If the file is empty.
    """
    text = file_bytes.decode("utf-8", errors="replace")
    if not text.strip():
        raise ValueError("TXT file is empty.")
    return text


def clean_text(text: str) -> str:
    """Normalize and clean raw extracted text.

    Collapses excessive whitespace, removes control characters,
    and strips leading/trailing whitespace.

    Args:
        text: Raw text to clean.

    Returns:
        Cleaned and normalized text.
    """
    # Remove control characters except newlines and tabs
    text = re.sub(r"[^\S \n\t]+", " ", text)
    # Collapse multiple blank lines into one
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Collapse multiple spaces into one
    text = re.sub(r" {2,}", " ", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 200, overlap: int = 50) -> List[str]:
    """Split text into overlapping word-based chunks.

    Args:
        text: The full document text to chunk.
        chunk_size: Target number of words per chunk.
        overlap: Number of overlapping words between consecutive chunks.

    Returns:
        List of text chunks. Each chunk is a string of roughly
        `chunk_size` words, with `overlap` words shared between
        adjacent chunks.
    """
    words = text.split()
    if not words:
        return []

    if overlap >= chunk_size:
        raise ValueError(
            f"overlap ({overlap}) must be less than chunk_size ({chunk_size})"
        )

    chunks: List[str] = []
    step = chunk_size - overlap
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += step

    return chunks


def extract_text(file_bytes: bytes, filename: str) -> str:
    """Extract and clean text from a file.

    Args:
        file_bytes: Raw bytes of the uploaded file.
        filename: Original filename (used to determine file type).

    Returns:
        Cleaned text content.

    Raises:
        ValueError: If the file type is unsupported or text extraction fails.
    """
    lower = filename.lower()
    if lower.endswith(".pdf"):
        raw_text = extract_text_from_pdf(file_bytes)
    elif lower.endswith(".txt"):
        raw_text = extract_text_from_txt(file_bytes)
    else:
        raise ValueError(f"Unsupported file type: {filename}. Only PDF and TXT are supported.")

    return clean_text(raw_text)


def process_document(
    file_bytes: bytes, filename: str, chunk_size: int = 200, overlap: int = 50
) -> List[str]:
    """Full pipeline: extract text from a file, clean it, and chunk it.

    Args:
        file_bytes: Raw bytes of the uploaded file.
        filename: Original filename (used to determine file type).
        chunk_size: Target number of words per chunk.
        overlap: Number of overlapping words between consecutive chunks.

    Returns:
        List of text chunks ready for embedding.

    Raises:
        ValueError: If the file type is unsupported or text extraction fails.
    """
    cleaned = extract_text(file_bytes, filename)
    chunks = chunk_text(cleaned, chunk_size=chunk_size, overlap=overlap)

    if not chunks:
        raise ValueError("Document produced no text chunks after processing.")

    return chunks
