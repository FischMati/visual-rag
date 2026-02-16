"""
Shared fixtures for the Visual RAG test suite.

Adds the backend directory to sys.path so that backend modules
can be imported directly, and provides reusable test data.
"""

import io
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

# ---------------------------------------------------------------------------
# Make backend importable
# ---------------------------------------------------------------------------
BACKEND_DIR = str(Path(__file__).resolve().parent.parent / "backend")
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)


# ---------------------------------------------------------------------------
# Sample text fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def sample_text() -> str:
    """A short paragraph with enough words to produce multiple chunks."""
    return (
        "Machine learning is a subset of artificial intelligence that focuses "
        "on building systems that learn from data. These systems improve their "
        "performance over time without being explicitly programmed. Deep learning "
        "is a further subset of machine learning that uses neural networks with "
        "many layers. Natural language processing enables computers to understand "
        "human language. Computer vision allows machines to interpret visual data. "
        "Reinforcement learning trains agents through rewards and penalties."
    )


@pytest.fixture
def sample_text_bytes(sample_text: str) -> bytes:
    """UTF-8 encoded bytes of the sample text."""
    return sample_text.encode("utf-8")


@pytest.fixture
def empty_text_bytes() -> bytes:
    """Empty (whitespace-only) text bytes."""
    return b"   \n\t  "


# ---------------------------------------------------------------------------
# Sample PDF fixture (minimal valid PDF via PyPDF2)
# ---------------------------------------------------------------------------
@pytest.fixture
def sample_pdf_bytes() -> bytes:
    """A minimal valid PDF containing a short sentence."""
    from PyPDF2 import PdfWriter
    from PyPDF2.generic import AnnotationBuilder  # noqa: F401

    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)

    # PyPDF2 blank pages have no text — this PDF will trigger the
    # "no extractable text" path, which is useful for the empty-PDF test.
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Sample embeddings fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def sample_embeddings() -> np.ndarray:
    """(10, 384) embedding matrix with deterministic random values.

    Ten samples is enough for KMeans clustering with silhouette scoring
    (requires n_labels < n_samples).
    """
    rng = np.random.RandomState(42)
    return rng.randn(10, 384).astype(np.float32)


@pytest.fixture
def single_embedding() -> np.ndarray:
    """A single (1, 384) embedding."""
    rng = np.random.RandomState(0)
    return rng.randn(1, 384).astype(np.float32)


@pytest.fixture
def two_embeddings() -> np.ndarray:
    """Two (2, 384) embeddings."""
    rng = np.random.RandomState(1)
    return rng.randn(2, 384).astype(np.float32)


# ---------------------------------------------------------------------------
# Mock model helper
# ---------------------------------------------------------------------------
def _make_mock_model(embedding_dim: int = 384):
    """Return a MagicMock that behaves like SentenceTransformer.encode."""
    mock_model = MagicMock()

    def _encode(chunks, **kwargs):
        rng = np.random.RandomState(42)
        return rng.randn(len(chunks), embedding_dim).astype(np.float32)

    mock_model.encode = MagicMock(side_effect=_encode)
    return mock_model


@pytest.fixture
def mock_model():
    """A mock SentenceTransformer model."""
    return _make_mock_model()


# ---------------------------------------------------------------------------
# Async FastAPI test client
# ---------------------------------------------------------------------------
@pytest_asyncio.fixture
async def async_client():
    """httpx AsyncClient wired to the FastAPI app with the model mocked."""
    mock = _make_mock_model()

    with patch("embeddings._model", None), \
         patch("embeddings.get_model", return_value=mock), \
         patch("routes.generate_embeddings", side_effect=lambda chunks: mock.encode(chunks)):
        from app import app

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield client
