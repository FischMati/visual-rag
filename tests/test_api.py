"""
Integration tests for the Visual RAG API endpoints.

Uses httpx AsyncClient with the FastAPI app. The SentenceTransformer
model is mocked so tests run without downloading ML models.
"""

import pytest
from httpx import AsyncClient


# ── Health check ─────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_health_check(async_client: AsyncClient):
    """GET /api/health returns 200 with status ok."""
    resp = await async_client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


# ── Upload: success path ────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_upload_txt_file(async_client: AsyncClient, sample_text_bytes: bytes):
    """POST /api/upload with a valid .txt file returns 200 with expected keys."""
    resp = await async_client.post(
        "/api/upload",
        files={"file": ("notes.txt", sample_text_bytes, "text/plain")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "chunks" in data
    assert "edges" in data
    assert "metadata" in data
    assert len(data["chunks"]) > 0


@pytest.mark.asyncio
async def test_upload_response_structure(async_client: AsyncClient, sample_text_bytes: bytes):
    """Each chunk has id, text, position (x, y, z), and cluster_label."""
    resp = await async_client.post(
        "/api/upload",
        files={"file": ("doc.txt", sample_text_bytes, "text/plain")},
    )
    assert resp.status_code == 200
    data = resp.json()

    for chunk in data["chunks"]:
        assert "id" in chunk
        assert "text" in chunk
        assert "position" in chunk
        pos = chunk["position"]
        assert all(k in pos for k in ("x", "y", "z"))
        assert all(isinstance(pos[k], (int, float)) for k in ("x", "y", "z"))
        assert "cluster_label" in chunk


@pytest.mark.asyncio
async def test_upload_response_edges(async_client: AsyncClient, sample_text_bytes: bytes):
    """Edges contain source, target, and similarity."""
    resp = await async_client.post(
        "/api/upload",
        files={"file": ("doc.txt", sample_text_bytes, "text/plain")},
    )
    assert resp.status_code == 200
    data = resp.json()

    for edge in data["edges"]:
        assert "source" in edge
        assert "target" in edge
        assert "similarity" in edge
        assert isinstance(edge["source"], int)
        assert isinstance(edge["target"], int)
        assert isinstance(edge["similarity"], (int, float))


@pytest.mark.asyncio
async def test_upload_response_metadata(async_client: AsyncClient, sample_text_bytes: bytes):
    """Metadata includes filename, total_chunks, model_used, reduction_method."""
    resp = await async_client.post(
        "/api/upload",
        files={"file": ("report.txt", sample_text_bytes, "text/plain")},
    )
    assert resp.status_code == 200
    meta = resp.json()["metadata"]

    assert meta["filename"] == "report.txt"
    assert isinstance(meta["total_chunks"], int)
    assert meta["total_chunks"] > 0
    assert meta["model_used"] == "all-MiniLM-L6-v2"
    assert meta["reduction_method"] == "pca"


# ── Upload: error paths ─────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_upload_unsupported_file(async_client: AsyncClient):
    """POST /api/upload with a .docx file returns 400."""
    resp = await async_client.post(
        "/api/upload",
        files={"file": ("report.docx", b"fake content", "application/octet-stream")},
    )
    assert resp.status_code == 400
    assert "unsupported" in resp.json()["detail"].lower()


@pytest.mark.asyncio
async def test_upload_empty_txt(async_client: AsyncClient, empty_text_bytes: bytes):
    """POST /api/upload with an empty .txt file returns 400."""
    resp = await async_client.post(
        "/api/upload",
        files={"file": ("empty.txt", empty_text_bytes, "text/plain")},
    )
    assert resp.status_code == 400
