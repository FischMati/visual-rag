"""
API routes for the Visual RAG backend.

Defines the upload, reprocess, and health-check endpoints.
"""

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from document_processor import chunk_text, extract_text
from embeddings import (
    EMBEDDING_MODEL_ID,
    LLM_MODEL_ID,
    assign_cluster_labels,
    build_edges,
    compute_similarity_matrix,
    generate_embeddings,
    reduce_to_3d,
    summarize_chunks,
)

router = APIRouter(prefix="/api")

# In-memory cache for the last uploaded document's extracted text
_document_cache: dict = {}


@router.get("/health")
async def health_check() -> dict:
    """Health check endpoint."""
    return {"status": "ok"}


def _build_graph_response(chunks: list[str], filename: str) -> dict:
    """Shared logic: embed, cluster, summarize, and build the response."""
    embeddings = generate_embeddings(chunks)
    coordinates = reduce_to_3d(embeddings)
    similarity_matrix = compute_similarity_matrix(embeddings)
    cluster_labels = assign_cluster_labels(embeddings, chunks)
    edges = build_edges(similarity_matrix)
    summaries = summarize_chunks(chunks)

    chunk_data = []
    for i, text in enumerate(chunks):
        chunk_data.append({
            "id": i,
            "text": text,
            "summary": summaries[i] if i < len(summaries) else "",
            "position": {
                "x": round(float(coordinates[i, 0]), 4),
                "y": round(float(coordinates[i, 1]), 4),
                "z": round(float(coordinates[i, 2]), 4),
            },
            "cluster_label": cluster_labels[i],
        })

    return {
        "chunks": chunk_data,
        "edges": edges,
        "metadata": {
            "filename": filename,
            "total_chunks": len(chunks),
            "model_used": f"{EMBEDDING_MODEL_ID} + {LLM_MODEL_ID}",
            "reduction_method": "pca",
        },
    }


@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    chunk_size: int = Form(200),
    overlap: int = Form(50),
) -> dict:
    """Process an uploaded document and return graph data.

    Accepts PDF or TXT files. Extracts text, chunks it with the given
    parameters, generates embeddings, and returns visualization data.
    Caches the extracted text for reprocessing with different chunk settings.
    """
    filename = file.filename or "unknown"

    if not filename.lower().endswith((".pdf", ".txt")):
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Please upload a PDF or TXT file.",
        )

    try:
        file_bytes = await file.read()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read file: {e}")

    try:
        cleaned_text = extract_text(file_bytes, filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Cache the extracted text for reprocessing
    _document_cache["text"] = cleaned_text
    _document_cache["filename"] = filename

    try:
        chunks = chunk_text(cleaned_text, chunk_size=chunk_size, overlap=overlap)
        if not chunks:
            raise ValueError("Document produced no text chunks.")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        return _build_graph_response(chunks, filename)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error during embedding/analysis: {e}",
        )


class ReprocessRequest(BaseModel):
    chunk_size: int = 200
    overlap: int = 50


@router.post("/reprocess")
async def reprocess_document(req: ReprocessRequest) -> dict:
    """Re-chunk and re-analyze the previously uploaded document.

    Uses the cached extracted text so the user doesn't need to
    re-upload the file. Only re-chunks with new parameters.
    """
    if "text" not in _document_cache:
        raise HTTPException(
            status_code=400,
            detail="No document cached. Please upload a document first.",
        )

    try:
        chunks = chunk_text(
            _document_cache["text"],
            chunk_size=req.chunk_size,
            overlap=req.overlap,
        )
        if not chunks:
            raise ValueError("No chunks produced with these settings.")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        return _build_graph_response(chunks, _document_cache["filename"])
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error during embedding/analysis: {e}",
        )
