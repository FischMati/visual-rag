"""
Visual RAG Backend — FastAPI Application

A local application that processes uploaded documents (PDF/TXT),
generates sentence embeddings, computes semantic similarity, and
provides 3D coordinates for interactive graph visualization.

Run with:
    uvicorn app:app --reload --port 8000
"""

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from routes import router

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

app = FastAPI(
    title="Visual RAG API",
    description="Upload documents, extract chunks, generate embeddings, "
    "and visualize semantic similarity in 3D.",
    version="1.0.0",
)

# CORS — allow all origins for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount API routes
app.include_router(router)

# Serve frontend static files
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
async def serve_index():
    """Serve the frontend index.html at the root URL."""
    return FileResponse(str(FRONTEND_DIR / "index.html"))
