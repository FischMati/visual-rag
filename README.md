# Visual RAG - Semantic Similarity 3D Visualizer

Upload a document and visualize the semantic similarity of text chunks as an interactive 3D graph.

## Architecture

- **Frontend**: Vanilla JS + Three.js for 3D graph visualization
- **Backend**: Python FastAPI server with sentence-transformers for embeddings

## Quick Start

### Backend

```bash
cd backend
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```

### Frontend

Open `frontend/index.html` in a browser, or serve with any static file server:

```bash
cd frontend
python -m http.server 5500
```

Then visit `http://localhost:5500`.

## Running Tests

```bash
pip install -r tests/requirements.txt
pytest tests/
```
