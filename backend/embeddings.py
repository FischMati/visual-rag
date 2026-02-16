"""
Embeddings module for the Visual RAG backend.

Uses Amazon Bedrock Titan Text Embeddings V2 for vector generation
and Strands Agents with Claude Haiku 4.5 for semantic cluster labeling.
"""

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List

import boto3
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from strands import Agent
from strands.models import BedrockModel

logger = logging.getLogger(__name__)

# Bedrock client (reused across requests)
_bedrock_client = None

EMBEDDING_MODEL_ID = "amazon.titan-embed-text-v2:0"
LLM_MODEL_ID = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
EMBEDDING_DIM = 1024
SIMILARITY_THRESHOLD = 0.3
MAX_CLUSTERS = 8
MIN_CLUSTERS = 2
EMBEDDING_WORKERS = 10


def get_bedrock_client():
    """Return a cached Bedrock Runtime client."""
    global _bedrock_client
    if _bedrock_client is None:
        _bedrock_client = boto3.client("bedrock-runtime")
    return _bedrock_client


def _embed_single(chunk: str, index: int) -> tuple:
    """Embed a single chunk. Returns (index, embedding_vector)."""
    client = get_bedrock_client()
    body = json.dumps({
        "inputText": chunk,
        "dimensions": EMBEDDING_DIM,
        "normalize": True,
    })
    response = client.invoke_model(
        modelId=EMBEDDING_MODEL_ID,
        body=body,
        contentType="application/json",
        accept="application/json",
    )
    result = json.loads(response["body"].read())
    return (index, result["embedding"])


def generate_embeddings(chunks: List[str]) -> np.ndarray:
    """Generate embeddings using Amazon Titan Text Embeddings V2 in parallel.

    Uses a thread pool to make concurrent API calls, significantly
    reducing total time for large documents.

    Args:
        chunks: List of text strings to embed.

    Returns:
        NumPy array of shape (n_chunks, 1024).
    """
    n = len(chunks)
    embeddings = [None] * n

    with ThreadPoolExecutor(max_workers=EMBEDDING_WORKERS) as executor:
        futures = {
            executor.submit(_embed_single, chunk, i): i
            for i, chunk in enumerate(chunks)
        }
        for future in as_completed(futures):
            idx, embedding = future.result()
            embeddings[idx] = embedding

    return np.array(embeddings, dtype=np.float32)


def compute_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Compute pairwise cosine similarity between all embeddings.

    Args:
        embeddings: Array of shape (n_chunks, embedding_dim).

    Returns:
        Symmetric similarity matrix of shape (n_chunks, n_chunks).
    """
    return cosine_similarity(embeddings)


def reduce_to_3d(embeddings: np.ndarray) -> np.ndarray:
    """Reduce high-dimensional embeddings to 3D coordinates using PCA.

    Args:
        embeddings: Array of shape (n_chunks, embedding_dim).

    Returns:
        Array of shape (n_chunks, 3) with PCA-reduced coordinates.
    """
    n_samples = embeddings.shape[0]
    n_components = min(3, n_samples, embeddings.shape[1])
    pca = PCA(n_components=n_components)
    reduced = pca.fit_transform(embeddings)

    if n_components < 3:
        padding = np.zeros((n_samples, 3 - n_components))
        reduced = np.concatenate([reduced, padding], axis=1)

    return reduced


def _get_cluster_indices(labels: np.ndarray) -> dict:
    """Group chunk indices by cluster label."""
    clusters = {}
    for idx, label in enumerate(labels):
        clusters.setdefault(int(label), []).append(idx)
    return clusters


def assign_cluster_labels(embeddings: np.ndarray, chunks: List[str]) -> List[str]:
    """Assign descriptive cluster labels using KMeans + Claude Haiku 4.5.

    Clusters chunks with KMeans, then uses a Strands Agent backed by
    Claude Haiku 4.5 on Bedrock to generate a short semantic description
    for each cluster based on its chunk content.

    Args:
        embeddings: Array of shape (n_chunks, embedding_dim).
        chunks: The original text chunks (used for label generation).

    Returns:
        List of descriptive label strings, one per chunk.
    """
    n_samples = embeddings.shape[0]

    if n_samples < MIN_CLUSTERS:
        return _generate_label_for_chunks(chunks)

    max_k = min(MAX_CLUSTERS, n_samples - 1)

    if max_k < MIN_CLUSTERS:
        return _generate_label_for_chunks(chunks)

    # Find optimal k via silhouette score
    best_k = MIN_CLUSTERS
    best_score = -1.0

    for k in range(MIN_CLUSTERS, max_k + 1):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(embeddings)

        if len(set(labels)) < 2:
            continue

        score = silhouette_score(embeddings, labels)
        if score > best_score:
            best_score = score
            best_k = k

    # Final clustering
    kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    numeric_labels = kmeans.fit_predict(embeddings)

    # Group chunks by cluster and generate descriptive labels in parallel
    cluster_indices = _get_cluster_indices(numeric_labels)
    cluster_descriptions = {}

    with ThreadPoolExecutor(max_workers=min(len(cluster_indices), 5)) as executor:
        futures = {}
        for cluster_id, indices in cluster_indices.items():
            cluster_chunks = [chunks[i] for i in indices]
            futures[executor.submit(_describe_cluster, cluster_chunks)] = cluster_id

        for future in as_completed(futures):
            cluster_id = futures[future]
            cluster_descriptions[cluster_id] = future.result()

    return [cluster_descriptions[label] for label in numeric_labels]


def _generate_label_for_chunks(chunks: List[str]) -> List[str]:
    """Generate a single label for all chunks (fallback for small docs)."""
    description = _describe_cluster(chunks)
    return [description] * len(chunks)


def _describe_cluster(cluster_chunks: List[str]) -> str:
    """Use Strands Agent with Claude Haiku 4.5 to describe a cluster.

    Args:
        cluster_chunks: Text chunks belonging to one cluster.

    Returns:
        A short (2-5 word) semantic description of the cluster.
    """
    # Take a sample of chunks to keep the prompt short
    sample = cluster_chunks[:5]
    combined = "\n---\n".join(sample)

    try:
        model = BedrockModel(
            model_id=LLM_MODEL_ID,
            max_tokens=50,
            temperature=0.1,
        )
        agent = Agent(
            model=model,
            system_prompt=(
                "You are a topic labeler. Given text excerpts from a document cluster, "
                "respond with ONLY a short descriptive label (2-5 words) that captures "
                "the semantic theme. No quotes, no explanation, just the label."
            ),
        )
        response = agent(f"Label this cluster:\n\n{combined}")
        label = str(response).strip().strip('"').strip("'")
        # Truncate if too long
        if len(label) > 50:
            label = label[:47] + "..."
        return label
    except Exception as e:
        logger.warning("Failed to generate cluster label via Bedrock: %s", e)
        return "General Topic"


def build_edges(
    similarity_matrix: np.ndarray, threshold: float = SIMILARITY_THRESHOLD
) -> List[dict]:
    """Build edge list from the similarity matrix, filtering by threshold.

    Only includes edges where similarity >= threshold. Avoids duplicate
    edges and self-loops.

    Args:
        similarity_matrix: Symmetric matrix of shape (n, n).
        threshold: Minimum similarity to include an edge.

    Returns:
        List of dicts with keys: source, target, similarity.
    """
    edges: List[dict] = []
    n = similarity_matrix.shape[0]

    for i in range(n):
        for j in range(i + 1, n):
            sim = float(similarity_matrix[i, j])
            if sim >= threshold:
                edges.append({
                    "source": i,
                    "target": j,
                    "similarity": round(sim, 4),
                })

    return edges


def _summarize_batch(batch: List[str], start_idx: int) -> List[str]:
    """Summarize a batch of chunks with a single Claude call."""
    try:
        model = BedrockModel(
            model_id=LLM_MODEL_ID,
            max_tokens=400,
            temperature=0.1,
        )
        agent = Agent(
            model=model,
            system_prompt=(
                "You are a text summarizer. For each text chunk provided, "
                "generate a single concise sentence (max 15 words) that captures "
                "the key point. Respond with ONLY the summaries, one per line, "
                "numbered like: 1. Summary here\nNo other text."
            ),
        )
        numbered = "\n\n".join(
            f"[Chunk {start_idx + j + 1}]: {text[:500]}"
            for j, text in enumerate(batch)
        )
        response = agent(f"Summarize each chunk in one sentence:\n\n{numbered}")
        raw = str(response).strip()

        lines = [l.strip() for l in raw.split("\n") if l.strip()]
        batch_summaries = []
        for line in lines:
            cleaned = line
            for prefix_len in range(1, 5):
                if len(line) > prefix_len and line[prefix_len] in ".)" and line[:prefix_len].isdigit():
                    cleaned = line[prefix_len + 1:].strip()
                    break
            batch_summaries.append(cleaned)

        while len(batch_summaries) < len(batch):
            batch_summaries.append("No summary available")
        return batch_summaries[:len(batch)]
    except Exception as e:
        logger.warning("Failed to summarize batch starting at %d: %s", start_idx, e)
        return [text[:80] + "…" if len(text) > 80 else text for text in batch]


def summarize_chunks(chunks: List[str]) -> List[str]:
    """Generate a one-line summary for each chunk using Claude Haiku 4.5.

    Processes batches of 10 chunks in parallel for speed.

    Args:
        chunks: List of text chunks to summarize.

    Returns:
        List of summary strings, one per chunk.
    """
    batch_size = 10
    batches = []
    for i in range(0, len(chunks), batch_size):
        batches.append((chunks[i:i + batch_size], i))

    summaries = [None] * len(chunks)

    with ThreadPoolExecutor(max_workers=min(len(batches), 5)) as executor:
        futures = {}
        for batch, start_idx in batches:
            future = executor.submit(_summarize_batch, batch, start_idx)
            futures[future] = start_idx

        for future in as_completed(futures):
            start_idx = futures[future]
            batch_summaries = future.result()
            for j, summary in enumerate(batch_summaries):
                if start_idx + j < len(summaries):
                    summaries[start_idx + j] = summary

    # Fill any gaps
    for i in range(len(summaries)):
        if summaries[i] is None:
            summaries[i] = chunks[i][:80] + "…" if len(chunks[i]) > 80 else chunks[i]

    return summaries
