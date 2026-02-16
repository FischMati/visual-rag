"""
Unit tests for the embeddings module.

All tests mock the SentenceTransformer model so no ML model
is downloaded during the test run.
"""

from unittest.mock import patch

import numpy as np
import pytest

from embeddings import (
    assign_cluster_labels,
    build_edges,
    compute_similarity_matrix,
    generate_embeddings,
    reduce_to_3d,
)


# ── generate_embeddings ─────────────────────────────────────────────────


class TestGenerateEmbeddings:
    def test_shape(self, mock_model):
        """Returns array of shape (n_chunks, embedding_dim)."""
        chunks = ["hello world", "foo bar", "baz qux"]
        with patch("embeddings.get_model", return_value=mock_model):
            result = generate_embeddings(chunks)

        assert result.shape == (3, 384)
        mock_model.encode.assert_called_once()


# ── compute_similarity_matrix ────────────────────────────────────────────


class TestComputeSimilarityMatrix:
    def test_shape(self, sample_embeddings: np.ndarray):
        """Returns an (n, n) matrix."""
        sim = compute_similarity_matrix(sample_embeddings)
        n = sample_embeddings.shape[0]
        assert sim.shape == (n, n)

    def test_diagonal(self, sample_embeddings: np.ndarray):
        """Diagonal entries are 1.0 (self-similarity)."""
        sim = compute_similarity_matrix(sample_embeddings)
        np.testing.assert_allclose(np.diag(sim), 1.0, atol=1e-5)

    def test_symmetry(self, sample_embeddings: np.ndarray):
        """Matrix is symmetric."""
        sim = compute_similarity_matrix(sample_embeddings)
        np.testing.assert_allclose(sim, sim.T, atol=1e-6)


# ── reduce_to_3d ────────────────────────────────────────────────────────


class TestReduceTo3d:
    def test_shape(self, sample_embeddings: np.ndarray):
        """Returns (n, 3) for normal input."""
        result = reduce_to_3d(sample_embeddings)
        assert result.shape == (sample_embeddings.shape[0], 3)

    def test_single_sample(self, single_embedding: np.ndarray):
        """Handles n=1 by padding to 3 dimensions."""
        result = reduce_to_3d(single_embedding)
        assert result.shape == (1, 3)

    def test_two_samples(self, two_embeddings: np.ndarray):
        """Handles n=2 by padding the missing component."""
        result = reduce_to_3d(two_embeddings)
        assert result.shape == (2, 3)


# ── assign_cluster_labels ───────────────────────────────────────────────


class TestAssignClusterLabels:
    def test_count(self, sample_embeddings: np.ndarray):
        """Returns one label per sample."""
        labels = assign_cluster_labels(sample_embeddings)
        assert len(labels) == sample_embeddings.shape[0]

    def test_format(self, sample_embeddings: np.ndarray):
        """Each label matches 'Topic X' pattern."""
        labels = assign_cluster_labels(sample_embeddings)
        for label in labels:
            assert label.startswith("Topic ")
            letter = label.split()[-1]
            assert letter.isalpha() and letter.isupper()

    def test_single_sample(self, single_embedding: np.ndarray):
        """Single sample gets 'Topic A'."""
        labels = assign_cluster_labels(single_embedding)
        assert labels == ["Topic A"]


# ── build_edges ──────────────────────────────────────────────────────────


class TestBuildEdges:
    def _make_sim_matrix(self) -> np.ndarray:
        """3×3 similarity matrix with known values."""
        return np.array([
            [1.0, 0.5, 0.2],
            [0.5, 1.0, 0.8],
            [0.2, 0.8, 1.0],
        ])

    def test_threshold(self):
        """Only edges with similarity >= threshold are included."""
        sim = self._make_sim_matrix()
        edges = build_edges(sim, threshold=0.3)
        similarities = [e["similarity"] for e in edges]
        assert all(s >= 0.3 for s in similarities)
        # 0.5 and 0.8 pass; 0.2 does not
        assert len(edges) == 2

    def test_no_self_loops(self):
        """No edge has source == target."""
        sim = self._make_sim_matrix()
        edges = build_edges(sim, threshold=0.0)
        for e in edges:
            assert e["source"] != e["target"]

    def test_no_duplicate_edges(self):
        """Each pair (i, j) appears at most once (no (j, i) duplicate)."""
        sim = self._make_sim_matrix()
        edges = build_edges(sim, threshold=0.0)
        pairs = {(e["source"], e["target"]) for e in edges}
        for s, t in pairs:
            assert (t, s) not in pairs

    def test_empty_matrix(self):
        """0×0 matrix returns no edges."""
        sim = np.empty((0, 0))
        assert build_edges(sim) == []
