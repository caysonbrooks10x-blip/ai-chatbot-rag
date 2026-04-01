"""
Tests for embeddings module.
"""

import pytest
import numpy as np
from embeddings import EmbeddingsGenerator


class TestEmbeddingsGenerator:
    """Test cases for EmbeddingsGenerator."""

    @pytest.fixture
    def embeddings(self):
        """Create embeddings generator for testing."""
        return EmbeddingsGenerator(model_name="all-MiniLM-L6-v2")

    def test_initialization(self, embeddings):
        """Test that embeddings generator initializes correctly."""
        assert embeddings.model is not None
        assert embeddings.model_name == "all-MiniLM-L6-v2"

    def test_encode_single_text(self, embeddings):
        """Test encoding a single text."""
        text = "This is a test sentence."
        embedding = embeddings.encode(text)

        assert isinstance(embedding, np.ndarray)
        assert len(embedding.shape) == 1
        assert embedding.shape[0] == 384  # all-MiniLM-L6-v2 dimension

    def test_encode_multiple_texts(self, embeddings):
        """Test encoding multiple texts."""
        texts = [
            "First test sentence.",
            "Second test sentence.",
            "Third test sentence."
        ]
        embeddings_matrix = embeddings.encode(texts)

        assert isinstance(embeddings_matrix, np.ndarray)
        assert embeddings_matrix.shape == (3, 384)

    def test_encode_normalization(self, embeddings):
        """Test that embeddings are normalized."""
        text = "A test sentence for normalization."
        embedding = embeddings.encode(text)

        norm = np.linalg.norm(embedding)
        assert abs(norm - 1.0) < 1e-6

    def test_encode_list_conversion(self, embeddings):
        """Test that string input is converted to list."""
        text = "Single text"
        result = embeddings.encode(text)

        assert isinstance(result, np.ndarray)
        assert len(result.shape) == 1

    def test_get_embedding_dimension(self, embeddings):
        """Test getting embedding dimension."""
        dimension = embeddings.get_embedding_dimension()
        assert dimension == 384

    def test_similarity(self, embeddings):
        """Test that similar texts have higher similarity."""
        text1 = "The customer support team is excellent."
        text2 = "Our support staff provides great service."
        text3 = "The weather today is sunny."

        emb1 = embeddings.encode(text1)
        emb2 = embeddings.encode(text2)
        emb3 = embeddings.encode(text3)

        sim_related = np.dot(emb1, emb2)
        sim_unrelated = np.dot(emb1, emb3)

        assert sim_related > sim_unrelated
