"""
Embeddings module for RAG chatbot.
Generates vector embeddings using sentence-transformers.
"""

import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Optional
import os


class EmbeddingsGenerator:
    """Generates text embeddings using sentence-transformers."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", cache_folder: Optional[str] = None):
        """
        Initialize the embeddings generator.

        Args:
            model_name: Name of the sentence-transformers model to use.
            cache_folder: Optional folder to cache models.
        """
        self.model_name = model_name
        self.cache_folder = cache_folder or os.path.expanduser("~/.cache/huggingface")
        self.model = None
        self._load_model()

    def _load_model(self) -> None:
        """Load the sentence-transformers model."""
        print(f"Loading embedding model: {self.model_name}")
        self.model = SentenceTransformer(self.model_name, cache_folder=self.cache_folder)
        print("Embedding model loaded successfully")

    def encode(self, texts: List[str], normalize: bool = True) -> np.ndarray:
        """
        Encode texts into vector embeddings.

        Args:
            texts: List of text strings to encode.
            normalize: Whether to normalize embeddings to unit length.

        Returns:
            NumPy array of embeddings with shape (n_texts, embedding_dim).
        """
        if isinstance(texts, str):
            texts = [texts]

        embeddings = self.model.encode(
            texts,
            normalize_embeddings=normalize,
            show_progress_bar=len(texts) > 10
        )

        return embeddings

    def get_embedding_dimension(self) -> int:
        """Get the dimension of the embedding vectors."""
        return self.model.get_sentence_embedding_dimension()

    @classmethod
    def download_model(cls, model_name: str = "all-MiniLM-L6-v2") -> str:
        """
        Pre-download a model for offline use.

        Args:
            model_name: Name of the model to download.

        Returns:
            Path where the model is cached.
        """
        print(f"Downloading model: {model_name}")
        model = SentenceTransformer(model_name)
        cache_path = model.tokenizer.name_or_path
        print(f"Model downloaded to: {cache_path}")
        return cache_path
