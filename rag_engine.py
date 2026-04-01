"""
RAG Engine module for retrieval-augmented generation.
Combines embeddings, vector search, and LLM generation.
"""

import numpy as np
from typing import List, Dict, Any, Optional, Tuple
import os
import json
import requests

from embeddings import EmbeddingsGenerator
from knowledge_base import KnowledgeBase, Document


class OllamaClient:
    """Client for interacting with Ollama LLM API."""

    def __init__(self, base_url: str = "http://localhost:11434", model: str = "llama2"):
        """
        Initialize Ollama client.

        Args:
            base_url: Base URL for Ollama API.
            model: Model name to use.
        """
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._verify_connection()

    def _verify_connection(self) -> bool:
        """Check if Ollama is running and model is available."""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json().get("models", [])
                model_names = [m.get("name", "") for m in models]
                if any(self.model in name for name in model_names) or not models:
                    return True
                print(f"Warning: Model '{self.model}' not found in Ollama.")
                print(f"Available models: {model_names}")
                return False
        except requests.exceptions.ConnectionError:
            print("Warning: Cannot connect to Ollama. Make sure Ollama is running.")
            print("Run 'ollama serve' to start Ollama, then 'ollama pull llama2' to download a model.")
            return False
        except Exception as e:
            print(f"Warning: Ollama connection check failed: {e}")
            return False
        return False

    def generate(self, prompt: str, context: Optional[str] = None,
                 temperature: float = 0.7, max_tokens: int = 500) -> str:
        """
        Generate text using Ollama.

        Args:
            prompt: The prompt to send.
            context: Optional context to prepend.
            temperature: Generation temperature.
            max_tokens: Maximum tokens to generate.

        Returns:
            Generated text response.
        """
        full_prompt = prompt
        if context:
            full_prompt = f"Context:\n{context}\n\nQuestion: {prompt}\n\nAnswer based on the context above."

        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": full_prompt,
                    "temperature": temperature,
                    "options": {"num_predict": max_tokens},
                    "stream": False
                },
                timeout=60
            )

            if response.status_code == 200:
                return response.json().get("response", "")
            else:
                raise Exception(f"Ollama returned status {response.status_code}: {response.text}")

        except requests.exceptions.ConnectionError:
            raise ConnectionError(
                "Cannot connect to Ollama. Please ensure Ollama is running.\n"
                "Start Ollama with: ollama serve\n"
                "Pull a model with: ollama pull llama2"
            )
        except Exception as e:
            raise Exception(f"Ollama generation failed: {e}")


class RAGEngine:
    """RAG engine combining retrieval and generation."""

    def __init__(self, knowledge_base: KnowledgeBase,
                 embedding_model: str = "all-MiniLM-L6-v2",
                 llm_model: str = "llama2",
                 ollama_url: str = "http://localhost:11434",
                 embedding_cache_dir: Optional[str] = None):
        """
        Initialize RAG engine.

        Args:
            knowledge_base: KnowledgeBase instance with documents.
            embedding_model: Name of embedding model.
            llm_model: Name of Ollama model.
            ollama_url: Ollama API URL.
            embedding_cache_dir: Directory for caching embeddings.
        """
        self.knowledge_base = knowledge_base
        self.embedding_generator = EmbeddingsGenerator(
            model_name=embedding_model,
            cache_folder=embedding_cache_dir
        )
        self.ollama_client = OllamaClient(base_url=ollama_url, model=llm_model)

        self.doc_embeddings: Optional[np.ndarray] = None
        self._indexed = False

    def index_documents(self) -> None:
        """Build FAISS index from document embeddings."""
        if len(self.knowledge_base) == 0:
            raise ValueError("Knowledge base is empty")

        print(f"Indexing {len(self.knowledge_base)} documents...")

        texts = self.knowledge_base.get_document_texts()
        self.doc_embeddings = self.embedding_generator.encode(texts)

        self._build_faiss_index()
        self._indexed = True
        print("Indexing complete")

    def _build_faiss_index(self) -> None:
        """Build FAISS index for efficient similarity search."""
        try:
            import faiss

            dimension = self.doc_embeddings.shape[1]
            self.index = faiss.IndexFlatIP(dimension)

            normalized_embeddings = self.doc_embeddings / np.linalg.norm(
                self.doc_embeddings, axis=1, keepdims=True
            )
            self.index.add(normalized_embeddings.astype('float32'))

        except ImportError:
            raise ImportError(
                "FAISS not installed. Install with: pip install faiss-cpu"
            )

    def retrieve(self, query: str, top_k: int = 3) -> List[Tuple[Document, float]]:
        """
        Retrieve relevant documents for a query.

        Args:
            query: Query text.
            top_k: Number of documents to retrieve.

        Returns:
            List of (Document, similarity_score) tuples.
        """
        if not self._indexed:
            self.index_documents()

        query_embedding = self.embedding_generator.encode(query)
        query_embedding = query_embedding / np.linalg.norm(query_embedding)

        k = min(top_k, len(self.knowledge_base))
        scores, indices = self.index.search(
            query_embedding.reshape(1, -1).astype('float32'), k
        )

        results = []
        documents = self.knowledge_base.get_all_documents()
        for score, idx in zip(scores[0], indices[0]):
            if 0 <= idx < len(documents):
                results.append((documents[idx], float(score)))

        return results

    def generate_response(self, query: str, use_context: bool = True,
                         temperature: float = 0.7, max_tokens: int = 500) -> str:
        """
        Generate response using RAG.

        Args:
            query: User query.
            use_context: Whether to include retrieved context.
            temperature: LLM temperature.
            max_tokens: Maximum tokens to generate.

        Returns:
            Generated response.
        """
        if not self._indexed:
            self.index_documents()

        context = ""
        if use_context:
            retrieved_docs = self.retrieve(query, top_k=3)
            context = self._format_context(retrieved_docs)

        prompt = self._build_prompt(query, context)
        return self.ollama_client.generate(prompt, temperature=temperature, max_tokens=max_tokens)

    def _format_context(self, documents: List[Tuple[Document, float]]) -> str:
        """Format retrieved documents as context string."""
        context_parts = []
        for i, (doc, score) in enumerate(documents, 1):
            context_parts.append(
                f"[Document {i}] {doc.title}\n{doc.content}\n"
                f"(Relevance: {score:.3f})"
            )
        return "\n\n".join(context_parts)

    def _build_prompt(self, query: str, context: str) -> str:
        """Build prompt for the LLM."""
        system_prompt = """You are a helpful business assistant. Answer questions based on the provided context.
If the context doesn't contain relevant information, say so. Be concise and professional.
Only use information from the provided context."""

        if context:
            return f"{system_prompt}\n\nContext:\n{context}\n\nQuestion: {query}\n\nAnswer:"
        else:
            return f"{system_prompt}\n\nQuestion: {query}\n\nAnswer:"

    def chat(self, query: str) -> Dict[str, Any]:
        """
        Full RAG chat: retrieve and generate.

        Args:
            query: User query.

        Returns:
            Dictionary with response and retrieved documents.
        """
        retrieved = self.retrieve(query, top_k=3)
        response = self.generate_response(query, use_context=True)

        return {
            "query": query,
            "response": response,
            "retrieved_documents": [
                {"title": doc.title, "content": doc.content, "score": score}
                for doc, score in retrieved
            ]
        }

    def save_index(self, path: str) -> None:
        """Save FAISS index to disk."""
        if not self._indexed:
            raise ValueError("Index not built yet")

        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        import faiss
        faiss.write_index(self.index, path)

        metadata = {
            "n_documents": len(self.knowledge_base),
            "embedding_model": self.embedding_generator.model_name
        }
        with open(path + ".meta", "w") as f:
            json.dump(metadata, f)

    def load_index(self, path: str) -> None:
        """Load FAISS index from disk."""
        import faiss
        self.index = faiss.read_index(path)
        self._indexed = True
