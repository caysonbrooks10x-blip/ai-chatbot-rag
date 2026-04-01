"""
Tests for RAG engine module.
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock
from knowledge_base import KnowledgeBase, Document
from rag_engine import RAGEngine, OllamaClient


class TestOllamaClient:
    """Test cases for OllamaClient."""

    @pytest.fixture
    def mock_ollama(self):
        """Create a mock Ollama client."""
        with patch('requests.get') as mock_get:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = {"models": [{"name": "llama2"}]}
            mock_get.return_value = mock_response

            client = OllamaClient(base_url="http://localhost:11434", model="llama2")
            return client

    @patch('requests.post')
    def test_generate_success(self, mock_post, mock_ollama):
        """Test successful text generation."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"response": "Test response"}
        mock_post.return_value = mock_response

        result = mock_ollama.generate("Test prompt")
        assert result == "Test response"
        mock_post.assert_called_once()

    @patch('requests.post')
    def test_generate_with_context(self, mock_post, mock_ollama):
        """Test generation with context."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"response": "Test response"}
        mock_post.return_value = mock_response

        result = mock_ollama.generate("Test prompt", context="Some context")
        assert "Some context" in mock_post.call_args[1]["json"]["prompt"]

    @patch('requests.post')
    def test_generate_connection_error(self, mock_post, mock_ollama):
        """Test handling connection error."""
        import requests
        mock_post.side_effect = requests.exceptions.ConnectionError()

        with pytest.raises(ConnectionError, match="Cannot connect to Ollama"):
            mock_ollama.generate("Test prompt")


class TestRAGEngine:
    """Test cases for RAGEngine."""

    @pytest.fixture
    def sample_kb(self):
        """Create a knowledge base for testing."""
        kb = KnowledgeBase()
        kb.add_document(Document(
            id="doc1",
            title="Pricing Information",
            content="We offer Starter at $29/mo, Professional at $99/mo, Enterprise is custom pricing.",
            category="pricing"
        ))
        kb.add_document(Document(
            id="doc2",
            title="Support Options",
            content="24/7 priority support for Enterprise. Email support for Starter during business hours.",
            category="support"
        ))
        kb.add_document(Document(
            id="doc3",
            title="Security Features",
            content="SOC 2 Type II certified. AES-256 encryption at rest, TLS 1.3 in transit.",
            category="security"
        ))
        return kb

    @pytest.fixture
    def mock_rag_engine(self, sample_kb):
        """Create a RAG engine with mocked components."""
        with patch('rag_engine.EmbeddingsGenerator') as mock_emb:
            mock_emb_instance = Mock()
            mock_emb_instance.encode.return_value = np.random.rand(3, 384).astype('float32')
            mock_emb_instance.model_name = "all-MiniLM-L6-v2"
            mock_emb.return_value = mock_emb_instance

            with patch('rag_engine.OllamaClient') as mock_llm:
                mock_llm_instance = Mock()
                mock_llm_instance.generate.return_value = "Mocked LLM response"
                mock_llm.return_value = mock_llm_instance

                engine = RAGEngine(
                    knowledge_base=sample_kb,
                    embedding_model="all-MiniLM-L6-v2",
                    llm_model="llama2"
                )
                engine.doc_embeddings = np.random.rand(3, 384).astype('float32')

                return engine

    def test_initialization(self, mock_rag_engine):
        """Test RAG engine initialization."""
        assert mock_rag_engine.knowledge_base is not None
        assert len(mock_rag_engine.knowledge_base) == 3

    def test_format_context(self, mock_rag_engine, sample_kb):
        """Test context formatting."""
        docs = [(sample_kb.get_document("doc1"), 0.95)]
        context = mock_rag_engine._format_context(docs)

        assert "Document 1" in context
        assert "Pricing Information" in context
        assert "Relevance" in context

    def test_build_prompt(self, mock_rag_engine):
        """Test prompt building."""
        prompt = mock_rag_engine._build_prompt("What is the pricing?", "Context here")
        assert "Context here" in prompt
        assert "What is the pricing?" in prompt
        assert "business assistant" in prompt.lower()

    def test_build_prompt_without_context(self, mock_rag_engine):
        """Test prompt building without context."""
        prompt = mock_rag_engine._build_prompt("Hello?", "")
        assert "Hello?" in prompt

    @patch('rag_engine.faiss')
    def test_index_documents(self, mock_faiss, sample_kb):
        """Test document indexing."""
        mock_index = Mock()
        mock_faiss.IndexFlatIP.return_value = mock_index
        mock_faiss.return_value = None

        with patch('rag_engine.EmbeddingsGenerator') as mock_emb:
            mock_emb_instance = Mock()
            mock_emb_instance.encode.return_value = np.random.rand(3, 384).astype('float32')
            mock_emb.return_value = mock_emb_instance

            with patch('rag_engine.OllamaClient'):
                engine = RAGEngine(
                    knowledge_base=sample_kb,
                    embedding_model="all-MiniLM-L6-v2"
                )
                engine.doc_embeddings = np.random.rand(3, 384).astype('float32')
                engine._build_faiss_index()

                assert mock_index.add.called

    def test_retrieve_requires_index(self, mock_rag_engine):
        """Test that retrieve works after indexing."""
        with patch.object(mock_rag_engine, 'index_documents') as mock_index:
            mock_rag_engine._indexed = True
            with patch('faiss.IndexFlatIP'):
                results = mock_rag_engine.retrieve("What about pricing?")

                assert isinstance(results, list)

    def test_chat_returns_dict(self, mock_rag_engine):
        """Test that chat returns expected dictionary structure."""
        with patch.object(mock_rag_engine, 'index_documents'):
            mock_rag_engine._indexed = True
            with patch('faiss.IndexFlatIP'):
                result = mock_rag_engine.chat("Test query")

                assert "query" in result
                assert "response" in result
                assert "retrieved_documents" in result
                assert result["query"] == "Test query"


class TestRAGEngineIntegration:
    """Integration tests (require actual services)."""

    @pytest.fixture
    def small_kb(self):
        """Create a small knowledge base."""
        kb = KnowledgeBase()
        kb.add_document(Document(
            id="doc1",
            title="Test",
            content="This is a test document about artificial intelligence.",
            category="tech"
        ))
        return kb

    @pytest.mark.integration
    def test_full_rag_pipeline_mocked(self, small_kb):
        """Test full RAG pipeline with mocked LLM."""
        with patch('rag_engine.EmbeddingsGenerator') as mock_emb:
            mock_emb_instance = Mock()
            mock_emb_instance.encode.return_value = np.random.rand(1, 384).astype('float32')
            mock_emb.return_value = mock_emb_instance

            with patch('rag_engine.OllamaClient') as mock_llm:
                mock_llm_instance = Mock()
                mock_llm_instance.generate.return_value = "AI is artificial intelligence."
                mock_llm.return_value = mock_llm_instance

                engine = RAGEngine(
                    knowledge_base=small_kb,
                    embedding_model="all-MiniLM-L6-v2",
                    llm_model="llama2"
                )
                engine.doc_embeddings = np.random.rand(1, 384).astype('float32')
                engine._indexed = True

                with patch('faiss.IndexFlatIP'):
                    result = engine.chat("What is AI?")

                assert result["response"] == "AI is artificial intelligence."
                assert len(result["retrieved_documents"]) > 0
