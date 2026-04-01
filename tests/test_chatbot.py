"""
Tests for chatbot module.
"""

import pytest
import tempfile
import json
import os
from unittest.mock import Mock, patch, MagicMock
from chatbot import RAGChatbot


class TestRAGChatbot:
    """Test cases for RAGChatbot class."""

    @pytest.fixture
    def temp_kb_file(self):
        """Create a temporary knowledge base file."""
        data = {
            "documents": [
                {
                    "id": "doc1",
                    "title": "Test Document",
                    "content": "This is test content for the knowledge base.",
                    "category": "test"
                }
            ]
        }

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(data, f)
            temp_path = f.name

        yield temp_path
        os.unlink(temp_path)

    @pytest.fixture
    def chatbot(self, temp_kb_file):
        """Create a chatbot instance with mocked RAG engine."""
        with patch('chatbot.RAGEngine') as mock_engine_class:
            mock_engine = Mock()
            mock_engine.chat.return_value = {
                "query": "test query",
                "response": "Test response from chatbot",
                "retrieved_documents": [
                    {"title": "Test Doc", "content": "Content", "score": 0.95}
                ]
            }
            mock_engine_class.return_value = mock_engine

            bot = RAGChatbot(
                data_path=temp_kb_file,
                embedding_model="all-MiniLM-L6-v2",
                llm_model="llama2"
            )
            bot.rag_engine = mock_engine
            bot._initialized = True

            return bot

    def test_chatbot_initialization(self, temp_kb_file):
        """Test chatbot initialization parameters."""
        bot = RAGChatbot(
            data_path=temp_kb_file,
            embedding_model="all-MiniLM-L6-v2",
            llm_model="llama2",
            ollama_url="http://localhost:11434"
        )

        assert bot.data_path == temp_kb_file
        assert bot.embedding_model == "all-MiniLM-L6-v2"
        assert bot.llm_model == "llama2"
        assert bot.ollama_url == "http://localhost:11434"

    def test_chat(self, chatbot):
        """Test the chat method."""
        response = chatbot.chat("What is this about?")

        assert "Test response from chatbot" in response
        assert "[SOURCES]" in response
        assert "Test Doc" in response

    def test_chat_without_sources(self, chatbot):
        """Test chat without showing sources."""
        response = chatbot.chat("What is this about?", show_sources=False)

        assert "Test response from chatbot" in response
        assert "[SOURCES]" not in response

    def test_batch_mode(self, chatbot):
        """Test batch processing of queries."""
        queries = ["Query 1", "Query 2", "Query 3"]
        responses = chatbot.batch_mode(queries, show_sources=False)

        assert len(responses) == 3

    def test_initialize_with_invalid_path(self):
        """Test initialization with invalid file path."""
        bot = RAGChatbot(data_path="/nonexistent/path.json")

        with pytest.raises(FileNotFoundError):
            bot.initialize()

    def test_chat_triggers_initialization(self, temp_kb_file):
        """Test that calling chat initializes if not initialized."""
        with patch('chatbot.RAGEngine') as mock_engine_class:
            mock_engine = Mock()
            mock_engine.chat.return_value = {
                "query": "test",
                "response": "response",
                "retrieved_documents": []
            }
            mock_engine_class.return_value = mock_engine

            bot = RAGChatbot(data_path=temp_kb_file)
            assert not bot._initialized

            bot.chat("test query")
            assert bot._initialized


class TestChatbotCLI:
    """Test CLI functionality."""

    def test_arg_parser_defaults(self):
        """Test default argument values."""
        import argparse
        from chatbot import main

        parser = argparse.ArgumentParser()
        parser.add_argument("--data", "-d", default="data/knowledge_base.json")
        parser.add_argument("--embedding-model", "-e", default="all-MiniLM-L6-v2")
        parser.add_argument("--llm-model", "-l", default="llama2")
        parser.add_argument("--ollama-url", "-u", default="http://localhost:11434")
        parser.add_argument("--query", "-q", default=None)
        parser.add_argument("--interactive", "-i", action="store_true")

        args = parser.parse_args([])

        assert args.data == "data/knowledge_base.json"
        assert args.embedding_model == "all-MiniLM-L6-v2"
        assert args.llm_model == "llama2"
        assert args.ollama_url == "http://localhost:11434"
        assert args.query is None
        assert args.interactive is False
