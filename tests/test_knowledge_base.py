"""
Tests for knowledge base module.
"""

import pytest
import json
import tempfile
import os
from knowledge_base import KnowledgeBase, Document


class TestDocument:
    """Test cases for Document class."""

    def test_create_document(self):
        """Test creating a document."""
        doc = Document(
            id="test_001",
            title="Test Document",
            content="This is test content.",
            category="testing"
        )

        assert doc.id == "test_001"
        assert doc.title == "Test Document"
        assert doc.content == "This is test content."
        assert doc.category == "testing"

    def test_to_dict(self):
        """Test converting document to dictionary."""
        doc = Document(
            id="test_001",
            title="Test Document",
            content="Test content",
            category="testing"
        )

        d = doc.to_dict()
        assert d["id"] == "test_001"
        assert d["title"] == "Test Document"
        assert d["content"] == "Test content"
        assert d["category"] == "testing"

    def test_from_dict(self):
        """Test creating document from dictionary."""
        data = {
            "id": "test_001",
            "title": "Test Document",
            "content": "Test content",
            "category": "testing"
        }

        doc = Document.from_dict(data)
        assert doc.id == "test_001"
        assert doc.title == "Test Document"

    def test_get_text_for_embedding(self):
        """Test text representation for embedding."""
        doc = Document(
            id="test_001",
            title="Document Title",
            content="Document content here."
        )

        text = doc.get_text_for_embedding()
        assert "Document Title" in text
        assert "Document content here." in text


class TestKnowledgeBase:
    """Test cases for KnowledgeBase class."""

    @pytest.fixture
    def sample_kb(self):
        """Create a knowledge base with sample documents."""
        kb = KnowledgeBase()
        kb.add_document(Document(
            id="doc1",
            title="First Document",
            content="Content of first document.",
            category="category_a"
        ))
        kb.add_document(Document(
            id="doc2",
            title="Second Document",
            content="Content of second document.",
            category="category_b"
        ))
        return kb

    def test_empty_knowledge_base(self):
        """Test creating an empty knowledge base."""
        kb = KnowledgeBase()
        assert len(kb) == 0
        assert kb.get_all_documents() == []

    def test_add_document(self, sample_kb):
        """Test adding documents to knowledge base."""
        assert len(sample_kb) == 2

    def test_add_duplicate_document(self, sample_kb):
        """Test that adding duplicate ID raises error."""
        with pytest.raises(ValueError, match="already exists"):
            sample_kb.add_document(Document(
                id="doc1",
                title="Duplicate",
                content="This will fail"
            ))

    def test_get_document(self, sample_kb):
        """Test getting a document by ID."""
        doc = sample_kb.get_document("doc1")
        assert doc is not None
        assert doc.title == "First Document"

    def test_get_nonexistent_document(self, sample_kb):
        """Test getting a document that doesn't exist."""
        doc = sample_kb.get_document("nonexistent")
        assert doc is None

    def test_get_documents_by_category(self, sample_kb):
        """Test filtering documents by category."""
        docs = sample_kb.get_documents_by_category("category_a")
        assert len(docs) == 1
        assert docs[0].title == "First Document"

    def test_get_all_documents(self, sample_kb):
        """Test getting all documents."""
        docs = sample_kb.get_all_documents()
        assert len(docs) == 2

    def test_get_document_texts(self, sample_kb):
        """Test getting texts for embedding."""
        texts = sample_kb.get_document_texts()
        assert len(texts) == 2
        assert all(isinstance(t, str) for t in texts)

    def test_save_and_load(self, sample_kb):
        """Test saving and loading knowledge base."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            temp_path = f.name

        try:
            sample_kb.save_to_file(temp_path)

            new_kb = KnowledgeBase(temp_path)
            assert len(new_kb) == 2
            assert new_kb.get_document("doc1").title == "First Document"
        finally:
            os.unlink(temp_path)

    def test_load_from_file(self):
        """Test loading from a JSON file."""
        data = {
            "documents": [
                {"id": "d1", "title": "Doc 1", "content": "Content 1", "category": "c1"},
                {"id": "d2", "title": "Doc 2", "content": "Content 2", "category": "c2"}
            ]
        }

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(data, f)
            temp_path = f.name

        try:
            kb = KnowledgeBase(temp_path)
            assert len(kb) == 2
        finally:
            os.unlink(temp_path)

    def test_search_by_keywords(self, sample_kb):
        """Test keyword search."""
        results = sample_kb.search_by_keywords(["first"])
        assert len(results) == 1
        assert results[0].id == "doc1"

    def test_search_multiple_keywords(self, sample_kb):
        """Test searching with multiple keywords."""
        results = sample_kb.search_by_keywords(["first", "second"])
        assert len(results) == 2

    def test_len(self, sample_kb):
        """Test length of knowledge base."""
        assert len(sample_kb) == 2
