"""
Knowledge base module for RAG chatbot.
Manages documents and provides retrieval functionality.
"""

import json
import os
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
import hashlib


@dataclass
class Document:
    """Represents a document in the knowledge base."""
    id: str
    title: str
    content: str
    category: str = "general"
    metadata: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert document to dictionary."""
        return {
            "id": self.id,
            "title": self.title,
            "content": self.content,
            "category": self.category,
            "metadata": self.metadata or {}
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Document":
        """Create document from dictionary."""
        return cls(
            id=data["id"],
            title=data["title"],
            content=data["content"],
            category=data.get("category", "general"),
            metadata=data.get("metadata")
        )

    def get_text_for_embedding(self) -> str:
        """Get the text representation used for embedding."""
        return f"{self.title}. {self.content}"


class KnowledgeBase:
    """Manages a collection of documents for RAG."""

    def __init__(self, data_path: Optional[str] = None):
        """
        Initialize the knowledge base.

        Args:
            data_path: Path to JSON file containing documents.
        """
        self.documents: List[Document] = []
        self.documents_by_id: Dict[str, Document] = {}
        self.documents_by_category: Dict[str, List[Document]] = {}

        if data_path:
            self.load_from_file(data_path)

    def load_from_file(self, file_path: str) -> int:
        """
        Load documents from a JSON file.

        Args:
            file_path: Path to JSON file.

        Returns:
            Number of documents loaded.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Knowledge base file not found: {file_path}")

        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        documents_data = data.get("documents", [])
        for doc_data in documents_data:
            doc = Document.from_dict(doc_data)
            self.add_document(doc)

        return len(documents_data)

    def add_document(self, document: Document) -> None:
        """Add a document to the knowledge base."""
        if document.id in self.documents_by_id:
            raise ValueError(f"Document with id '{document.id}' already exists")

        self.documents.append(document)
        self.documents_by_id[document.id] = document

        if document.category not in self.documents_by_category:
            self.documents_by_category[document.category] = []
        self.documents_by_category[document.category].append(document)

    def get_document(self, doc_id: str) -> Optional[Document]:
        """Get a document by its ID."""
        return self.documents_by_id.get(doc_id)

    def get_documents_by_category(self, category: str) -> List[Document]:
        """Get all documents in a category."""
        return self.documents_by_category.get(category, [])

    def get_all_documents(self) -> List[Document]:
        """Get all documents."""
        return self.documents.copy()

    def get_document_texts(self) -> List[str]:
        """Get text representations of all documents for embedding."""
        return [doc.get_text_for_embedding() for doc in self.documents]

    def get_document_ids(self) -> List[str]:
        """Get IDs of all documents."""
        return [doc.id for doc in self.documents]

    def save_to_file(self, file_path: str) -> None:
        """Save documents to a JSON file."""
        data = {
            "documents": [doc.to_dict() for doc in self.documents]
        }

        os.makedirs(os.path.dirname(file_path) or ".", exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def search_by_keywords(self, keywords: List[str]) -> List[Document]:
        """
        Simple keyword-based search.

        Args:
            keywords: List of keywords to search for.

        Returns:
            List of matching documents.
        """
        results = []
        keywords_lower = [k.lower() for k in keywords]

        for doc in self.documents:
            text = f"{doc.title} {doc.content}".lower()
            if any(kw in text for kw in keywords_lower):
                results.append(doc)

        return results

    def __len__(self) -> int:
        """Get number of documents."""
        return len(self.documents)

    def __repr__(self) -> str:
        return f"KnowledgeBase(documents={len(self.documents)})"
