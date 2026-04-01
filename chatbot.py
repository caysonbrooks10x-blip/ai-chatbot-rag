#!/usr/bin/env python3
"""
AI Chatbot with RAG (Retrieval Augmented Generation).
A business-ready chatbot using Ollama, sentence-transformers, and FAISS.
"""

import argparse
import sys
import os
from typing import Optional, List

from knowledge_base import KnowledgeBase
from rag_engine import RAGEngine


class RAGChatbot:
    """Main chatbot class with RAG capabilities."""

    def __init__(self, data_path: str, embedding_model: str = "all-MiniLM-L6-v2",
                 llm_model: str = "llama2", ollama_url: str = "http://localhost:11434"):
        """
        Initialize the RAG chatbot.

        Args:
            data_path: Path to knowledge base JSON file.
            embedding_model: Sentence-transformer model name.
            llm_model: Ollama model name.
            ollama_url: Ollama API URL.
        """
        self.data_path = data_path
        self.embedding_model = embedding_model
        self.llm_model = llm_model
        self.ollama_url = ollama_url
        self.rag_engine: Optional[RAGEngine] = None
        self._initialized = False

    def initialize(self) -> None:
        """Initialize the RAG engine and load knowledge base."""
        print("Initializing RAG Chatbot...")

        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Knowledge base not found: {self.data_path}")

        print(f"Loading knowledge base from: {self.data_path}")
        kb = KnowledgeBase(self.data_path)
        print(f"Loaded {len(kb)} documents")

        print(f"Using embedding model: {self.embedding_model}")
        print(f"Using LLM model: {self.llm_model}")
        print(f"Ollama URL: {self.ollama_url}")

        self.rag_engine = RAGEngine(
            knowledge_base=kb,
            embedding_model=self.embedding_model,
            llm_model=self.llm_model,
            ollama_url=self.ollama_url
        )

        self.rag_engine.index_documents()
        self._initialized = True
        print("Chatbot ready!")

    def chat(self, query: str, show_sources: bool = True) -> str:
        """
        Process a user query and return response.

        Args:
            query: User's question.
            show_sources: Whether to show source documents.

        Returns:
            Chatbot response.
        """
        if not self._initialized:
            self.initialize()

        result = self.rag_engine.chat(query)

        response = result["response"]

        if show_sources and result["retrieved_documents"]:
            response += "\n\n[SOURCES]"
            for i, doc in enumerate(result["retrieved_documents"], 1):
                response += f"\n{i}. {doc['title']} (score: {doc['score']:.3f})"

        return response

    def interactive_mode(self) -> None:
        """Run the chatbot in interactive mode."""
        if not self._initialized:
            self.initialize()

        print("\n" + "=" * 60)
        print("RAG Business Chatbot - Interactive Mode")
        print("=" * 60)
        print("Ask questions about the business. Type 'quit' or 'exit' to end.")
        print("Type 'sources' to toggle showing source documents.")
        print("Type 'clear' to clear the screen.\n")

        show_sources = True
        while True:
            try:
                query = input("\nYou: ").strip()

                if query.lower() in ["quit", "exit", "q"]:
                    print("Goodbye!")
                    break

                if query.lower() == "sources":
                    show_sources = not show_sources
                    print(f"Showing sources: {show_sources}")
                    continue

                if query.lower() == "clear":
                    os.system("cls" if os.name == "nt" else "clear")
                    continue

                if not query:
                    continue

                response = self.chat(query, show_sources=show_sources)
                print(f"\nAssistant: {response}")

            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break
            except Exception as e:
                print(f"\nError: {e}")

    def batch_mode(self, queries: List[str], show_sources: bool = True) -> List[str]:
        """
        Process multiple queries in batch.

        Args:
            queries: List of questions to answer.
            show_sources: Whether to show source documents.

        Returns:
            List of responses.
        """
        if not self._initialized:
            self.initialize()

        responses = []
        for i, query in enumerate(queries, 1):
            print(f"Processing query {i}/{len(queries)}: {query[:50]}...")
            response = self.chat(query, show_sources=show_sources)
            responses.append(response)

        return responses


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="AI Chatbot with RAG (Retrieval Augmented Generation)"
    )
    parser.add_argument(
        "--data", "-d",
        default="data/knowledge_base.json",
        help="Path to knowledge base JSON file"
    )
    parser.add_argument(
        "--embedding-model", "-e",
        default="all-MiniLM-L6-v2",
        help="Sentence-transformer model name"
    )
    parser.add_argument(
        "--llm-model", "-l",
        default="llama2",
        help="Ollama model name"
    )
    parser.add_argument(
        "--ollama-url", "-u",
        default="http://localhost:11434",
        help="Ollama API URL"
    )
    parser.add_argument(
        "--query", "-q",
        help="Single query to answer (exits after)"
    )
    parser.add_argument(
        "--interactive", "-i",
        action="store_true",
        help="Run in interactive mode"
    )

    args = parser.parse_args()

    if not os.path.isabs(args.data):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        args.data = os.path.join(script_dir, args.data)

    try:
        chatbot = RAGChatbot(
            data_path=args.data,
            embedding_model=args.embedding_model,
            llm_model=args.llm_model,
            ollama_url=args.ollama_url
        )

        if args.query:
            chatbot.initialize()
            response = chatbot.chat(args.query)
            print(response)
        elif args.interactive:
            chatbot.interactive_mode()
        else:
            parser.print_help()
            sys.exit(1)

    except FileNotFoundError as e:
        print(f"Error: {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        sys.exit(0)


if __name__ == "__main__":
    main()
