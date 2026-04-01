# AI Chatbot with RAG (Retrieval Augmented Generation)

A production-ready AI chatbot for business use, combining local LLM inference (Ollama), sentence-transformers for embeddings, and FAISS for efficient vector search.

## Features

- **RAG Architecture**: Combines retrieval and generation for accurate, context-aware responses
- **Local LLM**: Uses Ollama for private, offline inference (no data leaves your machine)
- **Semantic Search**: Sentence-transformers for high-quality text embeddings
- **Fast Retrieval**: FAISS index for millisecond-level similarity search
- **Business Ready**: Sample knowledge base with company documentation
- **CLI Interface**: Interactive chat mode and single-query mode
- **Extensible**: Easy to add new documents and customize

## Requirements

- Python 3.9+
- Ollama installed and running
- 4GB+ RAM recommended
- ~500MB for embedding model

## Installation

### 1. Install Python Dependencies

```bash
cd ~/portfolio-products/01-ai-ml/ai-chatbot-rag
pip install -r requirements.txt
```

### 2. Install and Setup Ollama

```bash
# Install Ollama (macOS/Linux)
curl -fsSL https://ollama.com/install.sh | sh

# Or on Linux
curl -fsSL https://ollama.com/install.sh | sh

# Pull a model (llama2 is ~3.8GB)
ollama pull llama2

# Or use a smaller model for faster inference
ollama pull phi3:mini

# Start Ollama server (runs on port 11434)
ollama serve
```

## Usage

### Interactive Chat Mode

```bash
python chatbot.py --interactive
```

### Single Query

```bash
python chatbot.py --query "What are your pricing plans?"
```

### Custom Knowledge Base

```bash
python chatbot.py --data /path/to/your/data.json --interactive
```

### CLI Options

```
--data, -d          Path to knowledge base JSON file (default: data/knowledge_base.json)
--embedding-model   Sentence-transformer model (default: all-MiniLM-L6-v2)
--llm-model, -l     Ollama model name (default: llama2)
--ollama-url, -u    Ollama API URL (default: http://localhost:11434)
--query, -q         Single query to answer
--interactive, -i   Run in interactive mode
```

## Knowledge Base Format

Create your own knowledge base JSON file:

```json
{
  "documents": [
    {
      "id": "unique_id",
      "title": "Document Title",
      "content": "Full content of the document...",
      "category": "category_name"
    }
  ]
}
```

## Architecture

```
┌─────────────┐    ┌──────────────┐    ┌─────────┐
│   Query     │───>│   Retrieval  │───>│   LLM   │
│             │    │   (FAISS)   │    │ (Ollama)│
└─────────────┘    └──────────────┘    └─────────┘
                        │                   │
                        v                   v
                 ┌──────────────┐    ┌─────────────┐
                 │ Embeddings   │    │  Response   │
                 │ (SBERT)      │    │             │
                 └──────────────┘    └─────────────┘
```

## Modules

### embeddings.py
- `EmbeddingsGenerator`: Generates vector embeddings using sentence-transformers
- Supports multiple models (default: all-MiniLM-L6-v2)
- Normalizes embeddings for cosine similarity

### knowledge_base.py
- `Document`: Dataclass representing a document
- `KnowledgeBase`: Manages document storage, loading, and keyword search
- Supports JSON import/export

### rag_engine.py
- `OllamaClient`: HTTP client for Ollama API
- `RAGEngine`: Combines retrieval and generation
- FAISS indexing for fast similarity search
- Supports context-aware response generation

### chatbot.py
- `RAGChatbot`: Main chatbot class
- Interactive CLI mode
- Batch processing mode
- Configurable parameters

## Testing

```bash
# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_rag_engine.py

# Run with coverage
pytest tests/ --cov=. --cov-report=html
```

## API Usage (as a library)

```python
from chatbot import RAGChatbot

# Initialize chatbot
chatbot = RAGChatbot(
    data_path="data/knowledge_base.json",
    embedding_model="all-MiniLM-L6-v2",
    llm_model="llama2"
)

# Single query
response = chatbot.chat("What are the pricing options?")
print(response)

# Batch queries
responses = chatbot.batch_mode([
    "What is your refund policy?",
    "How do I contact support?"
])
```

## Troubleshooting

### Ollama Connection Error
```
Cannot connect to Ollama. Make sure Ollama is running.
```
**Solution**: Run `ollama serve` in a terminal

### Model Not Found
```
Model 'llama2' not found
```
**Solution**: Run `ollama pull llama2`

### Import Errors
```bash
# Reinstall dependencies
pip install -r requirements.txt

# If FAISS fails, try:
pip install faiss-cpu
```

### Slow Embedding Generation
The first run downloads the model (~90MB). Subsequent runs use cached models.

## Customization

### Use Different Embedding Models

```python
# Smaller, faster model
chatbot = RAGChatbot(embedding_model="paraphrase-MiniLM-L3-v2")

# Larger, more accurate model
chatbot = RAGChatbot(embedding_model="all-mpnet-base-v2")
```

### Use Different Ollama Models

```bash
# List available models
ollama list

# Pull a model
ollama pull mistral

# Use in chatbot
python chatbot.py --llm-model mistral
```

## Sample Queries

Try these queries with the sample knowledge base:

- "What pricing plans do you offer?"
- "How does your support work?"
- "Tell me about your security features"
- "How do I get started?"
- "What integrations do you support?"

## License

MIT License - Use freely for personal and commercial projects.
