"""
Configuration for Agentic RAG Local

Adjust these endpoints based on your setup.
"""

# Local LLM (LM Studio, llama.cpp, vLLM, etc.)
LLM_API_BASE = "http://localhost:1234/v1"
MODEL_NAME = "qwen3-30b"  # or whatever you're running

# Vector Database
QDRANT_URL = "http://localhost:6333"
QDRANT_COLLECTION = "agent_memory"

# Embeddings (Text Embeddings Inference)
EMBEDDING_URL = "http://localhost:8082/embed"
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"

# Web Search
PERPLEXICA_URL = "http://localhost:3000/api/search"
SEARXNG_URL = "http://localhost:8080/search"

# Logging
LOG_FILE = "session_history.jsonl"
