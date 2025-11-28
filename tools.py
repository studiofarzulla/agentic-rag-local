"""
Tools for the agentic LLM setup
"""

import requests
from typing import Optional

def search_web(query: str) -> str:
    """
    Search the web using Perplexica.

    Args:
        query: The search query

    Returns:
        Search results as a string
    """
    try:
        # Perplexica's search endpoint
        response = requests.post(
            "http://localhost:3000/api/search",
            json={
                "query": query,
                "mode": "web"  # Can be 'web', 'academic', 'video', etc.
            },
            timeout=30
        )

        if response.status_code == 200:
            data = response.json()
            # Extract the answer from Perplexica's response
            return data.get("message", "No results found")
        else:
            return f"Search failed with status {response.status_code}"

    except Exception as e:
        return f"Search error: {str(e)}"


def execute_python(code: str) -> str:
    """
    Execute Python code in a safe sandbox.

    Args:
        code: Python code to execute

    Returns:
        Output from the code execution
    """
    # TODO: Implement proper sandboxing
    # For now, just return a placeholder
    return "Code execution not yet implemented (needs sandboxing)"


def query_rag(query: str, collection: str = "research_docs", limit: int = 5) -> str:
    """
    Query the RAG server for relevant documents from the user's research.
    Uses TEI for embeddings + Qdrant for vector search.

    Args:
        query: The search query
        collection: Qdrant collection name (default: research_docs)
        limit: Number of results to return

    Returns:
        Relevant document chunks
    """
    QDRANT_URL = "http://192.168.1.124:30333"
    TEI_URL = "http://192.168.1.124:30082"

    try:
        # Get embedding from TEI
        embed_response = requests.post(
            f"{TEI_URL}/embed",
            json={"inputs": query},
            timeout=10
        )

        if embed_response.status_code != 200:
            return f"Embedding failed: {embed_response.status_code}"

        embedding = embed_response.json()[0]

        # Search Qdrant
        search_response = requests.post(
            f"{QDRANT_URL}/collections/{collection}/points/search",
            json={
                "vector": embedding,
                "limit": limit,
                "with_payload": True
            },
            timeout=10
        )

        if search_response.status_code != 200:
            return f"Qdrant search failed: {search_response.status_code}"

        results = search_response.json().get("result", [])

        if not results:
            return "No relevant documents found."

        # Format results
        formatted = []
        for r in results:
            score = r.get("score", 0)
            payload = r.get("payload", {})
            source = payload.get("source", "unknown")
            text = payload.get("text", "")[:800]
            formatted.append(f"[{source}] (score: {score:.3f})\n{text}...")

        return "\n\n---\n\n".join(formatted)

    except Exception as e:
        return f"RAG error: {str(e)}"


# Tool registry for LangChain
AVAILABLE_TOOLS = {
    "search_web": {
        "function": search_web,
        "description": "Search the web for current information, news, or technical documentation. Use this when you need up-to-date information beyond your training data.",
        "parameters": {
            "query": "The search query string"
        }
    },
    "execute_python": {
        "function": execute_python,
        "description": "Execute Python code to verify solutions, perform calculations, or test implementations.",
        "parameters": {
            "code": "Python code to execute"
        }
    },
    "query_rag": {
        "function": query_rag,
        "description": "Search through the user's research papers, notes, and documents for relevant information.",
        "parameters": {
            "query": "The search query"
        }
    }
}
