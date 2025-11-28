#!/usr/bin/env python3
"""
Farzulla Agent - Full Agentic Research Assistant
Qwen3 30B @ 104 tk/s with tools: Perplexica, Qdrant RAG, Shell Execution, Infinite Memory
"""

import os
import json
import time
from typing import Annotated, List, TypedDict
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
import requests
from qdrant_client import QdrantClient

# --- CONFIGURATION ---
LLM_API_BASE = "http://localhost:1234/v1"
MODEL_NAME = "qwen3-coder-30b"
PERPLEXICA_URL = "http://localhost:3000/api/search"
QDRANT_URL = "http://localhost:6333"
EMBEDDING_URL = "http://localhost:8082/embed"
LOG_FILE = "session_history.jsonl"

# --- LOGGING HELPERS ---

def log_interaction(role: str, content: str):
    """Log an interaction to the session history file."""
    entry = {
        "timestamp": time.time(),
        "role": role,
        "content": content,
        "type": "interaction"
    }
    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(entry) + "\n")

# --- DEFINE TOOLS ---

@tool
def query_memory(query: str) -> str:
    """
    Search past conversations and memories from all previous sessions.
    Use for: recalling earlier discussions, finding past decisions, reviewing old code.

    Args:
        query: What to search for in conversation history

    Returns:
        Relevant past exchanges
    """
    try:
        # Get embedding
        emb_resp = requests.post(EMBEDDING_URL, json={"inputs": query}, timeout=10)
        if emb_resp.status_code != 200:
            return f"Memory search failed: embedding error"

        vector = emb_resp.json()[0]

        # Search memory collection
        client = QdrantClient(url=QDRANT_URL)

        # Check if collection exists
        collections = client.get_collections().collections
        if not any(c.name == "agent_memory" for c in collections):
            return "No conversation history indexed yet. Memory daemon may not be running."

        hits = client.query_points(
            collection_name="agent_memory",
            query=vector,
            limit=5
        ).points

        if not hits:
            return "No relevant past conversations found."

        results = []
        for hit in hits:
            text = hit.payload.get('text', '')
            timestamp = hit.payload.get('timestamp', 0)
            score = hit.score
            # Format timestamp
            from datetime import datetime
            dt = datetime.fromtimestamp(timestamp).strftime('%Y-%m-%d %H:%M:%S')
            results.append(f"[{dt}] (relevance: {score:.2f})\n{text}\n")

        return "\n".join(results)

    except Exception as e:
        return f"Memory search error: {str(e)}"

@tool
def search_web(query: str) -> str:
    """
    Search the web using SearXNG for EXTERNAL up-to-date information.

    Use ONLY for:
    - News and current events (post-January 2025)
    - Technical documentation for unfamiliar libraries/tools
    - External research (NOT Farzulla's papers - use query_knowledge_base for that)
    - Fact-checking claims or verifying recent developments

    Do NOT use for:
    - Farzulla's own research (use query_knowledge_base instead)
    - Topics covered in the local knowledge base

    Args:
        query: The search query string

    Returns:
        Top 5 web search results with titles, descriptions, and URLs
    """
    try:
        # Hit SearXNG directly for clean JSON results
        import urllib.parse
        encoded_query = urllib.parse.quote(query)
        resp = requests.get(
            f"http://localhost:8081/search?q={encoded_query}&format=json",
            timeout=30
        )

        if resp.status_code == 200:
            data = resp.json()
            results = data.get('results', [])[:5]  # Top 5 results

            if not results:
                return "No search results found."

            formatted_results = []
            for r in results:
                title = r.get('title', 'Untitled')
                content = r.get('content', 'No description')
                url = r.get('url', '')
                # Truncate content to keep it reasonable
                if len(content) > 200:
                    content = content[:200] + "..."
                formatted_results.append(f"**{title}**\n{content}\nSource: {url}\n")

            return "\n".join(formatted_results)
        else:
            return f"Search failed with status {resp.status_code}"
    except Exception as e:
        return f"Search error: {str(e)}"


@tool
def search_academic(query: str) -> str:
    """
    Search academic sources using SearXNG with academic engines.
    Use for: research papers, scientific information, academic citations.

    Args:
        query: Academic search query

    Returns:
        Academic search results with citations
    """
    try:
        import urllib.parse
        encoded_query = urllib.parse.quote(query)
        # SearXNG with academic-focused engines (arxiv, pubmed, semantic scholar, etc)
        resp = requests.get(
            f"http://localhost:8081/search?q={encoded_query}&categories=science&format=json",
            timeout=30
        )

        if resp.status_code == 200:
            data = resp.json()
            results = data.get('results', [])[:5]

            if not results:
                return "No academic results found."

            formatted_results = []
            for r in results:
                title = r.get('title', 'Untitled')
                content = r.get('content', 'No abstract')
                url = r.get('url', '')
                if len(content) > 300:
                    content = content[:300] + "..."
                formatted_results.append(f"**{title}**\n{content}\nURL: {url}\n")

            return "\n".join(formatted_results)
        else:
            return f"Academic search failed: {resp.status_code}"
    except Exception as e:
        return f"Academic search error: {str(e)}"


@tool
def query_knowledge_base(query: str) -> str:
    """
    **PRIMARY TOOL** Search Farzulla's published research papers (LOCAL).

    Contains 6 published papers indexed:
    - Cryptocurrency Event Study (infrastructure vs regulatory events, TARCH-X)
    - Trauma as Bad Training Data (computational psychology framework)
    - Consent Holding Theory (Doctrine of Consensual Sovereignty)
    - Hedging Paradox (AML 4th stage extension)
    - Asymptotic Protection (perfect hedge theory)
    - Regulatory Frameworks (sophisticated transactions)

    **USE THIS FIRST** when asked about:
    - "my research", "my papers", "Farzulla's work"
    - cryptocurrency volatility, event studies, TARCH models
    - trauma theory, developmental psychology, machine learning
    - political legitimacy, consent theory, governance
    - AML, hedging, financial regulation

    Args:
        query: Search query for local research papers

    Returns:
        Relevant excerpts from published papers with source citations
    """
    try:
        # Get embedding from TEI server
        emb_resp = requests.post(EMBEDDING_URL, json={"inputs": query}, timeout=10)
        if emb_resp.status_code != 200:
            return f"Embedding failed: {emb_resp.status_code}"

        vector = emb_resp.json()[0]

        # Search Qdrant
        client = QdrantClient(url=QDRANT_URL)

        # Check if collection exists
        collections = client.get_collections().collections
        if not any(c.name == "research_docs" for c in collections):
            return "Knowledge base not yet populated. No documents indexed."

        hits = client.query_points(
            collection_name="research_docs",
            query=vector,
            limit=5
        ).points

        if not hits:
            return "No relevant documents found in knowledge base."

        results = []
        for hit in hits:
            text = hit.payload.get('text', '')
            source = hit.payload.get('source', 'Unknown')
            score = hit.score
            results.append(f"[{source}] (score: {score:.2f})\n{text}\n")

        return "\n".join(results)

    except Exception as e:
        return f"RAG error: {str(e)}"


@tool
def execute_shell(command: str) -> str:
    """
    Execute a shell command for file operations, git, or running scripts.

    **USE WITH CAUTION** - Only for safe operations like:
    - File operations (ls, cat, mkdir)
    - Git commands
    - Running analysis scripts
    - Package installs

    Args:
        command: Shell command to execute

    Returns:
        Command output (stdout + stderr)
    """
    import subprocess
    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=30
        )
        output = f"Exit code: {result.returncode}\n"
        if result.stdout:
            output += f"Output:\n{result.stdout}\n"
        if result.stderr:
            output += f"Errors:\n{result.stderr}"
        return output
    except subprocess.TimeoutExpired:
        return "Command timed out after 30 seconds"
    except Exception as e:
        return f"Execution failed: {str(e)}"


# Tool list
tools = [query_memory, search_web, search_academic, query_knowledge_base, execute_shell]

# --- SETUP MODEL ---
model = ChatOpenAI(
    base_url=LLM_API_BASE,
    api_key="lm-studio",
    model=MODEL_NAME,
    temperature=0.7,
).bind_tools(tools)

# --- BUILD LANGGRAPH ---

class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], "add_messages"]


def chatbot(state: AgentState):
    """Call the LLM with current message history."""
    messages = state["messages"]
    response = model.invoke(messages)
    return {"messages": [response]}


def route_tools(state: AgentState):
    """Decide whether to call tools or end."""
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return END


# Build graph
graph_builder = StateGraph(AgentState)
graph_builder.add_node("chatbot", chatbot)
tool_node = ToolNode(tools=tools)
graph_builder.add_node("tools", tool_node)

# Connect nodes
graph_builder.set_entry_point("chatbot")
graph_builder.add_conditional_edges(
    "chatbot",
    route_tools,
    {"tools": "tools", END: END}
)
graph_builder.add_edge("tools", "chatbot")  # Loop back after tool use

graph = graph_builder.compile()


# --- INTERACTIVE LOOP ---
def main():
    print("=" * 70)
    print("🔬 Farzulla Agent - Autonomous Research Assistant")
    print("=" * 70)
    print(f"Model: Qwen3 30B Coder @ 104 tk/s (102K context)")
    print(f"Tools: web_search, academic_search, rag_search, shell_exec")
    print("\nCommands:")
    print("  'exit' or 'quit' - End session")
    print("  'clear' - Reset conversation")
    print("=" * 70)
    print()

    messages = []

    while True:
        try:
            user_input = input("\n› ").strip()

            if user_input.lower() in ["quit", "exit"]:
                print("\nGoodbye!")
                break

            if user_input.lower() == "clear":
                messages = []
                print("Conversation cleared.\n")
                continue

            if not user_input:
                continue

            # Add user message
            messages.append(HumanMessage(content=user_input))

            # Log user input
            log_interaction("user", user_input)

            print("\nAgent: ", end="", flush=True)

            # Track agent response for logging
            agent_response = ""

            # Stream agent execution
            for event in graph.stream({"messages": messages}, stream_mode="values"):
                last_msg = event["messages"][-1]

                # Show tool calls
                if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
                    for tool_call in last_msg.tool_calls:
                        tool_name = tool_call.get('name', 'unknown')
                        print(f"\n[Calling tool: {tool_name}]", flush=True)

                # Show final response
                if isinstance(last_msg, AIMessage) and last_msg.content:
                    print(last_msg.content, flush=True)
                    agent_response = last_msg.content

            # Log agent response
            if agent_response:
                log_interaction("agent", agent_response)

            # Update message history
            messages = event["messages"]

        except KeyboardInterrupt:
            print("\n\n[Interrupted - Type 'exit' to quit]")
        except Exception as e:
            print(f"\n\nError: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
