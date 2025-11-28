# Agentic RAG Local

A fully local agentic research assistant combining LangGraph agents with vector-based semantic memory, web search, and shell execution. Built for privacy-first research workflows where you don't want queries going to cloud APIs.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        LangGraph Agent                          │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │                    Tool Router                            │  │
│  │   Decides: memory? search? shell? direct response?        │  │
│  └──────────────────────────────────────────────────────────┘  │
│            │              │              │              │       │
│            ▼              ▼              ▼              ▼       │
│     ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐    │
│     │  Memory  │  │   Web    │  │  Shell   │  │  Direct  │    │
│     │   RAG    │  │  Search  │  │   Exec   │  │ Response │    │
│     └──────────┘  └──────────┘  └──────────┘  └──────────┘    │
│            │              │              │                      │
│            ▼              │              │                      │
│     ┌──────────┐         │              │                      │
│     │  Qdrant  │◄────────┴──────────────┘                      │
│     │ (Vector) │    All interactions logged & embedded         │
│     └──────────┘                                                │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
                    ┌──────────────────┐
                    │   Local LLM      │
                    │  (LM Studio /    │
                    │   llama.cpp)     │
                    │                  │
                    │  Qwen3 30B-70B   │
                    └──────────────────┘
```

## Core Components

### 1. Local LLM Inference
- **LM Studio** or **llama.cpp** server exposing OpenAI-compatible API
- Tested with Qwen3 30B-A3B (104 tk/s on dual AMD GPUs)
- Any model with tool calling works (Qwen, Llama, Mistral)

### 2. Semantic Memory (Qdrant + TEI)
- **Qdrant** vector database for persistent memory
- **Text Embeddings Inference (TEI)** for local embeddings
- All conversations logged and searchable
- Agent can recall past sessions, decisions, code snippets

### 3. Web Search (Perplexica/SearxNG)
- **Perplexica** for AI-enhanced search (local, privacy-focused)
- Falls back to **SearxNG** for raw search aggregation
- No queries sent to Google/Bing directly

### 4. Shell Execution
- Agent can run shell commands for file ops, git, package management
- Sandboxed execution with configurable permissions

## Use Case: PhD Program Discovery

Example workflow that demonstrates the system:

1. **Ingest Requirements**: Agent stores your CV, research interests, constraints
2. **Scrape Programs**: Kubernetes job scrapes university pages in parallel
3. **Embed & Index**: All scraped content vectorized and stored
4. **Semantic Search**: "Find supervisors working on adversarial AI in London"
5. **Fit Scoring**: Agent compares your profile against supervisor research
6. **Draft Outreach**: Generate personalized emails based on fit analysis

```
$ python phd_agent/run_agent.py

> Find PhD supervisors in London working on computational social science
[TOOL: web_search] Searching: "PhD supervisor computational social science London"
[TOOL: memory_store] Storing 15 search results...
[TOOL: query_memory] Finding matches with your research profile...

Found 8 potential supervisors:
1. Dr. X at UCL - 87% fit (methods overlap: network analysis, ABM)
2. Prof. Y at LSE - 82% fit (domain overlap: political economy)
...
```

## Quick Start

### Prerequisites
- Docker & Docker Compose
- NVIDIA GPU (for local LLM) or use CPU inference
- ~32GB RAM recommended for 30B models

### 1. Start Infrastructure

```bash
docker-compose up -d
```

This starts:
- Qdrant (vector DB) on :6333
- TEI (embeddings) on :8082
- SearxNG (search) on :8080
- Perplexica (AI search) on :3000

### 2. Start Local LLM

Using LM Studio:
- Load Qwen3-30B-A3B or similar
- Enable server on port 1234

Or llama.cpp:
```bash
./llama-server -m qwen3-30b.gguf -c 32768 --port 1234
```

### 3. Run Agent

```bash
pip install -r requirements.txt
python agent.py
```

## Project Structure

```
agentic-rag-local/
├── agent.py              # Main LangGraph agent
├── tools.py              # Tool definitions (memory, search, shell)
├── config.py             # Endpoints and settings
├── docker-compose.yml    # Infrastructure stack
├── k8s/                  # Kubernetes manifests (optional)
│   ├── qdrant.yaml
│   ├── tei.yaml
│   └── scraper-job.yaml
├── scraper/              # Parallel web scraper
│   ├── scraper_worker.py
│   └── Dockerfile
└── examples/
    └── phd_discovery/    # PhD program search example
```

## Configuration

```python
# config.py
LLM_API_BASE = "http://localhost:1234/v1"
MODEL_NAME = "qwen3-30b"
QDRANT_URL = "http://localhost:6333"
EMBEDDING_URL = "http://localhost:8082/embed"
PERPLEXICA_URL = "http://localhost:3000/api/search"
```

## Key Design Decisions

### Why Local?
- Privacy: Research queries stay on your machine
- Cost: No API fees for heavy RAG workloads
- Speed: No network latency for embeddings
- Control: Full access to model behavior

### Why LangGraph?
- Clean tool routing without manual parsing
- State management for multi-step reasoning
- Easy to add new tools

### Why Qdrant?
- Fast, local vector search
- Persistent storage
- Good filtering capabilities
- Runs great in K8s

## Hardware Tested

- **PurrPower**: Dual AMD GPUs (7900 XTX + 7800 XT), 128GB RAM
  - Qwen3 30B @ 104 tk/s
- **Frankencluster**: 7-node K3s (58 cores, 168GB RAM)
  - Distributed inference with vLLM

## License

MIT

## Related

- [Resurrexi Labs](https://resurrexi.dev) - Research infrastructure docs
- [Farzulla Research](https://farzulla.org) - Academic publications
