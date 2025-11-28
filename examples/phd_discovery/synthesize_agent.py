#!/usr/bin/env python3
"""
PhD Proposal Synthesis Agent

Takes supervisor profiles from results.md and:
1. Searches RAG for relevant context about the candidate's research
2. Synthesizes a potential research proposal angle for each supervisor
3. Writes enriched profiles with proposal ideas

Runs on SudoSenpai's Ollama (Qwen3-14B Claude distill)
"""

import os
import re
import json
import time
import requests
from pathlib import Path
from datetime import datetime

# Configuration - SudoSenpai's services
OLLAMA_URL = "http://192.168.1.124:11434"  # Ollama on SudoSenpai
QDRANT_URL = "http://192.168.1.124:30333"
TEI_URL = "http://192.168.1.124:30082"
COLLECTION = "scraped_docs"

# Model
MODEL = "qwen3-14b-claude"  # We'll create this with ollama create

AGENT_DIR = Path(__file__).parent
RESULTS_FILE = AGENT_DIR / "results.md"
CV_FILE = AGENT_DIR / "cv.md"
ENRICHED_FILE = AGENT_DIR / "enriched_results.md"


def get_embedding(text: str) -> list:
    """Get embedding from TEI service."""
    try:
        resp = requests.post(
            f"{TEI_URL}/embed",
            json={"inputs": text[:8000]},
            timeout=30
        )
        if resp.status_code == 200:
            return resp.json()[0]
    except Exception as e:
        print(f"  [!] Embedding error: {e}")
    return None


def rag_search(query: str, limit: int = 5) -> list:
    """Search RAG database for relevant context."""
    print(f"  [RAG] Searching: {query[:60]}...")

    embedding = get_embedding(query)
    if not embedding:
        return []

    try:
        resp = requests.post(
            f"{QDRANT_URL}/collections/{COLLECTION}/points/search",
            json={
                "vector": embedding,
                "limit": limit,
                "with_payload": True
            },
            timeout=30
        )
        if resp.status_code == 200:
            results = resp.json().get("result", [])
            return [
                {
                    "text": r["payload"]["text"][:1500],
                    "source": r["payload"].get("source", "unknown"),
                    "score": round(r["score"], 3)
                }
                for r in results
            ]
    except Exception as e:
        print(f"  [!] RAG search error: {e}")
    return []


def call_ollama(prompt: str, system: str = None, max_tokens: int = 2000) -> str:
    """Call Ollama API for completion."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": MODEL,
                "messages": messages,
                "stream": False,
                "options": {
                    "num_predict": max_tokens,
                    "temperature": 0.7
                }
            },
            timeout=300
        )
        if resp.status_code == 200:
            return resp.json().get("message", {}).get("content", "")
        else:
            print(f"  [!] Ollama error: {resp.status_code}")
    except Exception as e:
        print(f"  [!] Ollama call failed: {e}")
    return ""


def parse_supervisors(results_content: str) -> list:
    """Extract supervisor profiles from results.md"""
    supervisors = []

    # Split by supervisor headers (# followed by number or name)
    pattern = r'\n# (?:\d+\.\s*)?([^\n]+)\n'
    parts = re.split(pattern, results_content)

    for i in range(1, len(parts), 2):
        if i+1 < len(parts):
            name = parts[i].strip()
            content = parts[i+1].strip()

            # Skip non-supervisor sections
            if name.lower() in ['phd supervisor research results', 'matches', 'search log', 'progress tracker']:
                continue

            # Extract university from content
            uni_match = re.search(r'\*\*University:\*\*\s*([^\n]+)', content)
            university = uni_match.group(1).strip() if uni_match else "Unknown"

            # Extract research areas
            areas_match = re.search(r'\*\*Research Areas:\*\*(.*?)(?=\*\*|$)', content, re.DOTALL)
            areas = areas_match.group(1).strip() if areas_match else ""

            supervisors.append({
                "name": name,
                "university": university,
                "content": content,
                "research_areas": areas
            })

    return supervisors


def synthesize_proposal(supervisor: dict, cv_content: str) -> str:
    """Generate a research proposal angle for this supervisor."""

    # Search RAG for relevant context about candidate's work
    search_queries = [
        f"{supervisor['name']} research papers publications",
        f"adversarial systems {supervisor['research_areas'][:100]}",
        f"computational social science {supervisor['university']}",
        f"cryptocurrency volatility market microstructure",
        f"political legitimacy consent governance"
    ]

    rag_context = []
    for query in search_queries[:3]:  # Limit queries
        results = rag_search(query, limit=3)
        rag_context.extend(results)

    # Build context string
    context_str = "\n\n".join([
        f"[Source: {r['source']}]\n{r['text']}"
        for r in rag_context[:5]
    ])

    system_prompt = """You are a PhD research proposal synthesizer. Given a potential supervisor's profile and a candidate's CV, generate a compelling research proposal angle that could work for both parties.

Focus on:
1. Specific research questions that bridge their interests
2. Methodological synergies (computational methods, empirical validation)
3. Novel contributions the candidate could make
4. Why this specific pairing would be productive

Be concrete and specific. Reference actual research areas from both profiles."""

    user_prompt = f"""## SUPERVISOR PROFILE
{supervisor['content']}

## CANDIDATE CV (Summary)
{cv_content[:3000]}

## RELEVANT CONTEXT FROM RAG
{context_str[:2000]}

## TASK
Synthesize a potential PhD research proposal angle for this supervisor-candidate pairing.

Write in this format:
**Proposed Research Direction:** [1-2 sentence thesis]
**Research Questions:**
1. [Specific question]
2. [Specific question]
3. [Specific question]

**Methodological Approach:** [How the candidate's computational skills align with supervisor's methods]

**Novel Contribution:** [What new knowledge this would generate]

**Why This Pairing Works:** [2-3 sentences on synergy]
"""

    print(f"  [LLM] Synthesizing proposal for {supervisor['name']}...")
    response = call_ollama(user_prompt, system_prompt, max_tokens=1500)

    return response


def main():
    print("=" * 60)
    print("PhD Proposal Synthesis Agent")
    print(f"Using Ollama at {OLLAMA_URL}")
    print("=" * 60)

    # Check Ollama
    try:
        resp = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        if resp.status_code == 200:
            models = [m["name"] for m in resp.json().get("models", [])]
            print(f"  [OK] Ollama responding, models: {models}")
            if MODEL not in models and f"{MODEL}:latest" not in models:
                print(f"  [!] Model {MODEL} not found!")
                print(f"      Run: ollama create {MODEL} -f /path/to/Modelfile")
                return
        else:
            print(f"  [!] Ollama error: {resp.status_code}")
            return
    except Exception as e:
        print(f"  [!] Ollama not available: {e}")
        return

    # Load files
    if not RESULTS_FILE.exists():
        print(f"  [!] Results file not found: {RESULTS_FILE}")
        return

    results_content = RESULTS_FILE.read_text()
    cv_content = CV_FILE.read_text() if CV_FILE.exists() else ""

    # Parse supervisors
    supervisors = parse_supervisors(results_content)
    print(f"\n  Found {len(supervisors)} supervisor profiles")

    if not supervisors:
        print("  [!] No supervisors found in results.md")
        return

    # Initialize enriched results
    enriched = f"""# Enriched PhD Supervisor Profiles

**Generated:** {datetime.now().strftime("%Y-%m-%d %H:%M")}
**Total Supervisors:** {len(supervisors)}

---

"""

    # Process each supervisor
    for i, sup in enumerate(supervisors, 1):
        print(f"\n{'='*40}")
        print(f"Processing {i}/{len(supervisors)}: {sup['name']}")
        print(f"University: {sup['university']}")
        print("=" * 40)

        # Synthesize proposal
        proposal = synthesize_proposal(sup, cv_content)

        # Add to enriched results
        enriched += f"""
## {i}. {sup['name']}

{sup['content']}

### Synthesized Research Proposal

{proposal}

---

"""

        # Save progress
        ENRICHED_FILE.write_text(enriched)
        print(f"  [SAVED] Progress saved to {ENRICHED_FILE}")

        # Small delay
        time.sleep(1)

    print("\n" + "=" * 60)
    print("Synthesis complete!")
    print(f"Enriched profiles saved to: {ENRICHED_FILE}")
    print("=" * 60)


if __name__ == "__main__":
    main()
