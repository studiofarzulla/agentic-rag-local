#!/usr/bin/env python3
"""
PhD Supervisor Research Agent Runner (v2 - Fully Autonomous)

Orchestrates a local LLM (via LM Studio) to systematically research
PhD supervisors using RAG search and web search tools.

Key change from v1: Agent decides when to stop, no forced "continue" prompts.

Features:
- Native OpenAI-style tool calling (works with hammer-badge models)
- Agent has full autonomy over workflow
- finish_task tool lets model decide when done
- Context checkpointing for long sessions

Usage:
    python run_agent.py [--continue] [--model MODEL]

    --continue: Resume from last checkpoint instead of starting fresh
    --model: Override default model
"""

import os
import re
import json
import time
import argparse
import requests
from pathlib import Path
from datetime import datetime

# Configuration
LM_STUDIO_URL = "http://localhost:1234/v1"  # PurrPower LM Studio (local)
QDRANT_URL = "http://192.168.1.124:30333"
TEI_URL = "http://192.168.1.124:30082"
SEARXNG_URL = "http://192.168.1.124:30081"
COLLECTION = "scraped_docs"

# Model selection - all have native tool support (hammer badge)
DEFAULT_MODEL = "qwen3-30b-a3b-thinking-2507-claude-4.5-sonnet-high-reasoning-distill"
FAST_MODEL = "qwen3-14b-claude-sonnet-4.5-reasoning-distill"

AGENT_DIR = Path(__file__).parent
INSTRUCTIONS_FILE = AGENT_DIR / "AGENT_INSTRUCTIONS.md"
CV_FILE = AGENT_DIR / "cv.md"
RESULTS_FILE = AGENT_DIR / "results.md"
LOG_FILE = AGENT_DIR / "agent_log.jsonl"

# Context limits (for 78k context window with 30B model)
MAX_INPUT_TOKENS = 65000
CHARS_PER_TOKEN = 4

# OpenAI-style tool definitions - now with finish_task for autonomy
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "rag_search",
            "description": "Search indexed papers and documentation for context about the candidate's research",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "limit": {"type": "integer", "description": "Max results (default 5)"}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for PhD supervisors, faculty profiles, departments",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "limit": {"type": "integer", "description": "Max results (default 10)"}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "update_results",
            "description": "Add a new PhD supervisor match to results. Use when you've found and verified a good candidate.",
            "parameters": {
                "type": "object",
                "properties": {
                    "supervisor_name": {"type": "string", "description": "Full name of the supervisor"},
                    "university": {"type": "string", "description": "University name"},
                    "department": {"type": "string", "description": "Department/school"},
                    "position": {"type": "string", "description": "Academic position/title"},
                    "email": {"type": "string", "description": "Email if found"},
                    "profile_url": {"type": "string", "description": "Profile page URL"},
                    "research_areas": {"type": "array", "items": {"type": "string"}, "description": "List of research areas"},
                    "why_good_match": {"type": "string", "description": "Why this supervisor matches the candidate"},
                    "relevant_papers": {"type": "array", "items": {"type": "string"}, "description": "Relevant publications if found"}
                },
                "required": ["supervisor_name", "university", "department", "why_good_match"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "save_checkpoint",
            "description": "Save current progress checkpoint. Use when context is filling up or taking a break.",
            "parameters": {
                "type": "object",
                "properties": {
                    "checkpoint": {"type": "string", "description": "Description of where you are (e.g., 'Completed LSE. Next: UCL')"},
                    "matches_so_far": {"type": "integer", "description": "Number of matches found so far"}
                },
                "required": ["checkpoint"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "finish_task",
            "description": "Call this when you've completed the research task (found enough supervisors or exhausted good options). This ends the agent loop.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "Summary of what was accomplished"},
                    "total_matches": {"type": "integer", "description": "Total number of supervisor matches found"},
                    "recommendation": {"type": "string", "description": "Any recommendations for next steps"}
                },
                "required": ["summary", "total_matches"]
            }
        }
    }
]


def log_event(event_type: str, data: dict):
    """Append event to JSON log file."""
    entry = {
        "timestamp": datetime.now().isoformat(),
        "type": event_type,
        **data
    }
    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(entry) + "\n")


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
    print(f"  [RAG] Searching: {query[:50]}...")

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
                    "text": r["payload"]["text"][:1000],
                    "source": r["payload"].get("source", "unknown"),
                    "score": round(r["score"], 3)
                }
                for r in results
            ]
    except Exception as e:
        print(f"  [!] RAG search error: {e}")
    return []


def web_search(query: str, limit: int = 10) -> list:
    """Search web via SearxNG."""
    print(f"  [WEB] Searching: {query[:50]}...")

    try:
        resp = requests.get(
            f"{SEARXNG_URL}/search",
            params={"q": query, "format": "json"},
            timeout=30
        )
        if resp.status_code == 200:
            data = resp.json()
            results = data.get("results", [])[:limit]
            return [
                {
                    "title": r.get("title", ""),
                    "url": r.get("url", ""),
                    "content": r.get("content", "")[:300]
                }
                for r in results
            ]
    except Exception as e:
        print(f"  [!] Web search error: {e}")
    return []


def update_results(args: dict) -> str:
    """Add structured supervisor entry to results file."""
    name = args.get("supervisor_name", "Unknown")
    university = args.get("university", "Unknown")
    department = args.get("department", "Unknown")
    position = args.get("position", "")
    email = args.get("email", "")
    profile_url = args.get("profile_url", "")
    research_areas = args.get("research_areas", [])
    why_match = args.get("why_good_match", "")
    papers = args.get("relevant_papers", [])

    # Format the entry
    entry = f"""
# {name}

**University:** {university}
**Department:** {department}
**Position:** {position}
**Email:** {email}
**Profile URL:** {profile_url}

**Research Areas:**
{chr(10).join(f'- {area}' for area in research_areas) if research_areas else '- Not specified'}

**Why Good Match:**
{why_match}

**Alignment Score:** High

**Relevant Papers:**
{chr(10).join(f'- {paper}' for paper in papers) if papers else '- To be researched'}
"""

    with open(RESULTS_FILE, "a") as f:
        f.write(entry)

    print(f"  [SAVE] Added supervisor: {name} ({university})")
    log_event("supervisor_added", {"name": name, "university": university})

    return f"Added {name} from {university} to results"


def save_checkpoint(checkpoint: str, matches: int = None) -> str:
    """Save checkpoint to results file."""
    results_content = RESULTS_FILE.read_text()

    checkpoint_text = checkpoint
    if matches is not None:
        checkpoint_text = f"{checkpoint}. Matches so far: {matches}"

    checkpoint_marker = f"[CHECKPOINT: {checkpoint_text}]"

    new_content = re.sub(
        r'\[CHECKPOINT:[^\]]*\]',
        checkpoint_marker,
        results_content
    )
    RESULTS_FILE.write_text(new_content)

    print(f"  [CHECKPOINT] {checkpoint_text}")
    log_event("checkpoint", {"checkpoint": checkpoint_text})

    return f"Checkpoint saved: {checkpoint_text}"


def finish_task(args: dict) -> str:
    """Mark task as complete."""
    summary = args.get("summary", "Task completed")
    total = args.get("total_matches", 0)
    rec = args.get("recommendation", "")

    print(f"\n{'='*60}")
    print("TASK COMPLETED")
    print(f"{'='*60}")
    print(f"Summary: {summary}")
    print(f"Total matches: {total}")
    if rec:
        print(f"Recommendation: {rec}")
    print(f"{'='*60}\n")

    log_event("task_finished", args)

    return "TASK_COMPLETE"


def execute_tool(name: str, arguments: dict) -> str:
    """Execute a tool call and return results."""
    if name == "rag_search":
        results = rag_search(arguments.get("query", ""), arguments.get("limit", 5))
        return json.dumps(results, indent=2)

    elif name == "web_search":
        results = web_search(arguments.get("query", ""), arguments.get("limit", 10))
        return json.dumps(results, indent=2)

    elif name == "update_results":
        return update_results(arguments)

    elif name == "save_checkpoint":
        return save_checkpoint(
            arguments.get("checkpoint", "Unknown position"),
            arguments.get("matches_so_far")
        )

    elif name == "finish_task":
        return finish_task(arguments)

    else:
        return f"Unknown tool: {name}"


def build_system_prompt() -> str:
    """Build the system prompt with all context."""
    instructions = INSTRUCTIONS_FILE.read_text()
    cv = CV_FILE.read_text()
    results = RESULTS_FILE.read_text()

    return f"""You are a PhD supervisor research agent. You MUST use tool calls to complete your task.

# CRITICAL: YOU MUST CALL TOOLS
- DO NOT just describe what you will do
- DO NOT output text without a tool call
- EVERY response must include at least one tool call
- If you want to search, CALL web_search
- If you find a supervisor, CALL update_results
- When done, CALL finish_task

# YOUR MISSION
Find at least 15 PhD supervisors matching the candidate. You currently have 10.

# WORKFLOW (follow this exactly)
1. CALL web_search with query like "Imperial Computing PhD supervisors machine learning"
2. Review results, identify promising supervisors
3. CALL update_results for each good match you find
4. Repeat steps 1-3 for different departments
5. When you have 15+ supervisors, CALL finish_task

# DEPARTMENTS TO SEARCH (in order)
- Imperial Computing (multi-agent systems, ML)
- Queen Mary EECS (computational methods)
- City/Bayes Business School (fintech, quant)
- SOAS (development finance)
- Oxford Economics/Finance
- Cambridge Judge Business School
- Warwick Economics

# EXAMPLE TOOL CALLS
To search: {{"name": "web_search", "arguments": {{"query": "Imperial College Computing PhD supervisors reinforcement learning"}}}}
To save: {{"name": "update_results", "arguments": {{"supervisor_name": "Dr. X", "university": "Imperial", "department": "Computing", "why_good_match": "Expert in multi-agent RL"}}}}
To finish: {{"name": "finish_task", "arguments": {{"summary": "Found 15 supervisors", "total_matches": 15}}}}

# RULES
- No duplicate supervisors (check CURRENT RESULTS below)
- Quality matches only - must align with candidate's research
- Call tools, don't narrate

# INSTRUCTIONS
{instructions}

# CANDIDATE CV
{cv}

# CURRENT RESULTS (10 supervisors already found - DO NOT DUPLICATE)
{results}

NOW CALL web_search to search Imperial Computing. Do not respond with text - call the tool.
"""


def estimate_tokens(text: str) -> int:
    """Rough token estimation."""
    return len(text) // CHARS_PER_TOKEN


def call_llm(messages: list, max_tokens: int = 4000, model: str = None) -> dict:
    """Call LM Studio API with native tool support."""
    model = model or DEFAULT_MODEL

    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "stream": False,
        "tools": TOOLS
    }

    try:
        resp = requests.post(
            f"{LM_STUDIO_URL}/chat/completions",
            json=payload,
            timeout=600
        )
        if resp.status_code == 200:
            return resp.json()
        else:
            print(f"  [!] LLM error: {resp.status_code} - {resp.text[:200]}")
    except Exception as e:
        print(f"  [!] LLM call error: {e}")
    return None


def run_agent_loop(max_iterations: int = 100, model: str = None):
    """Main agent loop - fully autonomous."""
    print("=" * 60)
    print("PhD Supervisor Research Agent (v2 - Autonomous)")
    print(f"Model: {model or DEFAULT_MODEL}")
    print("=" * 60)

    system_prompt = build_system_prompt()
    system_tokens = estimate_tokens(system_prompt)
    print(f"System prompt: ~{system_tokens} tokens")

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "Begin your autonomous research. Check the current results for progress, then continue finding supervisors. You decide what to search and when to stop."}
    ]

    iteration = 0
    total_tokens_used = system_tokens
    task_complete = False
    checkpoint_triggered = False

    while iteration < max_iterations and not task_complete and not checkpoint_triggered:
        iteration += 1
        print(f"\n{'='*20} Iteration {iteration} {'='*20}")

        # Check context usage - warn model if getting full
        if total_tokens_used > MAX_INPUT_TOKENS * 0.85:
            print("[!] Context 85% full - signaling agent...")
            messages.append({
                "role": "user",
                "content": "SYSTEM NOTICE: Context window is 85% full. Consider using save_checkpoint to preserve progress, then the session can restart."
            })

        # Call LLM
        response = call_llm(messages, model=model)
        if not response:
            print("[!] LLM call failed, retrying in 10s...")
            time.sleep(10)
            continue

        choice = response.get("choices", [{}])[0]
        message = choice.get("message", {})

        usage = response.get("usage", {})
        tokens_this_turn = usage.get("total_tokens", 0)
        total_tokens_used += tokens_this_turn
        print(f"Tokens: {tokens_this_turn} | Total: ~{total_tokens_used}")

        tool_calls = message.get("tool_calls", [])

        if tool_calls:
            messages.append(message)

            for tc in tool_calls:
                tool_id = tc.get("id", f"call_{iteration}")
                function = tc.get("function", {})
                tool_name = function.get("name", "")

                args_str = function.get("arguments", "{}")
                try:
                    arguments = json.loads(args_str) if isinstance(args_str, str) else args_str
                except json.JSONDecodeError:
                    arguments = {}

                print(f"  🔧 Tool: {tool_name}")
                result = execute_tool(tool_name, arguments)

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_id,
                    "content": result
                })

                # Check termination conditions
                if tool_name == "finish_task":
                    task_complete = True
                elif tool_name == "save_checkpoint":
                    checkpoint_triggered = True

                log_event("tool_execution", {
                    "tool": tool_name,
                    "arguments": arguments,
                    "iteration": iteration
                })
        else:
            # Model gave text response - just log it and let it continue thinking
            content = message.get("content", "")
            if content:
                print(f"Agent thinking: {content[:200]}...")
                messages.append({"role": "assistant", "content": content})

                log_event("assistant_response", {
                    "iteration": iteration,
                    "content_preview": content[:500],
                    "tokens": usage
                })

            # NO "continue" prompt - model decides what to do next

        time.sleep(0.5)

    print("\n" + "=" * 60)
    print("Agent session ended")
    print(f"Iterations: {iteration}")
    print(f"Task complete: {task_complete}")
    print(f"Checkpoint triggered: {checkpoint_triggered}")
    print(f"Results: {RESULTS_FILE}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="PhD Supervisor Research Agent (Autonomous)")
    parser.add_argument("--continue", dest="continue_run", action="store_true",
                       help="Continue from last checkpoint")
    parser.add_argument("--max-iterations", type=int, default=100,
                       help="Maximum iterations (safety limit)")
    parser.add_argument("--model", type=str, default=None,
                       help=f"Model to use (default: {DEFAULT_MODEL})")
    parser.add_argument("--fast", action="store_true",
                       help=f"Use fast model ({FAST_MODEL})")
    args = parser.parse_args()

    model = args.model
    if args.fast:
        model = FAST_MODEL

    # Check services
    print("Checking services...")

    try:
        resp = requests.get(f"{LM_STUDIO_URL}/models", timeout=5)
        if resp.status_code == 200:
            models = resp.json().get("data", [])
            print(f"  [OK] LM Studio: {len(models)} models loaded")
    except Exception as e:
        print(f"  [!] LM Studio not available: {e}")
        return

    try:
        resp = requests.get(f"{SEARXNG_URL}/search?q=test&format=json", timeout=5)
        print(f"  [OK] SearxNG: responding")
    except Exception as e:
        print(f"  [!] SearxNG not available: {e}")

    try:
        resp = requests.get(f"{QDRANT_URL}/collections/{COLLECTION}", timeout=5)
        if resp.status_code == 200:
            info = resp.json().get("result", {})
            count = info.get("points_count", 0)
            print(f"  [OK] Qdrant: {count} vectors in {COLLECTION}")
    except Exception as e:
        print(f"  [!] Qdrant not available: {e}")

    print()

    # Don't reset if continuing
    if not args.continue_run:
        print("Starting fresh run (use --continue to resume)...")
        initial_results = f"""# PhD Supervisor Research Results

**Target:** 15+ potential supervisor matches
**Focus:** UK universities (London priority)
**Last Updated:** {datetime.now().strftime("%Y-%m-%d %H:%M")}

---

## Progress Tracker

- [ ] LSE - Finance
- [ ] LSE - Political Science
- [ ] LSE - Methodology
- [ ] UCL - Computer Science
- [ ] UCL - Economics
- [ ] UCL - Psychology
- [ ] Imperial - Business School
- [ ] Imperial - Computing
- [ ] King's College - Informatics
- [ ] King's College - Political Economy
- [ ] Queen Mary - Economics
- [ ] Queen Mary - EECS
- [ ] City/Bayes Business School
- [ ] SOAS - Development/Finance
- [ ] Oxford - Economics/Finance
- [ ] Cambridge - Judge Business School
- [ ] Warwick - Economics/Finance

**Current Count:** 0/15 matches

---

## Matches

---

## Search Log

---

[CHECKPOINT: Not started. Agent will begin searching from LSE Finance Department]
"""
        RESULTS_FILE.write_text(initial_results)
    else:
        print("Continuing from last checkpoint...")

    run_agent_loop(max_iterations=args.max_iterations, model=model)


if __name__ == "__main__":
    main()
