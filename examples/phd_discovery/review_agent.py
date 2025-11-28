#!/usr/bin/env python3
"""
PhD Proposal Review Agent

Takes the enriched_results.md and:
1. Reviews each synthesized proposal for accuracy/quality
2. Fills gaps and enhances with candidate's full profile
3. Generates refined, application-ready proposals

Runs on PurrPower's LM Studio (30B model)
"""

import os
import re
import json
import time
import requests
from pathlib import Path
from datetime import datetime

# Configuration - PurrPower LM Studio
LM_STUDIO_URL = "http://localhost:1234/v1"
QDRANT_URL = "http://192.168.1.124:30333"
TEI_URL = "http://192.168.1.124:30082"
COLLECTION = "scraped_docs"

# Model - 30B beast
MODEL = "qwen3-30b-a3b-thinking-2507-claude-4.5-sonnet-high-reasoning-distill"

AGENT_DIR = Path(__file__).parent
ENRICHED_FILE = AGENT_DIR / "enriched_results.md"
RESULTS_FILE = AGENT_DIR / "results.md"
REVIEWED_FILE = AGENT_DIR / "reviewed_proposals.md"

# Candidate profile - the real shit
CANDIDATE_PROFILE = """
## Murad Farzulla - Candidate Profile

### Current Status
- **Age:** 22
- **Current:** MSc Finance Analytics, King's College London (expected 2025)
  - Current average: 68% (on track for Distinction at 70%+)
- **Undergraduate:** BSc Accounting & Finance, SOAS University of London
  - Result: First Class Honours

### Online Presence
- **Personal Brand:** farzulla.com (Studio Farzulla - creative/technical portfolio)
- **Research Org:** farzulla.org (Farzulla Research - academic publications)
- **Projects:** resurrexi.dev, resurrexi.io (technical infrastructure)
- **GitHub:** Active open-source contributor

### Published Research (7 Preprints as of Nov 2025)

1. **"Cryptocurrency Event Study: Infrastructure vs Regulatory Shocks"** (v2.0.1, Nov 2025)
   - SSRN: 5788082 | Zenodo DOI: 10.5281/zenodo.17677682
   - Key findings: Infrastructure events → 5.7× larger volatility shocks than regulatory (p=0.0008)
   - Methods: Custom TARCH-X/GJR-GARCH with MLE (standard libs don't support GARCH-X)
   - Network analysis: ETH identified as systemic risk hub (not BTC), 5× crisis amplification
   - GDELT sentiment decomposition for event classification

2. **"Trauma as Bad Training Data"** (v2.0.0, Nov 2025)
   - Zenodo DOI: 10.5281/zenodo.17681336 | Code DOI: 10.5281/zenodo.17681161
   - Computational reframing of developmental psychology through ML lens
   - PyTorch validation: 1,247× gradient cascade, weight instability, catastrophic forgetting
   - Four trauma categories mapped to ML training data pathologies
   - 39 pages, 71 references, multi-agent review validation

3. **"Doctrine of Consensual Sovereignty (DoCS)"** (v1.0.1, Nov 2025)
   - Zenodo DOI: 10.5281/zenodo.17684676 | Code DOI: 10.5281/zenodo.17684679
   - Operationalizes political legitimacy via stakes-weighted consent alignment
   - 7 minimal axioms → 3 theorems (consent-holding necessity, inevitable friction, minimal absolutism)
   - Monte Carlo validation: 1000 runs × 50 periods, 98.5% friction reduction with stakes-weighting

4. **"Asymptotic Protection: Perfect Hedge Theory"** (v1.0.0, Nov 2025)
   - Theoretical impossibility of complete hedging (Harrison-Kreps 1979)
   - Partial hedging extracts rents via necessity taxes
   - Offshore finance enables regulatory arbitrage

5. **"The Hedging Paradox: AML 4th Stage Extension"** (v1.0.0, Nov 2025)
   - Extends AML framework with 4th "hedging" stage
   - Case studies: Azerbaijan SOFAZ + London real estate, Nigeria oil swaps

6-7. Additional working papers in progress

### Technical Skills
- **Languages:** Python (advanced), R, SQL, LaTeX
- **ML/Stats:** PyTorch, scikit-learn, custom MLE implementations, GARCH family models
- **Infrastructure:** Kubernetes (K3s frankencluster), Docker, Linux administration
- **Data:** Qdrant vector DB, PostgreSQL, time-series analysis, network analysis
- **LLM/AI:** Local LLM deployment (Ollama, LM Studio), RAG systems, multi-agent orchestration
- **Security:** Autonomous red team research, adversarial systems analysis

### Research Philosophy: Adversarial Systems
Establishing a new interdisciplinary field treating all domains as adversarial environments where optimal outcomes require balancing competing interests. Unifying framework across:
- Political governance (consent vs competence)
- Financial markets (stability vs innovation)
- Human development (trauma as maladaptive learning)
- AI alignment (competing objectives in multi-agent systems)

### Unique Value Proposition
- **Interdisciplinary by design:** Finance background → security research → computational social science
- **Builder mentality:** 7 preprints in <6 months, all with working code implementations
- **Novel combinations:** First to apply ML training data framework to trauma, first adversarial systems formalization
- **Technical depth:** Custom implementations where standard tools fail (GARCH-X, stakes-weighted consent)
- **Research velocity:** 24-48 hour deep dives, pattern-matching across domains
"""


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


def call_lm_studio(prompt: str, system: str = None, max_tokens: int = 3000) -> str:
    """Call LM Studio API for completion."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    try:
        resp = requests.post(
            f"{LM_STUDIO_URL}/chat/completions",
            json={
                "model": MODEL,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": 0.7,
                "stream": False
            },
            timeout=600
        )
        if resp.status_code == 200:
            return resp.json()["choices"][0]["message"]["content"]
        else:
            print(f"  [!] LM Studio error: {resp.status_code}")
    except Exception as e:
        print(f"  [!] LM Studio call failed: {e}")
    return ""


def parse_enriched_results(content: str) -> list:
    """Parse enriched_results.md into supervisor entries."""
    entries = []

    # Split by ## headers (supervisor entries)
    pattern = r'\n## \d+\. ([^\n]+)\n'
    parts = re.split(pattern, content)

    for i in range(1, len(parts), 2):
        if i+1 < len(parts):
            name = parts[i].strip()
            entry_content = parts[i+1].strip()

            # Extract university
            uni_match = re.search(r'\*\*University:\*\*\s*([^\n]+)', entry_content)
            university = uni_match.group(1).strip() if uni_match else "Unknown"

            # Extract existing proposal
            proposal_match = re.search(r'### Synthesized Research Proposal\n(.+?)(?=\n---|\Z)', entry_content, re.DOTALL)
            existing_proposal = proposal_match.group(1).strip() if proposal_match else ""

            entries.append({
                "name": name,
                "university": university,
                "full_content": entry_content,
                "existing_proposal": existing_proposal
            })

    return entries


def review_proposal(entry: dict) -> str:
    """Review and enhance a proposal with 30B model."""

    # Get additional RAG context
    rag_results = rag_search(f"{entry['name']} {entry['university']} research publications", limit=3)
    rag_context = "\n".join([f"[{r['source']}]: {r['text'][:500]}" for r in rag_results])

    system_prompt = """You are a PhD application strategist reviewing draft research proposals. Your task is to:

1. VERIFY: Check if the proposal makes sense given the supervisor's actual research
2. ENHANCE: Add specific connections to the candidate's published work
3. STRENGTHEN: Make the "why this pairing" argument more compelling
4. IDENTIFY GAPS: Note any missing elements or weak arguments
5. REFINE: Produce a polished, application-ready proposal summary

Be specific. Reference actual papers, methods, and findings. This candidate has 7 preprints - USE THEM.
The candidate is 22, finishing MSc at King's with potential distinction, has First from SOAS.
They have actual published research with DOIs - this is rare for a PhD applicant."""

    user_prompt = f"""## SUPERVISOR ENTRY
{entry['full_content']}

## EXISTING PROPOSAL (from 14B synthesis)
{entry['existing_proposal']}

## CANDIDATE'S FULL PROFILE
{CANDIDATE_PROFILE}

## ADDITIONAL RAG CONTEXT
{rag_context}

## TASK
Review and enhance this proposal. Output format:

### Review Notes
[What's good, what's weak, what's missing]

### Enhanced Proposal

**Research Direction:** [Refined 1-2 sentence thesis]

**Key Research Questions:**
1. [Specific, grounded in both parties' work]
2. [Specific]
3. [Specific]

**Methodological Fit:**
[How candidate's proven skills (GARCH-X, network analysis, Monte Carlo, PyTorch) align with supervisor's methods]

**Publication Synergies:**
[Which of candidate's 7 preprints connect to supervisor's work and how]

**Unique Value Proposition:**
[Why this 22-year-old with 7 preprints is an unusual and valuable candidate]

**Concrete Next Steps:**
[What specific project could start immediately]
"""

    print(f"  [LLM] Reviewing proposal for {entry['name']}...")
    response = call_lm_studio(user_prompt, system_prompt, max_tokens=2500)

    return response


def main():
    print("=" * 60)
    print("PhD Proposal Review Agent (30B)")
    print(f"Using LM Studio at {LM_STUDIO_URL}")
    print("=" * 60)

    # Check LM Studio
    try:
        resp = requests.get(f"{LM_STUDIO_URL}/models", timeout=5)
        if resp.status_code == 200:
            models = resp.json().get("data", [])
            print(f"  [OK] LM Studio: {len(models)} models loaded")
        else:
            print(f"  [!] LM Studio error")
            return
    except Exception as e:
        print(f"  [!] LM Studio not available: {e}")
        return

    # Load enriched results
    if not ENRICHED_FILE.exists():
        print(f"  [!] Enriched file not found: {ENRICHED_FILE}")
        return

    enriched_content = ENRICHED_FILE.read_text()
    entries = parse_enriched_results(enriched_content)
    print(f"\n  Found {len(entries)} supervisor entries to review")

    # Initialize output
    reviewed = f"""# Reviewed PhD Proposals

**Generated:** {datetime.now().strftime("%Y-%m-%d %H:%M")}
**Reviewed by:** 30B model with full candidate profile
**Total Supervisors:** {len(entries)}

---

"""

    # Process each entry
    for i, entry in enumerate(entries, 1):
        print(f"\n{'='*40}")
        print(f"Reviewing {i}/{len(entries)}: {entry['name']}")
        print(f"University: {entry['university']}")
        print("=" * 40)

        review = review_proposal(entry)

        reviewed += f"""
## {i}. {entry['name']} ({entry['university']})

{review}

---

"""

        # Save progress
        REVIEWED_FILE.write_text(reviewed)
        print(f"  [SAVED] Progress saved to {REVIEWED_FILE}")

        time.sleep(1)

    print("\n" + "=" * 60)
    print("Review complete!")
    print(f"Reviewed proposals saved to: {REVIEWED_FILE}")
    print("=" * 60)


if __name__ == "__main__":
    main()
