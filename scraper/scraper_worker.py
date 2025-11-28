#!/usr/bin/env python3
"""
Scraper Worker - K8s Job worker for distributed web scraping
Fetches URL → extracts text → chunks → embeds via TEI → upserts to Qdrant

Features:
  - Trafilatura for fast static sites
  - Playwright fallback for JS-heavy sites
  - Configurable via env vars

Usage:
  As K8s Job pod: Gets URL from SCRAPE_URL env var or indexed from URLS_FILE
  Standalone: python scraper_worker.py "https://example.com"
"""

import os
import sys
import json
import time
import hashlib
from typing import List, Optional
from urllib.parse import urlparse
import requests

try:
    import trafilatura
    from trafilatura.settings import use_config
except ImportError:
    print("Installing trafilatura...")
    os.system("pip install trafilatura")
    import trafilatura
    from trafilatura.settings import use_config

try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import PointStruct, VectorParams, Distance
except ImportError:
    print("Installing qdrant-client...")
    os.system("pip install qdrant-client")
    from qdrant_client import QdrantClient
    from qdrant_client.models import PointStruct, VectorParams, Distance

# Playwright is optional - only used as fallback
PLAYWRIGHT_AVAILABLE = False
try:
    from playwright.sync_api import sync_playwright
    PLAYWRIGHT_AVAILABLE = True
except ImportError:
    pass

# Configuration from env vars (K8s friendly)
QDRANT_URL = os.getenv("QDRANT_URL", "http://192.168.1.124:30333")
TEI_URL = os.getenv("TEI_URL", "http://192.168.1.124:30082")
COLLECTION = os.getenv("COLLECTION", "scraped_docs")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "768"))
USE_PLAYWRIGHT = os.getenv("USE_PLAYWRIGHT", "auto")  # "auto", "always", "never"

# User agent for requests
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"

# Trafilatura config for better extraction
TRAF_CONFIG = use_config()
TRAF_CONFIG.set("DEFAULT", "EXTRACTION_TIMEOUT", "30")
TRAF_CONFIG.set("DEFAULT", "USER_AGENT", USER_AGENT)


def fetch_with_playwright(url: str) -> Optional[str]:
    """Fetch URL using Playwright for JS-heavy sites."""
    if not PLAYWRIGHT_AVAILABLE:
        print("  ✗ Playwright not available")
        return None

    try:
        print(f"  🎭 Using Playwright for JS rendering...")
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(user_agent=USER_AGENT)
            page = context.new_page()

            # Navigate and wait for network idle
            page.goto(url, wait_until="networkidle", timeout=30000)

            # Wait a bit more for any lazy-loaded content
            page.wait_for_timeout(2000)

            # Get the rendered HTML
            html = page.content()
            browser.close()

            if html:
                # Use trafilatura to extract from rendered HTML
                text = trafilatura.extract(
                    html,
                    include_comments=False,
                    include_tables=True,
                    include_links=False,
                    include_images=False,
                    output_format="txt"
                )
                if text and len(text) > 100:
                    print(f"  ✓ Playwright extracted {len(text):,} characters")
                    return text

            print("  ✗ Playwright: No content extracted")
            return None

    except Exception as e:
        print(f"  ✗ Playwright error: {e}")
        return None


def fetch_with_trafilatura(url: str) -> Optional[str]:
    """Fetch URL content using trafilatura (handles JS-light sites well)."""
    try:
        # trafilatura handles fetching + extraction in one go
        downloaded = trafilatura.fetch_url(url, config=TRAF_CONFIG)
        if not downloaded:
            return None

        # Extract main content (removes boilerplate, nav, ads, etc.)
        text = trafilatura.extract(
            downloaded,
            include_comments=False,
            include_tables=True,
            include_links=False,
            include_images=False,
            output_format="txt",
            config=TRAF_CONFIG
        )

        if text and len(text) > 100:
            print(f"  ✓ Trafilatura extracted {len(text):,} characters")
            return text

        return None

    except Exception as e:
        print(f"  ✗ Trafilatura error: {e}")
        return None


def fetch_url(url: str) -> Optional[str]:
    """
    Fetch URL content with fallback strategy:
    1. Try trafilatura first (fast, handles most static sites)
    2. Fall back to Playwright for JS-heavy sites
    """
    print(f"  Fetching: {url}")

    # Determine strategy
    if USE_PLAYWRIGHT == "always" and PLAYWRIGHT_AVAILABLE:
        return fetch_with_playwright(url)
    elif USE_PLAYWRIGHT == "never":
        text = fetch_with_trafilatura(url)
        if not text:
            print(f"  ✗ Failed to fetch URL (Playwright disabled)")
        return text

    # Auto mode: try trafilatura first, fallback to playwright
    text = fetch_with_trafilatura(url)

    if text:
        return text

    # Fallback to Playwright
    if PLAYWRIGHT_AVAILABLE:
        print(f"  ⚡ Trafilatura failed, trying Playwright fallback...")
        return fetch_with_playwright(url)

    print(f"  ✗ Failed to fetch URL (no Playwright fallback available)")
    return None


def chunk_text(text: str, chunk_size: int = 2000, overlap: int = 200) -> List[str]:
    """Chunk text into overlapping segments for embedding."""
    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = start + chunk_size
        chunk = text[start:end]

        # Try to break at sentence boundary
        if end < text_len:
            last_break = max(
                chunk.rfind('.'),
                chunk.rfind('\n'),
                chunk.rfind('?'),
                chunk.rfind('!')
            )
            if last_break > chunk_size // 2:
                chunk = chunk[:last_break + 1]

        chunks.append(chunk.strip())
        start = start + chunk_size - overlap

    return [c for c in chunks if len(c) > 100]


def get_embedding(text: str) -> Optional[List[float]]:
    """Get embedding vector from TEI server."""
    try:
        resp = requests.post(
            f"{TEI_URL}/embed",
            json={"inputs": text},
            timeout=30
        )
        if resp.status_code == 200:
            return resp.json()[0]
        else:
            print(f"  ✗ TEI error: {resp.status_code}")
            return None
    except Exception as e:
        print(f"  ✗ Embedding error: {e}")
        return None


def generate_chunk_id(url: str, chunk_idx: int) -> int:
    """Generate unique ID for a chunk."""
    id_string = f"{url}_{chunk_idx}"
    hash_bytes = hashlib.md5(id_string.encode()).digest()
    return int.from_bytes(hash_bytes[:8], byteorder='big') % (2**63 - 1)


def ensure_collection(client: QdrantClient, collection: str):
    """Create collection if it doesn't exist."""
    try:
        client.get_collection(collection)
        print(f"✓ Collection '{collection}' exists")
    except Exception:
        print(f"Creating collection '{collection}'...")
        client.create_collection(
            collection_name=collection,
            vectors_config=VectorParams(
                size=EMBEDDING_DIM,
                distance=Distance.COSINE
            )
        )
        print(f"✓ Collection created")


def scrape_and_index(url: str, collection: str = None) -> dict:
    """
    Main scraping pipeline: fetch → extract → chunk → embed → upsert
    Returns stats dict.
    """
    collection = collection or COLLECTION
    stats = {
        "url": url,
        "success": False,
        "chars_extracted": 0,
        "chunks_indexed": 0,
        "error": None
    }

    print(f"\n{'='*60}")
    print(f"🕷️  Scraping: {url}")
    print(f"{'='*60}")

    # 1. Fetch and extract
    text = fetch_url(url)
    if not text:
        stats["error"] = "Failed to fetch or extract content"
        return stats

    stats["chars_extracted"] = len(text)

    # 2. Chunk
    print(f"  Chunking text...")
    chunks = chunk_text(text)
    print(f"  ✓ Created {len(chunks)} chunks")

    if not chunks:
        stats["error"] = "No valid chunks created"
        return stats

    # 3. Connect to Qdrant
    print(f"  Connecting to Qdrant: {QDRANT_URL}")
    client = QdrantClient(url=QDRANT_URL)
    ensure_collection(client, collection)

    # 4. Embed and store
    points = []
    domain = urlparse(url).netloc

    for idx, chunk in enumerate(chunks):
        vector = get_embedding(chunk)
        if vector is None:
            print(f"  ✗ Failed to embed chunk {idx}")
            continue

        point_id = generate_chunk_id(url, idx)
        point = PointStruct(
            id=point_id,
            vector=vector,
            payload={
                "text": chunk,
                "source": url,
                "domain": domain,
                "chunk_index": idx,
                "total_chunks": len(chunks),
                "scraped_at": time.time()
            }
        )
        points.append(point)

        if (idx + 1) % 5 == 0:
            print(f"  Embedded {idx + 1}/{len(chunks)} chunks...")

    # 5. Batch upsert
    if points:
        print(f"  Upserting {len(points)} chunks to Qdrant...")
        client.upsert(collection_name=collection, points=points)
        stats["chunks_indexed"] = len(points)
        stats["success"] = True
        print(f"  ✓ Successfully indexed {len(points)} chunks")
    else:
        stats["error"] = "No chunks embedded successfully"

    return stats


def main():
    """Entry point - gets URL from args, env var, or indexed file."""

    # Priority 1: Command line argument
    if len(sys.argv) > 1:
        url = sys.argv[1]
        collection = sys.argv[2] if len(sys.argv) > 2 else COLLECTION
        result = scrape_and_index(url, collection)
        print(f"\n📊 Result: {json.dumps(result, indent=2)}")
        sys.exit(0 if result["success"] else 1)

    # Priority 2: SCRAPE_URL env var (single URL mode)
    url = os.getenv("SCRAPE_URL")
    if url:
        result = scrape_and_index(url)
        print(f"\n📊 Result: {json.dumps(result, indent=2)}")
        sys.exit(0 if result["success"] else 1)

    # Priority 3: K8s indexed Job mode
    # Uses JOB_COMPLETION_INDEX to pick URL from URLS list
    job_index = os.getenv("JOB_COMPLETION_INDEX")
    urls_json = os.getenv("SCRAPE_URLS")  # JSON array of URLs

    if job_index is not None and urls_json:
        try:
            urls = json.loads(urls_json)
            idx = int(job_index)
            if idx < len(urls):
                url = urls[idx]
                result = scrape_and_index(url)
                print(f"\n📊 Result: {json.dumps(result, indent=2)}")
                sys.exit(0 if result["success"] else 1)
            else:
                print(f"Job index {idx} >= URL count {len(urls)}, nothing to do")
                sys.exit(0)
        except Exception as e:
            print(f"Error parsing job config: {e}")
            sys.exit(1)

    # No URL provided
    print("Usage:")
    print("  scraper_worker.py <url> [collection]")
    print("  SCRAPE_URL=<url> scraper_worker.py")
    print("  JOB_COMPLETION_INDEX=N SCRAPE_URLS='[\"url1\",\"url2\"]' scraper_worker.py")
    sys.exit(1)


if __name__ == "__main__":
    main()
