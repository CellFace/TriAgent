#!/usr/bin/env python
"""
Minimal RAG Tool Runner

Usage:
  python rag_tool_runner.py "your query"

This is a thin interface that:
- Resolves framework data directories
- Ensures directories exist
- Loads .env from framework if present
- Calls EnhancedRAGTool to sync sources (chunk+index)
- Retrieves per-source results with re-ranking
- Prints concise results and emits JSON for programmatic use

All core logic lives in rag_tool.py
"""

import asyncio
import json
import os
import sys
from pathlib import Path
from datetime import datetime
import uuid as _uuid


def _resolve_paths() -> dict:
    here = Path(__file__).resolve()
    # Go up to framework root: tools/rag/rag_tool_runner.py -> tools/rag -> tools -> framework
    framework_root = here.parents[3]
    # Resolve default data directory relative to framework
    env_data = os.environ.get("TRIAGENT_DATA_DIR")
    framework_data = Path(env_data).expanduser() if env_data else (framework_root / "data")
    return {
        "root": framework_root.parent,  # Project root
        "framework": framework_root,
        "vector_db_dir": framework_data / "vector_databases",
        "cache_dir": framework_data / "rag_cache",
        # Data directories
        "scraped_biorxiv_dir": framework_data / "scraping" / "scraped" / "biorxiv",
        "scraped_medrxiv_dir": framework_data / "scraping" / "scraped" / "medrxiv",
        "fetched_articles_dir": framework_data / "fetched_full_text",
        "external_resources_dir": framework_data / "external_resources",
        "websearch_dir": framework_data / "websearch",
        "framework_env": framework_root / ".env",
    }


def _ensure_dirs(paths: dict) -> None:
    for key in [
        "vector_db_dir",
        "cache_dir",
        "fetched_articles_dir",
        "external_resources_dir",
        "websearch_dir",
    ]:
        Path(paths[key]).mkdir(parents=True, exist_ok=True)
    # Ensure per-DB subfolders exist under vector_db_dir
    vdb = Path(paths["vector_db_dir"]) if isinstance(paths["vector_db_dir"], (str, Path)) else paths["vector_db_dir"]
    for name in ["scraped_articles", "external", "fetched_articles", "websearch"]:
        (vdb / name).mkdir(parents=True, exist_ok=True)


def _load_env(env_path: Path) -> None:
    try:
        from dotenv import load_dotenv  # type: ignore
    except Exception:
        return
    if env_path.exists():
        load_dotenv(env_path)


async def _execute_rag(query: str) -> dict:
    # Local import to avoid path issues
    try:
        from rag_tool import EnhancedRAGTool
        from rag_server_manager import RAGServerManager
    except Exception:
        sys.path.append(str(Path(__file__).resolve().parent))
        from rag_tool import EnhancedRAGTool
        from rag_server_manager import RAGServerManager

    paths = _resolve_paths()
    _ensure_dirs(paths)
    _load_env(paths["framework_env"])
    # Ensure relative paths like "data/output" resolve under framework root (triagent)
    os.chdir(str(paths["framework"]))

    # Check if server mode is enabled
    server_mode = os.environ.get("TRIAGENT_RAG_SERVER_MODE", "false").lower() == "true"
    server_manager = None
    
    if server_mode:
        print("🚀 Checking RAG server mode...")
        try:
            # Check if ChromaDB server is already running
            import requests
            chroma_url = os.environ.get("TRIAGENT_CHROMA_SERVER_URL", "http://localhost:8000")
            try:
                response = requests.get(f"{chroma_url}/api/v2/heartbeat", timeout=2)
                if response.status_code == 200:
                    print("✅ ChromaDB server already running, reusing existing server")
                    server_mode = True
                else:
                    raise Exception("Server not healthy")
            except Exception:
                print("🚀 Starting new ChromaDB server...")
                # Start ChromaDB server
                server_manager = RAGServerManager(str(paths["vector_db_dir"]))
                if not await server_manager.start_server():
                    print("❌ Failed to start ChromaDB server, falling back to local mode")
                    server_mode = False
                else:
                    print("✅ ChromaDB server started successfully")
        except Exception as e:
            print(f"❌ Server mode initialization failed: {e}")
            server_mode = False

    config = {
        "vector_db_dir": str(paths["vector_db_dir"]),
        "cache_dir": str(paths["cache_dir"]),
        "vector_db_type": os.environ.get("TRIAGENT_VECTOR_DB", "chroma"),
        "scraped_biorxiv_dir": str(paths["scraped_biorxiv_dir"]),
        "scraped_medrxiv_dir": str(paths["scraped_medrxiv_dir"]),
        "fetched_articles_dir": str(paths["fetched_articles_dir"]),
        "external_resources_dir": str(paths["external_resources_dir"]),
        "websearch_dir": str(paths["websearch_dir"]),
        "per_source_M": int(os.environ.get("PER_SOURCE_M", "20")),
        "per_source_N": int(os.environ.get("PER_SOURCE_N", "5")),
        "enable_integrated_tools": True,
        "max_articles_per_source": int(os.environ.get("TRIAGENT_MAX_ARTICLES", "5")),  # 0 means no limit
        # Server mode configuration
        "server_mode": server_mode,
        "chroma_server_url": os.environ.get("TRIAGENT_CHROMA_SERVER_URL", "http://localhost:8000"),
        "max_concurrent_requests": int(os.environ.get("TRIAGENT_MAX_CONCURRENT", "32")),
        "enable_cache": os.environ.get("TRIAGENT_ENABLE_CACHE", "true").lower() == "true",
        "cache_ttl": int(os.environ.get("TRIAGENT_CACHE_TTL", "300")),
        "redis_url": os.environ.get("TRIAGENT_REDIS_URL", "redis://localhost:6379")
    }

    tool = EnhancedRAGTool(config=config)

    try:
        # Check if data sources are already indexed to avoid re-syncing
        vector_db_dir = Path(config["vector_db_dir"])
        scraped_articles_dir = vector_db_dir / "scraped_articles"
        fetched_articles_dir = vector_db_dir / "fetched_articles"
        websearch_dir = vector_db_dir / "websearch"
        external_dir = vector_db_dir / "external"
        
        # Check if any of the main collections exist
        collections_exist = (
            scraped_articles_dir.exists() and any(scraped_articles_dir.iterdir()) or
            fetched_articles_dir.exists() and any(fetched_articles_dir.iterdir()) or
            websearch_dir.exists() and any(websearch_dir.iterdir()) or
            external_dir.exists() and any(external_dir.iterdir())
        )
        
        if collections_exist:
            print("📚 Data sources already indexed, skipping sync...")
        else:
            print("📚 Syncing sources (chunk + index per data source)...")
            await tool.execute({"operation": "sync_sources"})

        # Enable websearch but prevent re-indexing of existing data sources
        # Only run websearch if we don't have recent websearch data
        websearch_recent = False
        if websearch_dir.exists():
            # Check if websearch directory has recent files (within last hour)
            import time
            current_time = time.time()
            for file_path in websearch_dir.rglob("*.json"):
                if current_time - file_path.stat().st_mtime < 3600:  # 1 hour
                    websearch_recent = True
                    break
        
        if not websearch_recent:
            print("🌐 Running websearch and indexing results...")
            await tool.execute({"operation": "websearch_and_index", "query": query, "max_results": config["per_source_M"]})
        else:
            print("🌐 Recent websearch data found, skipping websearch...")

        print("🔎 Retrieving per source with re-ranking...")
        response = await tool.execute({
            "operation": "retrieve_per_source",
            "query": query,
            "M": config["per_source_M"],
            "N": config["per_source_N"],
        })

        result = response.get("result", response)
        # Persist retrieval JSON silently (no path print)
        retrieval_root = (Path(config["vector_db_dir"]).parent / "retrieval").resolve()
        run_uuid = _uuid.uuid4().hex
        run_dir = retrieval_root / run_uuid
        run_dir.mkdir(parents=True, exist_ok=True)
        out_payload = {
            "query": query,
            "timestamp": datetime.utcnow().isoformat(),
            "params": {"M": config["per_source_M"], "N": config["per_source_N"]},
            "result": result,
            "server_mode": server_mode,
            "config": config
        }
        out_file = run_dir / "retrieval.json"
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(out_payload, f, ensure_ascii=False, indent=2)
        return result
        
    finally:
        # Clean shutdown
        if server_manager:
            await server_manager.stop_server()
            print("🛑 RAG server stopped")

async def _main() -> None:
    if len(sys.argv) < 2:
        print('Usage: python rag_tool_runner.py "your query"')
        sys.exit(1)
    query = sys.argv[1]

    result = await _execute_rag(query)
    per_source = result.get("per_source_results", {})

    print("\n" + "=" * 80)
    print("🎯 FINAL RESULTS")
    print("=" * 80)
    print(f"Query: '{query}'")
    print(f"Sources: {', '.join(per_source.keys())}")

    for src, items in per_source.items():
        print(f"\n📋 TOP RESULTS for {src}:")
        for i, doc in enumerate(items, 1):
            title = doc.get("title", "No title")
            score = doc.get("re_rank_score", 0.0)
            print(f"{i:02d}. {title}  (score={score:.4f})")

    print("\nJSON_RESULT_START")
    print(json.dumps(result))
    print("JSON_RESULT_END\n")

def run_rag(query: str) -> dict:
    """Synchronous wrapper to execute RAG and return the retrieval dictionary.

    Usage from other scripts:
        from rag_tool_runner import run_rag
        result = run_rag("my query")
    """
    return asyncio.run(_execute_rag(query))


if __name__ == "__main__":
    asyncio.run(_main())