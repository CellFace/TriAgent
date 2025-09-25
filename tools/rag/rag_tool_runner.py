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
    root = here.parents[4]  # .../TriAgent
    framework = root / "framework"
    # Resolve default data directory relative to repository
    env_data = os.environ.get("TRIAGENT_DATA_DIR")
    framework_data = Path(env_data).expanduser() if env_data else (framework / "triagent_framework" / "data")
    return {
        "root": root,
        "framework": framework,
        "vector_db_dir": framework_data / "vector_databases",
        "cache_dir": framework_data / "rag_cache",
        # Keep these for compatibility; rag_tool has a robust fallback to triagent_framework/data
        "scraped_biorxiv_dir": framework_data / "scraping" / "scraped" / "biorxiv",
        "scraped_medrxiv_dir": framework_data / "scraping" / "scraped" / "medrxiv",
        "fetched_articles_dir": framework_data / "fetched_full_text",
        "external_resources_dir": framework_data / "external_resources",
        "websearch_dir": framework_data / "websearch",
        "framework_env": framework / "triagent_framework" / ".env",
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
    except Exception:
        sys.path.append(str(Path(__file__).resolve().parent))
        from rag_tool import EnhancedRAGTool

    paths = _resolve_paths()
    _ensure_dirs(paths)
    _load_env(paths["framework_env"])
    # Ensure relative paths like "data/output" resolve under framework/triagent_framework
    os.chdir(str(paths["framework"] / "triagent_framework"))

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
    }

    tool = EnhancedRAGTool(config=config)

    print("📚 Syncing sources (chunk + index per data source)...")
    await tool.execute({"operation": "sync_sources"})

    # Also run websearch for this query and index new results before retrieval
    print("🌐 Running websearch and indexing results...")
    await tool.execute({"operation": "websearch_and_index", "query": query, "max_results": config["per_source_M"]})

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
    }
    out_file = run_dir / "retrieval.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, ensure_ascii=False, indent=2)
    return result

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

