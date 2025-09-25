"""
Deep Research Agent for TriAgent Framework

This agent wraps the integrated Open Research + RAG pipeline implemented in
framework.triagent_framework.agents.open_research.deep_researcher and exposes a
BaseAgent-compatible interface for use within the graph.
"""

from __future__ import annotations

import os
import json
from pathlib import Path
from typing import Dict, Any, Optional, List

from .base_agent import BaseAgent, AgentConfig


class DeepResearchAgent(BaseAgent):
    """
    Agent that runs deep research using Bedrock LLMs and the local RAG runner.
    """

    def __init__(self, config: Optional[AgentConfig] = None):
        # Default configuration for tracing/log output only; model isn't invoked directly here
        default_config = AgentConfig(
            model_name="anthropic:claude-sonnet-4-20250514",
            temperature=0.0,
            max_tokens=None,
            system_prompt="You are the Deep Research Agent orchestrating Open Research + RAG.",
            tools=[],
            memory_enabled=True,
            output_dir="data/output",
        )
        if config:
            # Merge user config
            for k, v in config.items():
                if k in default_config:
                    default_config[k] = v

        super().__init__("deep_research_agent", default_config)

    async def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute deep research.

        Expected input_data keys:
        - user_goal: str
        - brief_1: dict or str
        - brief_2: dict or str
        """
        user_goal = str(input_data.get("user_goal", ""))
        brief_1 = input_data.get("brief_1", {})
        brief_2 = input_data.get("brief_2", "")

        # Pass briefs to deep_researcher via environment variables
        try:
            os.environ["TRIAGENT_BRIEF_1_JSON"] = json.dumps(brief_1, ensure_ascii=False) if isinstance(brief_1, dict) else str(brief_1)
        except Exception:
            os.environ["TRIAGENT_BRIEF_1_JSON"] = str(brief_1)
        os.environ["TRIAGENT_BRIEF_2_TEXT"] = brief_2 if isinstance(brief_2, str) else json.dumps(brief_2, ensure_ascii=False)
        os.environ["TRIAGENT_RAG_SINGLE_PROCESS"] = os.environ.get("TRIAGENT_RAG_SINGLE_PROCESS", "1")

        # Results path for partial/final outputs (optional)
        try:
            results_dir = Path("framework/triagent_framework/agents/open_research")
            results_dir.mkdir(parents=True, exist_ok=True)
            os.environ["TRIAGENT_RESULTS_PATH"] = str((results_dir / "results.json").resolve())
        except Exception:
            pass

        # Import and run the integrated researcher
        from triagent_framework.agents.open_research.deep_researcher import run_research as _run_research
        result = _run_research(user_goal)

        # Normalize evidence from retrieved.per_source_results
        retrieved = result.get("retrieved", {}) if isinstance(result, dict) else {}
        per_source = retrieved.get("per_source_results", {}) if isinstance(retrieved, dict) else {}
        evidence_store: List[Dict[str, Any]] = []
        for source, items in (per_source or {}).items():
            for it in (items or []):
                rec = it if isinstance(it, dict) else {}
                meta = rec.get("metadata", {}) if isinstance(rec.get("metadata", {}), dict) else {}
                # Promote url/doi
                if "url" not in meta and isinstance(rec.get("url"), str):
                    meta["url"] = rec.get("url")
                if "doi" not in meta and isinstance(rec.get("doi"), str):
                    meta["doi"] = rec.get("doi")

                title = rec.get("title") or meta.get("title") or ""
                content = rec.get("content") or rec.get("page_content") or rec.get("abstract") or meta.get("abstract") or ""
                relevance = rec.get("re_rank_score", rec.get("similarity_score", 0.0))
                try:
                    relevance = float(relevance)
                except Exception:
                    relevance = 0.0

                url = meta.get("url"); doi = meta.get("doi")
                if not (url or doi):
                    continue
                if not isinstance(content, str) or len(content.strip()) < 120:
                    continue
                if not isinstance(title, str) or not title.strip():
                    title = (content.strip()[:80] + "...") if len(content.strip()) > 80 else content.strip()

                if "publication_date" not in meta and isinstance(rec.get("publication_date"), str):
                    meta["publication_date"] = rec.get("publication_date")
                if "authors" not in meta and isinstance(rec.get("authors"), list):
                    meta["authors"] = rec.get("authors")

                evidence_store.append({
                    "title": title,
                    "content": content,
                    "source_type": source,
                    "tool_used": "deep_research_rag_runner",
                    "relevance_score": relevance,
                    "grounding_score": 0.0,
                    "provenance": {"source": source, "vector_db": source},
                    "metadata": meta,
                    "source_citation": (doi or url) if isinstance(doi or url, str) else "",
                })

        payload = {
            "status": "success",
            "user_goal": user_goal,
            "retrieved": retrieved,
            "assigned_topics": result.get("assigned_topics", []),
            "conversation": result.get("conversation", []),
            "final_summary": result.get("final_summary", ""),
            "evidence_store": evidence_store,
        }
        return payload

