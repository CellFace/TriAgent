from __future__ import annotations

import asyncio
from typing import Dict, Any, Optional, List

from .base_agent import BaseAgent, AgentConfig
from .research_supervisor_agent import ResearchSupervisorAgent
from .research_sub_agent import ResearchSubAgent
try:
    from ..core.configuration import load_configuration
except ImportError:
    from core.configuration import load_configuration


class DeepResearchAgentSupervised(BaseAgent):
    """
    Supervisor/sub-agent deep research agent.

    - Plans topics via ResearchSupervisorAgent
    - Dispatches topics to ResearchSubAgent instances (parallel, capped)
    - Aggregates findings and evidence

    Returns a payload aligned with DeepResearchAgent for compatibility.
    """

    def __init__(self, config: Optional[AgentConfig] = None):
        cfg = load_configuration()
        default_config = AgentConfig(
            model_name=cfg.research_model,
            temperature=cfg.research_temperature,
            max_tokens=None,
            system_prompt="You are the Deep Research Supervisor orchestrating topic planning and parallel research.",
            tools=[],
            memory_enabled=True,
            output_dir="data/output",
        )
        if config:
            for k, v in config.items():
                if k in default_config:
                    default_config[k] = v
        super().__init__("deep_research_agent_supervised", default_config)

        self.cfg = cfg
        self.supervisor = ResearchSupervisorAgent()
        self.max_concurrent = cfg.max_concurrent_research_units

    async def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        user_goal = str(input_data.get("user_goal", ""))
        brief_1 = input_data.get("brief_1", {})
        brief_2 = input_data.get("brief_2", "")
        tools = input_data.get("tools", {})

        # Ensure single-process RAG execution to avoid multiprocessing/signal in adapters
        try:
            import os as _os
            _os.environ["TRIAGENT_RAG_SINGLE_PROCESS"] = "1"
            _os.environ.setdefault("JOBLIB_MULTIPROCESSING", "0")
            _os.environ.setdefault("OMP_NUM_THREADS", "1")
            _os.environ.setdefault("MKL_NUM_THREADS", "1")
            _os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
            _os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
            # Limit any downloader/workers used by RAG runners
            _os.environ.setdefault("PER_SOURCE_M", "20")
            _os.environ.setdefault("PER_SOURCE_N", "5")
            _os.environ.setdefault("TRIAGENT_MAX_ARTICLES", "50")
        except Exception:
            pass

        # 1) Topic planning via supervisor workflow
        sup_payload: Dict[str, Any] = {
            "brief_1": brief_1,
            "brief_2": brief_2,
            "research_brief": brief_1.get("research_brief", ""),
        }
        if tools:
            sup_payload["tools"] = tools
        sup_out = await self.supervisor.process(sup_payload)
        if sup_out.get("status") != "success":
            return {
                "status": "error",
                "error": sup_out.get("error", "supervisor failed to plan topics"),
                "user_goal": user_goal,
                "assigned_topics": [],
                "evidence_store": [],
                "findings": [],
                "research_mode": "supervisor",
                "topics_plan": sup_out.get("topics_plan", []),
                "debug": {
                    "supervisor": {
                        "topics_plan": sup_out.get("topics_plan", []),
                        "error": sup_out.get("error", "supervisor failed to plan topics"),
                    },
                    "subagents": [],
                },
            }

        topics_plan = sup_out.get("topics_plan", [])

        topics_assigned = topics_plan[: self.max_concurrent]

        # Initialize debug artifact structure
        debug_artifact: Dict[str, Any] = {
            "supervisor": {
                "topics_plan": topics_plan,
                "max_concurrent": self.max_concurrent,
                "raw": {k: v for k, v in sup_out.items() if k != "topics_plan"},
            },
            "subagents": [],
        }

        # Include supervisor planning prompt/response if recorded
        try:
            if hasattr(self.supervisor, "last_planning_trace") and isinstance(self.supervisor.last_planning_trace, dict):
                debug_artifact["supervisor"]["planning_trace"] = self.supervisor.last_planning_trace
            # Include serialized supervisor messages and tool trace if available
            if isinstance(sup_out, dict) and sup_out.get("supervisor_messages_serialized"):
                debug_artifact["supervisor"]["supervisor_messages_serialized"] = sup_out.get("supervisor_messages_serialized", [])
        except Exception:
            pass

        # 2) Run sub-agents in parallel
        async def run_sub(topic: Dict[str, Any]) -> Dict[str, Any]:
            try:
                sub = ResearchSubAgent()
                sub_input = {
                    "user_goal": user_goal,
                    # ResearchSubAgent expects key 'topic' (see .process)
                    "topic": topic,
                    "research_context": {"brief_1": brief_1, "brief_2": brief_2, "topic_assignment": topic},
                }
                if tools:
                    sub_input["tools"] = tools
                res = await sub.process(sub_input)
                return {"status": "success", "topic": topic, "result": res}
            except Exception as e:
                return {"status": "error", "topic": topic, "error": str(e)}

        # Execute sub-agents with bounded concurrency for speed while avoiding DB contention
        max_concurrent = int(_os.environ.get("TRIAGENT_SUBAGENT_CONCURRENCY", "5"))
        semaphore = asyncio.Semaphore(max(1, max_concurrent))

        async def _bounded_run(topic: Dict[str, Any]) -> Dict[str, Any]:
            async with semaphore:
                return await run_sub(topic)

        results: List[Dict[str, Any]] = []
        for coro in asyncio.as_completed([_bounded_run(t) for t in topics_assigned]):
            res = await coro
            results.append(res)

        # 3) Aggregate evidence and findings
        agg_evidence: List[Dict[str, Any]] = []
        agg_findings: List[str] = []
        topic_summaries: List[Dict[str, Any]] = []

        # Build assignment map and aggregate results
        assignment_map: Dict[str, Any] = {}
        for item in results:
            topic = item.get("topic", {})
            if item.get("status") == "success":
                res = item.get("result", {})
                ev = res.get("evidence_store", []) or res.get("evidence", [])
                fn = res.get("findings", [])
                # Sub-agent debug snapshot
                try:
                    sub_state = res.get("sub_agent_state", {})
                    queries_executed = []
                    if isinstance(sub_state, dict):
                        queries_executed = sub_state.get("queries_executed", res.get("queries_executed", []))
                    else:
                        # Fallback for non-dict objects
                        queries_executed = getattr(sub_state, "queries_executed", []) or res.get("queries_executed", [])
                except Exception:
                    queries_executed = res.get("queries_executed", [])
                # Compact evidence view with scores
                evidence_debug: List[Dict[str, Any]] = []
                if isinstance(ev, list):
                    for e in ev:
                        try:
                            meta = e.get("metadata", {}) if isinstance(e, dict) else {}
                            evidence_debug.append({
                                "title": e.get("title"),
                                "source_type": e.get("source_type"),
                                "url": (meta or {}).get("url", ""),
                                "doi": (meta or {}).get("doi", ""),
                                "relevance_score": e.get("relevance_score"),
                                "grounding_score": e.get("grounding_score", 0.0),
                            })
                        except Exception:
                            continue
                sub_debug_entry = {
                    "topic_id": topic.get("topic_id"),
                    "topic_name": topic.get("topic_name"),
                    "queries_executed": queries_executed,
                    "evidence": evidence_debug,
                    "findings_count": len(fn) if isinstance(fn, list) else 0,
                    # Extended sub-agent outputs for final JSON visibility
                    "compressed_research": res.get("compressed_research", ""),
                    "findings": res.get("findings", []),
                    "grounding_analysis": res.get("grounding_analysis", {}),
                    "raw_notes": res.get("raw_notes", []),
                    "sub_agent_state": sub_state if isinstance(sub_state, dict) else {},
                }
                debug_artifact["subagents"].append(sub_debug_entry)
                # Populate assignment map for easier debugging
                try:
                    assignment_map[str(topic.get("topic_id"))] = {
                        "topic": topic,
                        "subagent": {
                            "queries_executed": queries_executed,
                            "evidence": evidence_debug,
                            "compressed_research": sub_debug_entry["compressed_research"],
                            "findings": sub_debug_entry["findings"],
                        }
                    }
                except Exception:
                    pass
                if isinstance(ev, list):
                    agg_evidence.extend([e for e in ev if isinstance(e, dict)])
                if isinstance(fn, list):
                    agg_findings.extend([f for f in fn if isinstance(f, str)])
                topic_summaries.append({
                    "topic_id": topic.get("topic_id"),
                    "topic_name": topic.get("topic_name"),
                    "evidence_items": len(ev) if isinstance(ev, list) else 0,
                    "findings_items": len(fn) if isinstance(fn, list) else 0,
                    "status": "completed",
                })
            else:
                topic_summaries.append({
                    "topic_id": topic.get("topic_id"),
                    "topic_name": topic.get("topic_name"),
                    "evidence_items": 0,
                    "findings_items": 0,
                    "status": "failed",
                    "error": item.get("error", ""),
                })

        # Add supervisor summary into debug
        debug_artifact["supervisor"]["topic_summaries"] = topic_summaries
        # Include any tool traces if provided by supervisor (propagated through sup_out)
        try:
            if isinstance(sup_out, dict) and sup_out.get("tool_trace"):
                debug_artifact["supervisor"]["tool_trace"] = sup_out.get("tool_trace", [])
            if isinstance(sup_out, dict) and sup_out.get("final_summary"):
                debug_artifact["supervisor"]["final_summary"] = sup_out.get("final_summary", "")
        except Exception:
            pass

        # Fallback: synthesize a final summary if supervisor didn't produce one
        synthesized_summary = ""
        try:
            if not debug_artifact["supervisor"].get("final_summary"):
                lines: List[str] = []
                lines.append("Supervisor summary (synthesized due to missing ResearchComplete):")
                lines.append(f"Topics planned: {len(topics_plan)}; assigned: {len(topics_assigned)}")
                for ts in topic_summaries:
                    lines.append(
                        f"- {ts.get('topic_id')}: {ts.get('topic_name')} | evidence={ts.get('evidence_items')} findings={ts.get('findings_items')} status={ts.get('status')}"
                    )
                synthesized_summary = "\n".join(lines)
                debug_artifact["supervisor"]["final_summary"] = synthesized_summary
        except Exception:
            pass

        return {
            "status": "success",
            "user_goal": user_goal,
            "topics_plan": topics_plan,
            "assigned_topics": topics_assigned,
            "topic_summaries": topic_summaries,
            "conversation": [],
            "final_summary": sup_out.get("final_summary") or synthesized_summary,
            "retrieved": {"per_source_results": {}},
            "evidence_store": agg_evidence,
            "findings": agg_findings,
            "research_mode": "supervisor",
            "debug": debug_artifact,
            # High-level linkage for quick inspection
            "assignment_map": assignment_map,
            # Expose supervisor traces at top-level for easier inspection
            "supervisor_trace": sup_out.get("tool_trace", []),
        }

