#!/usr/bin/env python3
"""
Open Research Deep Researcher (Bedrock + RAG)

This module adapts the LangChain Open Deep Research pattern to TriAgent with
minimal changes, adding a pre-searcher hook that calls the local RAG runner
exactly once per user goal when sub-agents begin research.

Key behaviors:
- Uses AWS Bedrock for LLM calls (model IDs controlled by core.configuration)
- Calls rag_tool_runner.run_rag(user_goal) to fetch per-source documents
- Returns a structured result with conversation, assigned topics, and retrieved docs

External references for conceptual alignment:
- Open Deep Research (LangChain): https://github.com/langchain-ai/open_deep_research/tree/main/src/open_deep_research
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional
import os
import sys
import importlib.util
import json
import re
import subprocess
import time
from pathlib import Path
import boto3
from botocore.exceptions import ClientError
def _load_prompts():
    """Load prompts module by path to avoid heavy package import."""
    try:
        # Try normal import if available
        from framework.triagent_framework.agents.open_research import prompts as _p  # type: ignore
        return _p
    except Exception:
        pass
    repo_root = _get_repo_root_from_here(__file__)
    p_path = os.path.join(repo_root, "framework", "triagent_framework", "agents", "open_research", "prompts.py")
    return _dynamic_import(p_path, "triagent_open_research_prompts")
try:
    from dotenv import load_dotenv  # type: ignore
except Exception:  # pragma: no cover
    load_dotenv = None


def _dynamic_import(path: str, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {module_name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _get_repo_root_from_here(file_path: str) -> str:
    # __file__ is .../framework/triagent_framework/agents/open_research/deep_researcher.py
    # repo root is 5 parents up (open_research -> agents -> triagent_framework -> framework -> TriAgent)
    here = os.path.abspath(file_path)
    root = here
    for _ in range(5):
        root = os.path.dirname(root)
    return root


def _load_configuration_func():
    """Load load_configuration function without importing full package tree."""
    # Try normal import first
    try:
        from framework.triagent_framework.core.configuration import load_configuration  # type: ignore
        return load_configuration
    except Exception:
        pass
    # Fallback to direct path import
    repo_root = _get_repo_root_from_here(__file__)
    cfg_path = os.path.join(repo_root, "framework", "triagent_framework", "core", "configuration.py")
    mod = _dynamic_import(cfg_path, "triagent_configuration")
    return getattr(mod, "load_configuration")


def _load_run_rag_func():
    """Load run_rag function from rag_tool_runner by direct path import."""
    # Try normal import first
    try:
        from framework.triagent_framework.tools.rag.rag_tool_runner import run_rag  # type: ignore
        return run_rag
    except Exception:
        pass
    repo_root = _get_repo_root_from_here(__file__)
    rag_path = os.path.join(repo_root, "framework", "triagent_framework", "tools", "rag", "rag_tool_runner.py")
    mod = _dynamic_import(rag_path, "triagent_rag_tool_runner")
    return getattr(mod, "run_rag")


def _rag_tool_runner_path() -> str:
    repo_root = _get_repo_root_from_here(__file__)
    return os.path.join(repo_root, "framework", "triagent_framework", "tools", "rag", "rag_tool_runner.py")


def _load_framework_env() -> None:
    """Load the framework .env so AWS credentials/region are available for boto3."""
    if load_dotenv is None:
        return
    repo_root = _get_repo_root_from_here(__file__)
    env_path = os.path.join(repo_root, "framework", "triagent_framework", ".env")
    if os.path.exists(env_path):
        try:
            load_dotenv(env_path)
        except Exception:
            pass


# Minimal Bedrock chat wrapper (converse API)
class BedrockChat:
    def __init__(self, model_name: str, region: Optional[str] = None):
        self.region = region or os.getenv("AWS_REGION", "us-east-1")
        self.client = boto3.client("bedrock-runtime", region_name=self.region)
        # Map friendly names to Bedrock model IDs if the user passes a friendly name
        self.model_alias = {
            "claude-3-7-sonnet": "us.anthropic.claude-3-7-sonnet-20250219-v1:0",
            "claude-3-haiku": "us.anthropic.claude-3-haiku-20240307-v1:0",
            "claude-3-opus": "us.anthropic.claude-3-opus-20240229-v1:0",
            "claude-3-sonnet": "us.anthropic.claude-3-sonnet-20240229-v1:0",
            "claude-3-5-sonnet": "us.anthropic.claude-3-5-sonnet-20241022-v2:0",
            "claude-4-opus": "us.anthropic.claude-opus-4-20250514-v1:0",
            "claude-4-sonnet": "us.anthropic.claude-sonnet-4-20250514-v1:0",
            "deepseek-r1": "us.deepseek.r1-v1:0",
            "llama-3-8b": "meta.llama3-8b-instruct-v1:0",
            "llama-3-70b": "meta.llama3-70b-instruct-v1:0",
            "llama-3-3-70b": "us.meta.llama3-3-70b-instruct-v1:0",
            "llama-3-2-90b": "us.meta.llama3-2-90b-instruct-v1:0",
            "llama-4-maverick-17b": "us.meta.llama4-maverick-17b-instruct-v1:0",
            "llama-4-scout-17b": "us.meta.llama4-scout-17b-instruct-v1:0",
            "mistral-7b": "mistral.mistral-7b-instruct-v0:2",
        }
        # Normalize common provider-prefixed names to known aliases
        normalized = model_name
        if model_name.startswith("anthropic:"):
            if "claude-sonnet-4-20250514" in model_name:
                normalized = "claude-4-sonnet"
            elif "claude-opus-4-20250514" in model_name or "claude-opus-4" in model_name:
                normalized = "claude-4-opus"
            elif "claude-3-5-sonnet" in model_name:
                normalized = "claude-3-5-sonnet"
            elif "claude-3-7-sonnet" in model_name:
                normalized = "claude-3-7-sonnet"
            elif "claude-3-sonnet" in model_name:
                normalized = "claude-3-sonnet"
        self.model_id = self.model_alias.get(normalized, normalized)
        self.registry_name = normalized

    def generate(self, system_prompt: str, user_prompt: str, max_tokens: Optional[int] = None, temperature: float = 0.1) -> str:
        # Preferred path: use framework Bedrock LLM configuration via LangChain ChatBedrock
        # This matches how agents invoke models elsewhere in the framework.
        try:
            repo_root = _get_repo_root_from_here(__file__)
            llm_cfg_path = os.path.join(repo_root, "framework", "triagent_framework", "utils", "llm_config.py")
            llm_mod = _dynamic_import(llm_cfg_path, "triagent_llm_config_for_open_research")
            get_llm = getattr(llm_mod, "get_llm")
            # Normalize config names to registry names
            model_name = self.registry_name
            # Build LLM with overrides
            llm = get_llm(model_name, max_tokens=max_tokens or 2000, temperature=temperature)
            # Build messages
            from langchain_core.messages import SystemMessage, HumanMessage
            response = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])
            return getattr(response, "content", "") or ""
        except Exception:
            # Fallback: direct Bedrock converse
            messages = [
                {"role": "user", "content": [{"text": f"<SYSTEM>\n{system_prompt}\n</SYSTEM>\n\n{user_prompt}"}]}
            ]
            try:
                response = self.client.converse(
                    modelId=self.model_id,
                    messages=messages,
                    inferenceConfig={
                        "maxTokens": max_tokens or 2000,
                        "temperature": temperature,
                    },
                )
                chunks = response.get("output", {}).get("message", {}).get("content", [])
                for item in chunks:
                    if "text" in item:
                        return item["text"]
                return ""
            except (ClientError, Exception) as e:
                return f"[bedrock_error] {e}"


@dataclass
class ResearchMessage:
    role: str
    content: str


@dataclass
class DeepResearchResult:
    user_goal: str
    retrieved: Dict[str, Any]
    assigned_topics: List[str]
    conversation: List[ResearchMessage]
    final_summary: Optional[str]


class DeepResearcher:
    """Minimal deep researcher integrating Bedrock and RAG with pre-searcher hook.

    This is intentionally minimal and does not pull the full LangGraph DAG; it
    provides a straightforward structure that other scripts can import and use.
    """

    def __init__(self, allow_clarification: bool = True):
        # Ensure environment (AWS creds/region) are loaded before creating Bedrock clients
        _load_framework_env()
        load_configuration = _load_configuration_func()
        run_rag = _load_run_rag_func()
        self._run_rag = run_rag
        cfg = load_configuration()
        self.cfg = cfg
        self.allow_clarification = allow_clarification if allow_clarification is not None else cfg.allow_clarification

        # Set up Bedrock models for phases
        self.model_research = BedrockChat(cfg.research_model)
        self.model_compress = BedrockChat(cfg.resolved_compression_model)
        self.model_report = BedrockChat(cfg.resolved_final_report_model)

    def _pre_search_retrieve(self, user_goal: str) -> Dict[str, Any]:
        """Call the local RAG runner once and return its structured dict.

        If TRIAGENT_RAG_SINGLE_PROCESS is set, invoke the runner as a subprocess
        with thread limits to avoid multiprocessing teardown issues.
        """
        single_proc = os.getenv("TRIAGENT_RAG_SINGLE_PROCESS", "0").lower() in {"1", "true", "yes"}
        if not single_proc:
            return self._run_rag(user_goal)

        env = os.environ.copy()
        # Constrain threading and hint to runner to avoid parallelism
        env.setdefault("JOBLIB_MULTIPROCESSING", "0")
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
        env.setdefault("NUMEXPR_NUM_THREADS", "1")
        env.setdefault("PER_SOURCE_M", env.get("PER_SOURCE_M", "10"))
        env.setdefault("PER_SOURCE_N", env.get("PER_SOURCE_N", "3"))
        env.setdefault("TRIAGENT_MAX_ARTICLES", env.get("TRIAGENT_MAX_ARTICLES", "0"))

        runner = _rag_tool_runner_path()
        # Call: python rag_tool_runner.py "query"
        proc = subprocess.run(
            [sys.executable, runner, user_goal],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        out = proc.stdout or ""
        # Extract JSON_RESULT block if printed
        m = re.search(r"JSON_RESULT_START\n(.*)\nJSON_RESULT_END", out, flags=re.DOTALL)
        if m:
            try:
                return json.loads(m.group(1))
            except Exception:
                pass
        # Fallback: look up the latest retrieval directory and load retrieval.json
        repo_root = _get_repo_root_from_here(__file__)
        retrieval_root = os.path.join(repo_root, "framework", "triagent_framework", "data", "retrieval")
        try:
            entries = [
                (p, os.path.getmtime(os.path.join(retrieval_root, p)))
                for p in os.listdir(retrieval_root)
                if os.path.isdir(os.path.join(retrieval_root, p))
            ]
            entries.sort(key=lambda x: x[1], reverse=True)
            for folder, _ in entries:
                candidate = os.path.join(retrieval_root, folder, "retrieval.json")
                if os.path.exists(candidate):
                    with open(candidate, "r", encoding="utf-8") as f:
                        data = json.load(f)
                        if isinstance(data, dict) and "result" in data:
                            return data["result"]
                        return data
        except Exception:
            pass
        # As a last resort, return an empty structure
        return {"status": "error", "per_source_results": {}, "raw_output": out[:4000]}

    def _assign_topics(self, user_goal: str, retrieved_overview: str) -> List[str]:
        prompts = _load_prompts()
        system = getattr(prompts, "PLANNER_PROMPT")
        # Incorporate optional briefs from environment
        brief_1_json = os.getenv("TRIAGENT_BRIEF_1_JSON")
        brief_2_text = os.getenv("TRIAGENT_BRIEF_2_TEXT")
        brief_1_block = ""
        if brief_1_json:
            try:
                brief_1_block = "\n\nBrief-1:\n" + json.dumps(json.loads(brief_1_json), ensure_ascii=False, indent=2)
            except Exception:
                brief_1_block = "\n\nBrief-1 (raw):\n" + brief_1_json
        brief_2_block = f"\n\nBrief-2:\n{brief_2_text}" if brief_2_text else ""
        user = (
            f"Goal:\n{user_goal}\n\nRetrieved overview:\n{retrieved_overview}" + brief_1_block + brief_2_block + "\n\nReturn topics as a bullet list."
        )
        text = self.model_research.generate(system, user, max_tokens=self.cfg.research_model_max_tokens, temperature=self.cfg.research_temperature)
        topics = []
        for line in text.splitlines():
            norm = line.strip(" -•\t").strip()
            if norm:
                topics.append(norm)
        return topics[:5]

    def _extract_json_object(self, raw_text: str) -> Optional[Dict[str, Any]]:
        """Extracts the first JSON object from raw text, if present."""
        try:
            obj = json.loads(raw_text)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
        match = re.search(r"\{[\s\S]*\}", raw_text)
        if not match:
            return None
        try:
            obj = json.loads(match.group(0))
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None

    def _supervisor_loop(self, user_goal: str, retrieved: Dict[str, Any]) -> List[ResearchMessage]:
        """
        The supervisor analyzes the research brief and decides how to break down the research
        into manageable tasks. It can use think_tool for strategic planning, ConductResearch
        to delegate tasks to sub-researchers, or ResearchComplete when satisfied with findings.

        Expected strict JSON response each turn:
          {"tool": "think_tool"|"ConductResearch"|"ResearchComplete", "args": {...}}
        """
        conversation: List[ResearchMessage] = []

        per_source = retrieved.get("per_source_results", {}) if isinstance(retrieved, dict) else {}
        overview_lines: List[str] = []
        for src, docs in per_source.items():
            count = len(docs) if isinstance(docs, list) else 0
            top_title = docs[0].get("title") if count else None
            overview_lines.append(f"{src}: {count} docs. Top: {top_title}")
        retrieved_overview = "\n".join(overview_lines)

        brief_1_json = os.getenv("TRIAGENT_BRIEF_1_JSON")
        brief_2_text = os.getenv("TRIAGENT_BRIEF_2_TEXT")
        brief_1_block = ""
        if brief_1_json:
            try:
                brief_1_block = "\n\nBrief-1:\n" + json.dumps(json.loads(brief_1_json), ensure_ascii=False, indent=2)
            except Exception:
                brief_1_block = "\n\nBrief-1 (raw):\n" + brief_1_json
        brief_2_block = f"\n\nBrief-2:\n{brief_2_text}" if brief_2_text else ""

        prompts = _load_prompts()
        system = getattr(prompts, "SUPERVISOR_PROMPT")

        max_iters = max(1, int(self.cfg.max_researcher_iterations))
        for _ in range(max_iters):
            user = (
                f"Goal:\n{user_goal}\n\nRetrieved overview:\n{retrieved_overview}" + brief_1_block + brief_2_block +
                "\n\nChoose next tool and arguments now."
            )
            model_out = self.model_research.generate(system, user, max_tokens=self.cfg.research_model_max_tokens, temperature=self.cfg.research_temperature)
            parsed = self._extract_json_object(model_out) or {}
            tool = str(parsed.get("tool", "")).strip()
            args = parsed.get("args", {}) if isinstance(parsed.get("args"), dict) else {}

            if tool == "think_tool":
                thought = str(args.get("thought") or model_out).strip()
                conversation.append(ResearchMessage(role="assistant", content=f"[Supervisor thinking] {thought}"))
                continue

            if tool == "ConductResearch":
                tasks = args.get("tasks") if isinstance(args.get("tasks"), list) else []
                for task in tasks[: self.cfg.max_concurrent_research_units]:
                    sub_preamble = getattr(prompts, "SUBRESEARCHER_PROMPT")
                    prompt = sub_preamble + f"Goal: {user_goal}\nTask: {task}"
                    reply = self.model_research.generate(
                        system_prompt="You are a focused research analyst.",
                        user_prompt=prompt,
                        max_tokens=self.cfg.research_model_max_tokens,
                        temperature=self.cfg.research_temperature,
                    )
                    conversation.append(ResearchMessage(role="assistant", content=reply))
                continue

            if tool == "ResearchComplete":
                reason = str(args.get("reason") or "Supervisor indicates completion.")
                conversation.append(ResearchMessage(role="assistant", content=f"[Supervisor complete] {reason}"))
                break

            # Fallback: record raw supervisor output and continue
            conversation.append(ResearchMessage(role="assistant", content=f"[Supervisor note] {model_out}"))

        return conversation

    def _summarize(self, user_goal: str, retrieved: Dict[str, Any], conversation: List[ResearchMessage]) -> str:
        prompts = _load_prompts()
        system = getattr(prompts, "SUMMARY_PROMPT")
        brief_1_json = os.getenv("TRIAGENT_BRIEF_1_JSON")
        brief_2_text = os.getenv("TRIAGENT_BRIEF_2_TEXT")
        brief_1_block = ""
        if brief_1_json:
            try:
                brief_1_block = "\n\nBrief-1:\n" + json.dumps(json.loads(brief_1_json), ensure_ascii=False, indent=2)
            except Exception:
                brief_1_block = "\n\nBrief-1 (raw):\n" + brief_1_json
        brief_2_block = f"\n\nBrief-2:\n{brief_2_text}" if brief_2_text else ""
        user = (
            f"Goal:\n{user_goal}\n\nRetrieved keys: {list(retrieved.get('per_source_results', {}).keys())}\n" + brief_1_block + brief_2_block + "\n"
            f"Conversation (most recent last):\n" + "\n".join([f"{m.role.upper()}: {m.content}" for m in conversation[-8:]])
        )
        return self.model_report.generate(system, user, max_tokens=self.cfg.final_report_model_max_tokens, temperature=self.cfg.final_report_temperature)

    def run(self, user_goal: str) -> DeepResearchResult:
        # Pre-searcher: retrieve once using local RAG
        retrieved = self._pre_search_retrieve(user_goal)

        # Fail-safe: write partial results after retrieval if path provided
        partial_path = os.getenv("TRIAGENT_RESULTS_PATH")
        if partial_path:
            try:
                partial_payload = {
                    "user_goal": user_goal,
                    "retrieved": retrieved,
                    "assigned_topics": [],
                    "conversation": [],
                    "final_summary": None,
                }
                Path(partial_path).write_text(json.dumps(partial_payload, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception:
                pass

        # Supervisor loop executes strategic planning and delegation
        conversation = self._supervisor_loop(user_goal, retrieved)

        # Derive topics if any supervisor step assigned them; else compute minimal topics as fallback
        topics: List[str] = []
        for msg in conversation:
            if msg.role == "system" and msg.content.startswith("Assigned topics:"):
                try:
                    suffix = msg.content.split(":", 1)[1].strip()
                    topics = json.loads(suffix) if suffix.startswith("[") else []
                except Exception:
                    topics = []
                break

        if not topics:
            per_source = retrieved.get("per_source_results", {}) if isinstance(retrieved, dict) else {}
            overview_lines: List[str] = []
            for src, docs in per_source.items():
                count = len(docs) if isinstance(docs, list) else 0
                top_title = docs[0].get("title") if count else None
                overview_lines.append(f"{src}: {count} docs. Top: {top_title}")
            retrieved_overview = "\n".join(overview_lines)
            topics = self._assign_topics(user_goal, retrieved_overview)
            conversation.append(ResearchMessage(role="system", content=f"Assigned topics: {topics}"))

        # Summarize
        final_summary = self._summarize(user_goal, retrieved, conversation)
        conversation.append(ResearchMessage(role="assistant", content=final_summary))

        # Final write if path provided
        if partial_path:
            try:
                final_payload = {
                    "user_goal": user_goal,
                    "retrieved": retrieved,
                    "assigned_topics": topics,
                    "conversation": [asdict(m) for m in conversation],
                    "final_summary": final_summary,
                }
                Path(partial_path).write_text(json.dumps(final_payload, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception:
                pass

        return DeepResearchResult(
            user_goal=user_goal,
            retrieved=retrieved,
            assigned_topics=topics,
            conversation=conversation,
            final_summary=final_summary,
        )


def run_research(user_goal: str) -> Dict[str, Any]:
    researcher = DeepResearcher()
    result = researcher.run(user_goal)
    # Convert dataclasses to plain dict for JSON serialization
    payload = asdict(result)
    # Also convert nested dataclasses in conversation
    payload["conversation"] = [asdict(m) for m in result.conversation]
    return payload

