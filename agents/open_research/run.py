#!/usr/bin/env python3
"""
Runner for Open Research Deep Researcher

Reads input.json with a key `user_goal`, invokes deep_researcher, and writes
results.json in the same directory.
"""

import json
import os
import sys
import asyncio
import sys
import importlib.util
from pathlib import Path
from typing import Any, Dict


def _dynamic_import(path: str, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {module_name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    here = Path(__file__).resolve().parent
    input_path = here / "input.json"
    output_path = here / "results.json"

    if not input_path.exists():
        raise FileNotFoundError(f"Missing input.json at {input_path}")

    existing: Dict[str, Any] = {}
    if input_path.exists():
        with input_path.open("r", encoding="utf-8") as f:
            try:
                existing = json.load(f)
            except Exception:
                existing = {}

    # Prompt user for goal (interactive). Use existing value as default if present
    default_goal = existing.get("user_goal", "").strip()
    prompt_goal = input(f"Enter user goal [{default_goal}]: ").strip()
    user_goal = prompt_goal or default_goal
    if not user_goal:
        raise ValueError("A non-empty user goal is required")

    # Try to generate Brief-1 using ScopingAgent (interactive clarification if needed)
    def _import_scoping_agent():
        # Try package imports; fall back to direct file import inside open_research
        try:
            framework_dir = here.parents[3]  # .../framework
            if str(framework_dir) not in sys.path:
                sys.path.insert(0, str(framework_dir))
            import importlib
            # Prefer the copy under open_research if present as a package
            return importlib.import_module("triagent_framework.agents.open_research.scoping_agent")
        except Exception:
            try:
                # Fallback to the original package location
                import importlib
                return importlib.import_module("triagent_framework.agents.scoping_agent")
            except Exception:
                # Last resort: direct file import from open_research folder (uses absolute imports, needs framework on sys.path)
                framework_dir = here.parents[3]
                if str(framework_dir) not in sys.path:
                    sys.path.insert(0, str(framework_dir))
                scoping_path = here / "scoping_agent.py"
                return _dynamic_import(scoping_path, "triagent_open_research_scoping_agent")

    brief_1_obj: Dict[str, Any] = {}
    try:
        scoping_mod = _import_scoping_agent()
        ScopingAgent = getattr(scoping_mod, "ScopingAgent")

        async def _run_scoping(goal: str) -> Dict[str, Any]:
            agent = ScopingAgent()
            result = await agent.process({"user_research_goal": goal, "context": {}})
            # If clarification is needed, prompt user and resolve
            if result.get("status") == "clarification_needed":
                question = result.get("clarification_question") or "Please clarify:"
                print(f"Clarification needed: {question}")
                answer = input("Your answer: ").strip()
                followup = await agent.handle_clarification_response(answer)
                brief = followup.get("brief_1") or {}
            else:
                # status success
                payload = result.get("brief_1") or {}
                brief = payload
            return brief

        brief_1_obj = asyncio.run(_run_scoping(user_goal))
    except Exception as e:
        print(f"Warning: ScopingAgent unavailable or failed ({e}). Using existing brief_1 if present.")
        brief_1_obj = existing.get("brief_1", {}) if isinstance(existing.get("brief_1"), dict) else {}

    # Persist updated input.json with user_goal and brief_1 (preserve existing brief_2)
    merged_input = {
        "user_goal": user_goal,
        "brief_1": brief_1_obj or existing.get("brief_1", {}),
        "brief_2": existing.get("brief_2")
    }
    with input_path.open("w", encoding="utf-8") as f:
        json.dump(merged_input, f, ensure_ascii=False, indent=2)

    # Provide a fail-safe output path to the researcher so partial results are persisted
    os.environ["TRIAGENT_RESULTS_PATH"] = str(output_path)

    # Reduce retrieval sizes via env to speed up and avoid heavy multiprocessing
    os.environ.setdefault("PER_SOURCE_M", "10")
    os.environ.setdefault("PER_SOURCE_N", "3")
    os.environ.setdefault("TRIAGENT_MAX_ARTICLES", "0")

    # Constrain threads to avoid cleanup segfaults from BLAS/joblib
    os.environ.setdefault("JOBLIB_MULTIPROCESSING", "0")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

    # Force single-process RAG execution
    os.environ.setdefault("TRIAGENT_RAG_SINGLE_PROCESS", "1")

    # Pass briefs through environment so deep researcher can incorporate into prompts
    if merged_input.get("brief_1"):
        os.environ["TRIAGENT_BRIEF_1_JSON"] = json.dumps(merged_input["brief_1"], ensure_ascii=False)
    if merged_input.get("brief_2"):
        os.environ["TRIAGENT_BRIEF_2_TEXT"] = str(merged_input["brief_2"])  # already a string

    # Import deep_researcher by path to avoid importing full package
    deep_researcher_path = here / "deep_researcher.py"
    mod = _dynamic_import(deep_researcher_path, "open_research_deep_researcher")
    run_research = getattr(mod, "run_research")

    result = run_research(user_goal)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"Wrote results to {output_path}")


if __name__ == "__main__":
    main()

