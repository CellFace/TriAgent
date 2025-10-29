#!/usr/bin/env python3
"""
Graph Execution

This script directly compiles and runs the TriAgentGraph to execute the complete workflow
including clarification handling within the graph execution.
"""

import asyncio
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

# Add the framework to the path
THIS_DIR = Path(__file__).parent
sys.path.insert(0, str(THIS_DIR))

# Load environment variables from .env file
try:
    from dotenv import load_dotenv
    env_path = THIS_DIR / ".env"
    if env_path.exists():
        load_dotenv(env_path)
        print(f"✅ Loaded environment variables from {env_path}")
    else:
        print(f"⚠️ .env file not found at {env_path}")
except ImportError:
    print("⚠️ python-dotenv not available, using system environment variables")

# Import framework components (support package and script execution)
try:
    from .agents.scoping_agent import ScopingAgent
    from .agents.data_analysis_agent import DataAnalysisAgent
    from .tools.automl.main import AutoMLPipeline
    from .tools.eda.eda_tool import EDATool
    from .graph.graph import TriAgentGraph
    from .graph.state import TriAgentState
except ImportError:
    from agents.scoping_agent import ScopingAgent
    from agents.data_analysis_agent import DataAnalysisAgent
    from tools.automl.main import AutoMLPipeline
    from tools.eda.eda_tool import EDATool
    from graph.graph import TriAgentGraph
    from graph.state import TriAgentState
from langgraph.types import Command

# Import monitoring utilities (support package and script execution)
try:
    from .utils.monitoring import get_monitoring_manager
    MONITORING_AVAILABLE = True
except ImportError:
    try:
        from utils.monitoring import get_monitoring_manager
        MONITORING_AVAILABLE = True
    except ImportError:
        MONITORING_AVAILABLE = False
        get_monitoring_manager = None

def setup_detailed_logger(name: str, artifacts_dir: str) -> logging.Logger:
    """Create a detailed logger writing to console and a file in artifacts_dir."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    # Avoid duplicate handlers when re-imported
    if logger.handlers:
        return logger
    # Ensure artifacts directory exists
    try:
        Path(artifacts_dir).mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
    # File handler
    fh = logging.FileHandler(str(Path(artifacts_dir) / "graph_direct.log"))
    fh.setLevel(logging.INFO)
    fmt = logging.Formatter('%(asctime)s | %(name)s | %(levelname)s | %(message)s')
    fh.setFormatter(fmt)
    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


class GraphDirectTest:
    """The graph execution script without subprocess calls."""
    
    def __init__(self):
        """Initialize the supervised mode"""
        self.artifacts_dir = THIS_DIR / "runs" / "_artifacts"
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.logger = setup_detailed_logger("graph_direct_test", str(self.artifacts_dir))
        
        # Initialize monitoring
        if MONITORING_AVAILABLE:
            self.monitoring_manager = get_monitoring_manager()
            self.logger.info("✅ Monitoring system initialized")
        else:
            self.monitoring_manager = None
            self.logger.warning("⚠️ Monitoring system not available")
        
        # Initialize agents and tools
        self.agents = {
            "scoping": ScopingAgent(),
            "data_analysis": DataAnalysisAgent(),
        }
        # Add ReportGenerationAgent and DeepResearch (supervised only)
        try:
            from .agents.report_generation_agent import ReportGenerationAgent
            from .agents.deep_research_agent_supervised import DeepResearchAgentSupervised
        except Exception:
            try:
                # Fallback for direct script execution (THIS_DIR already on sys.path)
                from agents.report_generation_agent import ReportGenerationAgent
                from agents.deep_research_agent_supervised import DeepResearchAgentSupervised
            except Exception as e:
                raise RuntimeError(f"Failed to initialize ReportGenerationAgent: {e}")
        self.agents["report_generation"] = ReportGenerationAgent()
        self.agents["deep_research"] = DeepResearchAgentSupervised()
        self.logger.info("✅ DeepResearchAgentSupervised initialized (supervised mode)")
        
        # Initialize research tools using rag_tool_runner via an async adapter
        from tools.rag.rag_tool_runner import run_rag as _run_rag
        # Optional: resolve framework paths to expose vector_db_dir to the sub-agent detector
        try:
            from tools.rag.rag_tool_runner import _resolve_paths as _resolve_paths  # type: ignore
        except Exception:
            _resolve_paths = None
        import asyncio as _asyncio
        class _RagRunnerAdapter:
            def __init__(self):
                # Provide config with vector_db_dir so SubAgent can detect existing DBs and skip indexing
                try:
                    p = _resolve_paths() if _resolve_paths else None
                    if p:
                        self.config = {"vector_db_dir": str(p["vector_db_dir"])}
                    else:
                        # Use relative path from framework root
                        framework_root = Path(__file__).parent
                        self.config = {"vector_db_dir": str(framework_root / "data" / "vector_databases")}
                except Exception:
                    # Fallback to relative path
                    framework_root = Path(__file__).parent
                    self.config = {"vector_db_dir": str(framework_root / "data" / "vector_databases")}
                
                # Check for server mode
                import os
                server_mode = os.environ.get("TRIAGENT_RAG_SERVER_MODE", "false").lower() == "true"
                self.config.update({
                    "server_mode": server_mode,
                    "chroma_server_url": os.environ.get("TRIAGENT_CHROMA_SERVER_URL", "http://localhost:8000"),
                    "max_concurrent_requests": int(os.environ.get("TRIAGENT_MAX_CONCURRENT", "32")),
                    "enable_cache": os.environ.get("TRIAGENT_ENABLE_CACHE", "true").lower() == "true",
                    "cache_ttl": int(os.environ.get("TRIAGENT_CACHE_TTL", "300")),
                    "redis_url": os.environ.get("TRIAGENT_REDIS_URL", "redis://localhost:6379")
                })

            async def process_query(self, query: str) -> dict:
                # Call the runner synchronously in a thread
                raw = await _asyncio.to_thread(_run_rag, query)
                # raw is expected like: { status, query, per_source_results: {source: [docs]}, params }
                try:
                    per_source = raw.get("per_source_results", {}) if isinstance(raw, dict) else {}
                    final_results = []
                    pipeline_results = {}
                    for source, items in per_source.items():
                        pipeline_results[source] = len(items or [])
                        for it in (items or []):
                            # Normalize fields expected by ResearchSubAgent
                            meta = it.get("metadata", {}) if isinstance(it, dict) else {}
                            final_results.append({
                                "title": it.get("title", "Untitled"),
                                "content": it.get("content", ""),
                                "metadata": meta,
                                "source": source,
                                "source_type": source,
                                "vector_db": source,
                                "final_similarity_score": it.get("re_rank_score", it.get("similarity_score", 0.0)),
                                "is_full_document": it.get("is_full_document", False),
                                "retrieval_type": it.get("retrieval_type", "chunk"),
                            })
                    return {
                        "status": raw.get("status", "success"),
                        "query": raw.get("query", query),
                        "final_results": final_results,
                        "pipeline_results": pipeline_results,
                    }
                except Exception:
                    # Fallback: return raw as-is with minimal wrapping
                    return {"status": "success", "query": query, "final_results": [], "pipeline_results": {}}
        
        self.tools = {
            "automl_pipeline": AutoMLPipeline(),
            "eda": EDATool(),
            "rag": _RagRunnerAdapter(),  # Use runner adapter so sub-agents call rag_tool_runner
            "websearch": None,  # Handled by OptimizedRAGRunner
            "retrieval_grader": None  # Handled by OptimizedRAGRunner
        }
        
        # Initialize the graph
        self.graph = TriAgentGraph(self.agents, self.tools, self.logger)
        
        self.logger.info("✅ GraphDirect initialized successfully")
    
    async def run_test(self, user_goal: str, data_path: str, training_features: list, target_feature: str, clarification_text: str | None = None):
        """Run the complete graph."""
        self.logger.info("🚀 Starting Direct Graph Execution")
        self.logger.info("=" * 60)
        
        # Track the entire execution if monitoring is available
        if self.monitoring_manager:
            with self.monitoring_manager.track_operation("graph_execution", "full_workflow"):
                return await self._run_test_with_monitoring(user_goal, data_path, training_features, target_feature, clarification_text)
        else:
            return await self._run_test_without_monitoring(user_goal, data_path, training_features, target_feature, clarification_text)
    
    async def _run_test_with_monitoring(self, user_goal: str, data_path: str, training_features: list, target_feature: str, clarification_text: str | None = None):
        """Run with monitoring enabled."""
        try:
            # Create initial state
            initial_state = TriAgentState(
                user_research_goal=user_goal,
                raw_data_path=data_path,
                target_features=training_features,  # Training features
                current_stage="initialization",
                stage_progress=0.0,
                eda_overview=None,
                brief_1=None,
                automl_results=None,
                brief_2=None,
                topics_plan=None,
                research_findings=[],
                evidence_store=[],
                quality_gates={},
                validation_errors=[]
            )
            
            # Add target feature to state
            initial_state["target_feature"] = target_feature
            
            # Exclusion will be computed dynamically based on selected training features and target
            initial_state["excluded_features"] = []
            # Explicitly record training features as well (nodes handle either key)
            initial_state["training_features"] = training_features
            
            self.logger.info(f"📋 User Goal: {user_goal}")
            self.logger.info(f"📊 Data Path: {data_path}")
            self.logger.info(f"🎯 Training Features: {training_features}")
            self.logger.info(f"🎯 Target Feature: {target_feature}")
            
            # Execute the graph with thread ID for interrupts
            import uuid
            thread_id = str(uuid.uuid4())
            config = {"configurable": {"thread_id": thread_id}}
            
            self.logger.info("🔄 Executing graph workflow...")
            
            # Run the graph until interrupt or completion
            result = await self.graph.workflow_graph.ainvoke(initial_state, config=config)
            
            # Check if there's an interrupt (prompt user interactively unless a clarification_text was supplied)
            if "__interrupt__" in result:
                interrupt_data = result["__interrupt__"]

                def _format_question_text(text: str) -> str:
                    # Normalize escaped newlines and bullets for readability
                    try:
                        cleaned = text.replace("\\n", "\n").replace("\\u2022", "•")
                    except Exception:
                        cleaned = text
                    return cleaned

                def _extract_question(data: Any) -> str | None:
                    try:
                        from typing import Any as _Any  # type: ignore
                    except Exception:
                        pass
                    
                    # Handle Interrupt objects (common case)
                    if hasattr(data, 'value') and isinstance(data.value, dict):
                        question = data.value.get('question')
                        if isinstance(question, str) and question.strip():
                            return _format_question_text(question)
                    
                    if isinstance(data, str):
                        # Try to extract from stringified Interrupt payloads
                        try:
                            import re as _re
                            m = _re.search(r"question':\s*'([\s\S]*?)'\s*,\s*'context':", data)
                            if m:
                                return _format_question_text(m.group(1))
                        except Exception:
                            pass
                        # Do not treat the entire string as the question if it's a wrapped payload
                        # Return None to try other branches
                        return None
                    if isinstance(data, dict):
                        # Common keys
                        for key in ("question", "clarification_question", "prompt", "message"):
                            val = data.get(key)
                            if isinstance(val, str) and val.strip():
                                return _format_question_text(val)
                        # Known nesting wrappers
                        for wrapper in ("value", "data", "payload", "args"):
                            if wrapper in data:
                                q = _extract_question(data.get(wrapper))
                                if q:
                                    return q
                        # Fallthrough: search all dict values recursively
                        for v in list(data.values()):
                            q = _extract_question(v)
                            if q:
                                return q
                    if isinstance(data, list):
                        for item in data:
                            q = _extract_question(item)
                            if q:
                                return q
                    return None

                question = _extract_question(interrupt_data)
                if clarification_text is None:
                    # Directly print only the ScopingAgent's question text if available
                    if question:
                        print(question)
                    else:
                        # Minimal fallback without dumping the whole payload to the terminal
                        self.logger.debug(f"Interrupt payload (raw) for debugging: {interrupt_data}")
                        print("Scoping agent requests clarification. Please provide additional details:")
                    user_resp = input("> ").strip()
                    if not user_resp:
                        user_resp = "Please proceed with a comprehensive literature review focusing on clinical studies and mechanistic explanations."
                else:
                    user_resp = clarification_text

                result = await self.graph.workflow_graph.ainvoke(
                    Command(resume=user_resp),
                    config=config,
                )
                self.logger.info("✅ Graph resumed after clarification")
            
            # Log results
            self.logger.info("✅ Graph execution completed")
            self.logger.info(f"📊 Final state keys: {list(result.keys())}")
            
            # Save results
            await self._save_results(result)
            
            # Print and save monitoring report
            self.logger.info("\n" + "=" * 80)
            self.logger.info("MONITORING REPORT")
            self.logger.info("=" * 80)
            self.monitoring_manager.print_summary()
            report_path = self.monitoring_manager.save_report()
            self.logger.info(f"📄 Detailed monitoring report saved to: {report_path}")
            
            return result
            
        except Exception as e:
            self.logger.error(f"❌ Graph execution failed: {e}")
            # Still save monitoring report on error
            try:
                if self.monitoring_manager:
                    # Save monitoring report to monitoring directory
                    self.monitoring_manager.save_report(filename=f"monitoring_report_error_{self.monitoring_manager.session_id}.json")
                    
                    # Also try to save a minimal result with monitoring data
                    error_result = {
                        "error": str(e),
                        "status": "failed",
                        "end_time": datetime.now().isoformat(),
                        "monitoring": self.monitoring_manager.get_summary_for_integration()
                    }
                    error_file = self.artifacts_dir / "graph_direct_result_error.json"
                    with open(error_file, 'w') as f:
                        json.dump(error_result, f, indent=2, default=str)
                    self.logger.info(f"💾 Error result with monitoring data saved to {error_file}")
            except Exception as save_error:
                self.logger.error(f"Failed to save monitoring data on error: {save_error}")
            raise
    
    async def _run_test_without_monitoring(self, user_goal: str, data_path: str, training_features: list, target_feature: str, clarification_text: str | None = None):
        """Run without monitoring (fallback)."""
        try:
            # Create initial state
            initial_state = TriAgentState(
                user_research_goal=user_goal,
                raw_data_path=data_path,
                target_features=training_features,  # Training features
                current_stage="initialization",
                stage_progress=0.0,
                eda_overview=None,
                brief_1=None,
                automl_results=None,
                brief_2=None,
                topics_plan=None,
                research_findings=[],
                evidence_store=[],
                quality_gates={},
                validation_errors=[]
            )
            
            # Add target feature to state
            initial_state["target_feature"] = target_feature
            
            # Exclusion will be computed dynamically based on selected training features and target
            initial_state["excluded_features"] = []
            # Explicitly record training features as well (nodes handle either key)
            initial_state["training_features"] = training_features
            
            self.logger.info(f"📋 User Goal: {user_goal}")
            self.logger.info(f"📊 Data Path: {data_path}")
            self.logger.info(f"🎯 Training Features: {training_features}")
            self.logger.info(f"🎯 Target Feature: {target_feature}")
            
            # Execute the graph with thread ID for interrupts
            import uuid
            thread_id = str(uuid.uuid4())
            config = {"configurable": {"thread_id": thread_id}}
            
            self.logger.info("🔄 Executing graph workflow...")
            
            # Run the graph until interrupt or completion
            result = await self.graph.workflow_graph.ainvoke(initial_state, config=config)
            
            # Check if there's an interrupt (prompt user interactively unless a clarification_text was supplied)
            if "__interrupt__" in result:
                interrupt_data = result["__interrupt__"]

                def _format_question_text(text: str) -> str:
                    # Normalize escaped newlines and bullets for readability
                    try:
                        cleaned = text.replace("\\n", "\n").replace("\\u2022", "•")
                    except Exception:
                        cleaned = text
                    return cleaned

                def _extract_question(data: Any) -> str | None:
                    try:
                        from typing import Any as _Any  # type: ignore
                    except Exception:
                        pass
                    
                    # Handle Interrupt objects (common case)
                    if hasattr(data, 'value') and isinstance(data.value, dict):
                        question = data.value.get('question')
                        if isinstance(question, str) and question.strip():
                            return _format_question_text(question)
                    
                    if isinstance(data, str):
                        # Try to extract from stringified Interrupt payloads
                        try:
                            import re as _re
                            m = _re.search(r"question':\s*'([\s\S]*?)'\s*,\s*'context':", data)
                            if m:
                                return _format_question_text(m.group(1))
                        except Exception:
                            pass
                        # Do not treat the entire string as the question if it's a wrapped payload
                        # Return None to try other branches
                        return None
                    if isinstance(data, dict):
                        # Common keys
                        for key in ("question", "clarification_question", "prompt", "message"):
                            val = data.get(key)
                            if isinstance(val, str) and val.strip():
                                return _format_question_text(val)
                        # Known nesting wrappers
                        for wrapper in ("value", "data", "payload", "args"):
                            if wrapper in data:
                                q = _extract_question(data.get(wrapper))
                                if q:
                                    return q
                        # Fallthrough: search all dict values recursively
                        for v in list(data.values()):
                            q = _extract_question(v)
                            if q:
                                return q
                    if isinstance(data, list):
                        for item in data:
                            q = _extract_question(item)
                            if q:
                                return q
                    return None

                question = _extract_question(interrupt_data)
                if clarification_text is None:
                    # Directly print only the ScopingAgent's question text if available
                    if question:
                        print(question)
                    else:
                        # Minimal fallback without dumping the whole payload to the terminal
                        self.logger.debug(f"Interrupt payload (raw) for debugging: {interrupt_data}")
                        print("Scoping agent requests clarification. Please provide additional details:")
                    user_resp = input("> ").strip()
                    if not user_resp:
                        user_resp = "Please proceed with a comprehensive literature review focusing on clinical studies and mechanistic explanations."
                else:
                    user_resp = clarification_text

                result = await self.graph.workflow_graph.ainvoke(
                    Command(resume=user_resp),
                    config=config,
                )
                self.logger.info("✅ Graph resumed after clarification")
            
            # Log results
            self.logger.info("✅ Graph execution completed")
            self.logger.info(f"📊 Final state keys: {list(result.keys())}")
            
            # Save results
            await self._save_results(result)
            
            return result
            
        except Exception as e:
            self.logger.error(f"❌ Graph execution failed: {e}")
            raise
    
    async def _save_results(self, result: Dict[str, Any]):
        """Save the results with integrated monitoring data."""
        try:
            # Add monitoring data to the result if available
            if self.monitoring_manager:
                monitoring_data = self.monitoring_manager.get_summary_for_integration()
                result["monitoring"] = monitoring_data
                self.logger.info("📊 Monitoring data integrated into main report")
            
            # Save complete result
            result_file = self.artifacts_dir / "graph_direct_result.json"
            with open(result_file, 'w') as f:
                json.dump(result, f, indent=2, default=str)
            
            self.logger.info(f"💾 Results saved to {result_file}")
            
        except Exception as e:
            self.logger.error(f"Failed to save results: {e}")


async def main():
    """Main function with interactive prompts and CLI support."""
    import argparse
    import pandas as pd
    import sys as _sys

    def _safe_input(prompt: str) -> str:
        try:
            return input(prompt)
        except EOFError:
            print("Input is not available (non-interactive). Please pass CLI arguments.")
            print("Usage: python -m triagent.main --user_goal '...' --data_path '...' --training_indices '...' --target_index '...' [--clarification '...']")
            raise SystemExit(2)

    parser = argparse.ArgumentParser(description="Run TriAgent graph end-to-end run (supervised mode)")
    parser.add_argument("--user_goal", help="Research goal/query string")
    parser.add_argument("--data_path", help="Path to raw CSV file")
    parser.add_argument("--training_indices", help="Training feature indices, e.g., '1-13,15,19'")
    parser.add_argument("--target_index", help="Target feature index, e.g., '24'")
    parser.add_argument("--clarification", help="Optional clarification text to auto-resume scoping interrupt")
    args = parser.parse_args()

    def _parse_indices(spec: str) -> list[str]:
        out: list[str] = []
        for part in (spec or "").split(','):
            part = part.strip()
            if not part:
                continue
            if '-' in part:
                try:
                    start, end = map(int, part.split('-'))
                    out.extend([str(i) for i in range(start, end + 1)])
                except Exception:
                    continue
            else:
                out.append(part)
        return out

    user_goal = args.user_goal
    data_path = args.data_path
    training_indices = args.training_indices
    target_index = args.target_index
    clarification_text = args.clarification
    # Supervised mode enforced

    # Interactive prompts when any required argument is missing
    if not user_goal:
        user_goal = _safe_input("Enter your research goal/query: ").strip()
    if not data_path:
        # Prefer non-interactive defaults in container:
        # 1) DATA_PATH env var, 2) /app/data/raw/data.csv, 3) data/raw/data.csv
        candidates = [
            os.getenv("DATA_PATH"),
            "/app/data/raw/data.csv",
            "data/raw/data.csv",
        ]
        for candidate in candidates:
            if candidate and Path(candidate).exists():
                data_path = candidate
                print(f"Using CSV at: {data_path}")
                break
        if not data_path:
            data_path = _safe_input("Enter the path to the raw CSV file: ").strip()

    # Load CSV and display columns for interactive selection
    try:
        df = pd.read_csv(data_path)
        print(f"\n✅ CSV file loaded. Shape: {df.shape}")
        print("Available columns (0-indexed):")
        for i, col in enumerate(df.columns):
            print(f"  {i}: {col}")
    except Exception as e:
        print(f"❌ Error loading CSV: {e}")
        return 1

    if not training_indices:
        training_indices = _safe_input("\nEnter training features (e.g., '1-13, 15, 19'): ").strip()
    if not target_index:
        target_index = _safe_input("Enter target feature (single index, e.g., '24'): ").strip()

    # Parse training features
    training_features = _parse_indices(training_indices)

    # Validate target index and echo selection
    try:
        tidx = int(target_index)
        target_feature_name = df.columns[tidx]
        print(f"✅ Target feature '{target_feature_name}' confirmed at index {tidx}")
    except Exception:
        print(f"❌ Invalid target feature index: {target_index}")
        return 1

    print(f"\n✅ Selected Training Features: {[df.columns[int(i)] for i in training_features]}")
    print(f"✅ Selected Target Feature: {df.columns[int(target_index)]}")

    # Execute graph (supervised only)
    test = GraphDirectTest()
    try:
        result = await test.run_test(
            user_goal=user_goal,
            data_path=data_path,
            training_features=training_features,
            target_feature=target_index,
            clarification_text=clarification_text,
        )
        print("\n🎉 Execution completed successfully!")
        print(f"📊 Check results in: {test.artifacts_dir}")
        return 0
    except Exception as e:
        print(f"\n❌ Execution failed: {e}")
        return 1


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    sys.exit(exit_code)