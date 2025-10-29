"""
Workflow Nodes for TriAgent Framework

This module contains all the workflow node implementations for the TriAgent workflow.
Each node represents a stage in the research pipeline.
"""

import asyncio
import logging
import os
from typing import Dict, Any, List
import json
from pathlib import Path

from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, interrupt
from langchain_core.messages import HumanMessage

from .state import TriAgentState, ScopingState, DataAnalysisState, ReportGenerationState, DeepResearchState
try:
    from ..core.utils import get_timestamp
except ImportError:
    from core.utils import get_timestamp


class WorkflowNodes:
    """
    Collection of workflow nodes for the TriAgent framework.
    
    Each node method implements a specific stage of the research workflow.
    """
    
    def __init__(self, agents: Dict[str, Any], tools: Dict[str, Any], logger: logging.Logger):
        """Initialize workflow nodes with agents, tools, and logger."""
        self.agents = agents
        self.tools = tools
        self.logger = logger
    
    async def scoping_node(self, state: TriAgentState) -> TriAgentState:
        """
        Execute the scoping stage.
        
        This node clarifies research goals and generates Brief-1.
        """
        self.logger.info("Executing scoping stage...")
        
        try:
            # Extract user research goal
            user_goal = state.get("user_research_goal", "Research goal not specified")
            
            # Execute scoping agent
            scoping_result = await self.agents["scoping"].process({
                "user_research_goal": user_goal,
                "raw_data_path": state.get("raw_data_path"),
                "target_features": state.get("target_features", [])
            })
            
            # Check if clarification is needed
            if scoping_result.get("status") == "clarification_needed":
                # Use LangGraph interrupt for human-in-the-loop
                clarification_question = scoping_result.get("clarification_question")
                
                if clarification_question:
                    self.logger.info("❓ Clarification needed from user - using LangGraph interrupt")
                    
                    # Use interrupt to pause execution and wait for human input
                    user_response = interrupt({
                        "question": clarification_question,
                        "context": "Please provide clarification for your research goal to generate a comprehensive research brief."
                    })
                    
                    # Process the user's response
                    if not user_response or not user_response.strip():
                        # User skipped clarification, use a default response
                        user_response = "Please proceed with a comprehensive literature review focusing on clinical studies and mechanistic explanations."
                    
                    self.logger.info(f"📝 Processing user clarification: {user_response[:100]}...")
                    
                    # Call the scoping agent to handle the clarification, passing the original goal for context
                    clarification_result = await self.agents["scoping"].handle_clarification_response(user_response, original_goal=user_goal)
                    
                    if clarification_result.get("status") == "success":
                        brief_1_data = clarification_result.get("brief_1", {})
                        
                        # Update state with resolved clarification
                        state["scoping"] = ScopingState(
                            research_brief=brief_1_data.get("research_brief", ""),
                            clarified_goal=brief_1_data.get("brief_1", ""),
                            assumptions=brief_1_data.get("assumptions", []),
                            open_questions=brief_1_data.get("open_questions", []),
                            needs_clarification=False,
                            clarification_question=None,
                            user_messages=[HumanMessage(content=user_goal), HumanMessage(content=user_response)],
                            status="completed"
                        )
                        
                        # Extract Brief-1
                        state["brief_1"] = brief_1_data
                        
                        self.logger.info("✅ Clarification processed successfully")
                        self.logger.info(f"📋 Brief-1 generated: {brief_1_data.get('research_brief', '')[:100]}...")
                    else:
                        # Clarification failed, use fallback
                        brief_1_data = {
                            "research_brief": user_goal,
                            "brief_1": user_goal,
                            "assumptions": ["Research will be conducted using standard scientific methods"],
                            "open_questions": [user_goal],
                            "success_metrics": ["Comprehensive understanding of the research topic"],
                            "query_seeds": [f"research {user_goal}", "research comprehensive", "research evidence"]
                        }
                        
                        state["scoping"] = ScopingState(
                            research_brief=brief_1_data["research_brief"],
                            clarified_goal=brief_1_data["brief_1"],
                            assumptions=brief_1_data["assumptions"],
                            open_questions=brief_1_data["open_questions"],
                            needs_clarification=False,
                            clarification_question=None,
                            user_messages=[HumanMessage(content=user_goal)],
                            status="completed"
                        )
                        
                        state["brief_1"] = brief_1_data
                        
                        self.logger.info("⚠️ Clarification failed, using fallback Brief-1")
                        self.logger.info(f"📋 Brief-1 generated: {brief_1_data['research_brief'][:100]}...")
                else:
                    # No clarification question, use fallback
                    brief_1_data = {
                        "research_brief": user_goal,
                        "brief_1": user_goal,
                        "assumptions": ["Research will be conducted using standard scientific methods"],
                        "open_questions": [user_goal],
                        "success_metrics": ["Comprehensive understanding of the research topic"],
                        "query_seeds": [f"research {user_goal}", "research comprehensive", "research evidence"]
                    }
                    
                    state["scoping"] = ScopingState(
                        research_brief=brief_1_data["research_brief"],
                        clarified_goal=brief_1_data["brief_1"],
                        assumptions=brief_1_data["assumptions"],
                        open_questions=brief_1_data["open_questions"],
                        needs_clarification=False,
                        clarification_question=None,
                        user_messages=[HumanMessage(content=user_goal)],
                        status="completed"
                    )
                    
                    state["brief_1"] = brief_1_data
                    
                    self.logger.info("⚠️ No clarification question, using fallback Brief-1")
                    self.logger.info(f"📋 Brief-1 generated: {brief_1_data['research_brief'][:100]}...")
                
            else:
                # Normal flow - generate Brief-1
                brief_1_data = scoping_result.get("brief_1", {})
                
                # Update state with scoping results
                state["scoping"] = ScopingState(
                    research_brief=brief_1_data.get("research_brief", ""),
                    clarified_goal=brief_1_data.get("brief_1", ""),
                    assumptions=brief_1_data.get("assumptions", []),
                    open_questions=brief_1_data.get("open_questions", []),
                    needs_clarification=False,
                    clarification_question=None,
                    user_messages=[HumanMessage(content=user_goal)],
                    status="completed"
                )
                
                # Extract Brief-1
                state["brief_1"] = brief_1_data
                
                self.logger.info("✅ Scoping stage completed successfully")
                self.logger.info(f"📋 Brief-1 generated: {brief_1_data.get('research_brief', '')[:100]}...")
            
        except Exception as e:
            # Check if this is an interrupt (which is expected behavior)
            if "Interrupt" in str(type(e)):
                self.logger.info("⏸️ Scoping stage interrupted for human input")
                # Re-raise the interrupt so it can be handled by the graph
                raise
            else:
                self.logger.error(f"Scoping stage failed: {e}")
                state["scoping"] = ScopingState(
                    research_brief="",
                    clarified_goal="",
                    assumptions=[],
                    open_questions=[],
                    needs_clarification=False,
                    clarification_question=None,
                    user_messages=[],
                    status="failed"
                )
                state["brief_1"] = {}
        
        return state
    
    async def data_analysis_node(self, state: TriAgentState) -> TriAgentState:
        """
        Execute the data analysis stage.
        
        This node performs EDA and AutoML analysis to generate Brief-2.
        """
        self.logger.info("Executing data analysis stage...")
        
        try:
            # Get Brief-1 from scoping
            brief_1 = state.get("brief_1", {})
            raw_data_path = state.get("raw_data_path")
            
            if not raw_data_path:
                self.logger.warning("No raw data path provided, skipping data analysis")
                state["data_analysis"] = DataAnalysisState(
                    eda_overview={},
                    automl_results={},
                    brief_1=brief_1,
                    brief_2={},
                    target_features=[],
                    biomarkers=[],
                    evidence_hooks=[],
                    analysis_summary="No data analysis performed - no data path provided",
                    key_insights=[],
                    status="skipped"
                )
                state["brief_2"] = {}
                return state
            
            # Execute EDA
            self.logger.info("Performing Exploratory Data Analysis...")
            eda_result = await self.tools["eda"].execute({
                "data_path": raw_data_path,
                # EDA expects key named "target_features"; source it from training_features if present
                "target_features": state.get("training_features", state.get("target_features", [])),
                "context": brief_1
            })
            
            # Execute AutoML using the new programmatic interface
            self.logger.info("Performing AutoML analysis using integrated runner...")
            
            # Import the AutoML runner function
            from tools.automl.automl_runner import run_automl_analysis
            
            # Get the target feature name from the target feature index
            target_feature_name = None
            target_feature_idx = state.get("target_feature")
            
            self.logger.info(f"🔍 DEBUG: target_feature_idx from state: {target_feature_idx}")
            self.logger.info(f"🔍 DEBUG: state keys: {list(state.keys())}")
            
            if target_feature_idx is not None:
                try:
                    import pandas as pd
                    df = pd.read_csv(raw_data_path)
                    target_feature_idx = int(target_feature_idx)
                    if target_feature_idx < len(df.columns):
                        target_feature_name = df.columns[target_feature_idx]
                        self.logger.info(f"✅ Target feature identified: {target_feature_name}")
                    else:
                        self.logger.warning(f"Target feature index {target_feature_idx} out of range")
                        target_feature_name = "target"
                except Exception as e:
                    self.logger.warning(f"Could not determine target feature name: {e}")
                    target_feature_name = "target"
            else:
                self.logger.warning("No target feature specified")
                target_feature_name = "target"
            
            # Get excluded features from state or use empty list as default
            # The data analysis agent should determine which features to exclude
            excluded_features = state.get("excluded_features", [])

            # Enforce user-selected training features by excluding everything else
            # state["training_features"] (or legacy state["target_features"]) contains either indices (as strings) and/or names selected for training
            try:
                import pandas as _pd
                _df_cols = list(_pd.read_csv(raw_data_path, nrows=1).columns)

                # Collect selected indices and any direct names
                selected_spec = state.get("training_features", state.get("target_features", [])) or []
                selected_indices = []
                selected_names_direct = set()
                for spec in selected_spec:
                    try:
                        selected_indices.append(int(spec))
                    except Exception:
                        if isinstance(spec, str) and spec in _df_cols:
                            selected_names_direct.add(spec)

                # Map indices to names within bounds
                selected_names = set(
                    [(_df_cols[i] if 0 <= i < len(_df_cols) else None) for i in selected_indices]
                )
                selected_names.discard(None)
                selected_names |= selected_names_direct

                # Compute final excluded set: all columns not selected and not the target
                final_excluded = [c for c in _df_cols if (c not in selected_names and c != target_feature_name)]

                # Merge with any pre-existing excludes, preserving order/uniqueness
                excluded_features = list(dict.fromkeys(list(excluded_features) + final_excluded))

                self.logger.info(
                    f"📊 Enforcing include set of {len(selected_names)} features; excluding {len(excluded_features)} others"
                )
            except Exception as _e:
                self.logger.warning(
                    f"Could not enforce include set from target_features; proceeding with provided excludes only: {_e}"
                )
            
            # Run AutoML using the new programmatic interface
            self.logger.info(f"🚀 Running AutoML analysis for target: {target_feature_name}")
            self.logger.info(f"📊 Excluded features: {excluded_features}")
            
            automl_result = run_automl_analysis(
                data_path=raw_data_path,
                target_feature=target_feature_name,
                excluded_features=excluded_features,
                task_type="auto",  # Auto-detect classification vs regression
                max_models=15,     # Train more models for better results
                max_runtime_secs=180,  # 3 minutes timeout
                seed=42,
                log_level="WARNING",  # Reduce noise in graph context
                mlflow=False
            )
            
            # Check if AutoML was successful
            if automl_result.get("status") != "success":
                self.logger.error(f"AutoML analysis failed: {automl_result.get('message', 'Unknown error')}")
                # Use empty results but continue with the workflow
                automl_result = {
                    "status": "error",
                    "message": automl_result.get("message", "AutoML analysis failed"),
                    "feature_importance": {},
                    "model_performance": {},
                    "eda_overview": {},
                    "automl_results": {}
                }
            else:
                self.logger.info("✅ AutoML analysis completed successfully")
                self.logger.info(f"🏆 Best Model: {automl_result.get('best_model', 'N/A')}")
                self.logger.info(f"🔧 Best Algorithm: {automl_result.get('best_algorithm', 'N/A')}")
                self.logger.info(f"📈 Top Features: {len(automl_result.get('top_features', []))}")
                self.logger.info(f"📁 Plots Generated: {len(automl_result.get('plots', []))}")
                self.logger.info(f"📄 CSV Files: {len(automl_result.get('csv_paths', []))}")
            
            # Persist at top-level for reporting
            state["automl_results"] = automl_result
            
            # Execute data analysis agent to generate Brief-2
            self.logger.info("Generating Brief-2 from analysis results...")
            analysis_result = await self.agents["data_analysis"].process({
                "eda_overview": eda_result,
                "automl_results": automl_result,
                "brief_1": brief_1,
                # Use the name training_features as requested; the agent currently doesn't depend on it
                "training_features": state.get("training_features", state.get("target_features", [])),
                "target_feature": target_feature_name  # Pass the target feature name
            })
            
            # Extract the Brief-2 text from the analysis result
            brief_2_text = analysis_result.get("brief_2", "") if isinstance(analysis_result, dict) else str(analysis_result)
            
            # Log the Brief-2 generation result
            if brief_2_text:
                self.logger.info(f"✅ Brief-2 generated by data analysis agent: {len(brief_2_text)} characters")
            else:
                self.logger.warning("⚠️ Brief-2 is empty from data analysis agent")
            
            # Update state with data analysis results
            state["data_analysis"] = DataAnalysisState(
                eda_overview=eda_result,
                automl_results=automl_result,
                brief_1=brief_1,
                brief_2=brief_2_text,  # This is now just the text string
                target_features=[target_feature_name],  # Use the target feature name
                biomarkers=[],  # Empty since we're not returning structured data
                evidence_hooks=[],  # Empty since we're not returning structured data
                analysis_summary=brief_2_text,  # Use the text as summary
                key_insights=[],  # Empty since we're not returning structured data
                status="completed"
            )
            
            # Extract Brief-2 (now just the text string)
            state["brief_2"] = brief_2_text  # This is now just the text string
            
            self.logger.info("✅ Data analysis stage completed successfully")
            if brief_2_text and isinstance(brief_2_text, str):
                self.logger.info(f"📊 Brief-2 generated: {brief_2_text[:100]}...")
            else:
                self.logger.info(f"📊 Brief-2 generated: {type(brief_2_text)} - {brief_2_text}")
            
        except Exception as e:
            self.logger.error(f"Data analysis stage failed: {e}")
            state["data_analysis"] = DataAnalysisState(
                eda_overview={},
                automl_results={},
                brief_1=state.get("brief_1", {}),
                brief_2={},
                target_features=[],
                biomarkers=[],
                evidence_hooks=[],
                analysis_summary=f"Data analysis failed: {str(e)}",
                key_insights=[],
                status="failed"
            )
            state["brief_2"] = {}
        
        return state
    
    async def deep_research_node(self, state: TriAgentState) -> TriAgentState:
        """
        Execute the unified Deep Research stage using deep_researcher.py.
        
        Inputs: Brief-1, Brief-2, user_goal
        Behavior: Runs pre-search RAG once, supervisor loop, summarization.
        Outputs: retrieved, assigned_topics, conversation, final_summary; also populates evidence_store.
        """
        self.logger.info("Executing Deep Research stage (OpenResearch + RAG)...")
        try:
            brief_1 = state.get("brief_1", {})
            brief_2 = state.get("brief_2", "")
            user_goal = state.get("user_research_goal", "")

            # Set environment variables to pass briefs compactly to deep_researcher prompts
            try:
                os.environ["TRIAGENT_BRIEF_1_JSON"] = json.dumps(brief_1, ensure_ascii=False) if isinstance(brief_1, dict) else str(brief_1)
            except Exception:
                os.environ["TRIAGENT_BRIEF_1_JSON"] = str(brief_1)
            os.environ["TRIAGENT_BRIEF_2_TEXT"] = brief_2 if isinstance(brief_2, str) else json.dumps(brief_2, ensure_ascii=False)
            # Force single-process RAG to avoid asyncio.run() within existing event loop
            os.environ["TRIAGENT_RAG_SINGLE_PROCESS"] = os.environ.get("TRIAGENT_RAG_SINGLE_PROCESS", "1")

            # Optionally stream partial results into a file during run
            results_dir = Path("agents/open_research")
            results_dir.mkdir(parents=True, exist_ok=True)
            partial_path = results_dir / "results.json"
            os.environ["TRIAGENT_RESULTS_PATH"] = str(partial_path.resolve())
            
            # Prefer DeepResearchAgent if registered; fallback to direct module
            result = None
            agent = self.agents.get("deep_research")
            if agent is not None:
                mode_str = "supervised" if agent.__class__.__name__ == "DeepResearchAgentSupervised" else "baseline"
                self.logger.info(f"🔬 Deep Research mode: {mode_str}")
                result = await agent.process({
                    "user_goal": user_goal,
                    "brief_1": brief_1,
                    "brief_2": brief_2,
                    "tools": self.tools,
                })
            else:
                raise RuntimeError("DeepResearchAgentSupervised is required; baseline open_research path is disabled")

            # Normalize structure and update state
            deep_state: DeepResearchState = DeepResearchState(
                brief_1=brief_1 if isinstance(brief_1, dict) else {},
                brief_2=brief_2,
                user_goal=user_goal,
                retrieved=result.get("retrieved", {}),
                assigned_topics=result.get("assigned_topics", []),
                conversation=result.get("conversation", []),
                final_summary=result.get("final_summary", ""),
                status="completed",
            )

            state["deep_research"] = deep_state

            # Prefer agent-produced evidence_store if available
            evidence_store: List[Dict[str, Any]] = []
            if isinstance(result, dict) and isinstance(result.get("evidence_store"), list):
                evidence_store = result.get("evidence_store")
            else:
                # Fallback: synthesize from retrieved if agent not provided
                per_source = deep_state.get("retrieved", {}).get("per_source_results", {})
                for source, items in (per_source or {}).items():
                    for it in (items or []):
                        rec = it if isinstance(it, dict) else {}
                        meta = rec.get("metadata", {}) if isinstance(rec.get("metadata", {}), dict) else {}
                        if "url" not in meta and isinstance(rec.get("url"), str):
                            meta["url"] = rec.get("url")
                        if "doi" not in meta and isinstance(rec.get("doi"), str):
                            meta["doi"] = rec.get("doi")
                        title = rec.get("title") or meta.get("title") or ""
                        content = rec.get("content") or rec.get("page_content") or rec.get("abstract") or meta.get("abstract") or ""
                        try:
                            relevance_score = float(rec.get("re_rank_score", rec.get("similarity_score", 0.0)))
                        except Exception:
                            relevance_score = 0.0
                        url = meta.get("url"); doi = meta.get("doi")
                        if not (url or doi):
                            continue
                        if not isinstance(content, str) or len(content.strip()) < 120:
                            continue
                        if not isinstance(title, str) or not title.strip():
                            title = (content.strip()[:80] + "...") if len(content.strip()) > 80 else content.strip()
                        evidence_store.append({
                            "title": title,
                            "content": content,
                            "source_type": source,
                            "tool_used": "deep_research_rag_runner",
                            "relevance_score": relevance_score,
                            "grounding_score": 0.0,
                            "provenance": {"source": source, "vector_db": source},
                            "metadata": meta,
                            "source_citation": (doi or url) if isinstance(doi or url, str) else "",
                        })
            
            state["evidence_store"] = evidence_store
            # Persist debug artifact and topics for examination
            try:
                if isinstance(result, dict) and result.get("debug"):
                    state["topics_plan"] = result.get("topics_plan", state.get("topics_plan"))
                    state["deep_research_debug"] = result.get("debug")
            except Exception:
                pass
            
            self.logger.info("✅ Deep Research stage completed successfully")
            self.logger.info(f"📚 Assigned topics: {len(deep_state.get('assigned_topics', []))}")
            self.logger.info(f"🔎 Evidence collected: {len(evidence_store)} items")
            
        except Exception as e:
            self.logger.error(f"Deep Research stage failed: {e}")
            state["deep_research"] = {
                "status": "failed",
                "error": str(e)
            }
        
        return state
    
    async def report_generation_node(self, state: TriAgentState) -> TriAgentState:
        """
        Execute the report generation stage.
        
        This node generates the final research report and assesses quality.
        """
        self.logger.info("Executing report generation stage...")
        
        try:
            # Get research findings and evidence
            research_results = state.get("research_execution", {}).get("research_results", [])
            evidence_store = state.get("evidence_store", [])
            brief_1 = state.get("brief_1", {})
            brief_2 = state.get("brief_2", "")
            
            # Locate latest AutoML artifacts directory
            from pathlib import Path
            # Use relative paths from framework root
            framework_root = Path(__file__).parent.parent
            automl_root = framework_root / "data" / "automl"
            latest_automl_dir = None
            automl_artifacts: list[str] = []
            if automl_root.exists():
                run_dirs = sorted([p for p in automl_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime, reverse=True)
                if run_dirs:
                    latest_automl_dir = run_dirs[0]
                    # collect common artifacts (plots, metrics)
                    for ext in ("*.png", "*.jpg", "*.pdf", "*.json", "*.csv", "*.html"):
                        automl_artifacts.extend([str(p) for p in latest_automl_dir.rglob(ext)])
            
            # Trace evidence sources to local files and vector DB
            fetched_root = framework_root / "data" / "fetched_full_text"
            vector_db_root = framework_root / "data" / "vector_databases"
            traced_evidence = []
            for item in evidence_store or []:
                doi = (item.get("metadata", {}) or {}).get("doi", "") or item.get("doi", "")
                title = item.get("title", "")
                resolved_files: list[str] = []
                try:
                    if doi and fetched_root.exists():
                        safe_doi = doi.replace("/", "_")
                        matches = list(fetched_root.rglob(f"*{safe_doi}*"))
                        resolved_files.extend([str(p) for p in matches if p.is_file()])
                    if not resolved_files and title and fetched_root.exists():
                        safe_title = "".join(ch if ch.isalnum() or ch in (" ", "-", "_") else "_" for ch in title)
                        matches = list(fetched_root.rglob(f"*{safe_title[:40]}*"))
                        resolved_files.extend([str(p) for p in matches if p.is_file()])
                except Exception:
                    pass
                traced_evidence.append({
                    "title": title,
                    "doi": doi,
                    "source_type": item.get("source_type", ""),
                    "tool_used": item.get("tool_used", ""),
                    "vector_db": (item.get("provenance", {}) or {}).get("vector_db", ""),
                    "resolved_files": resolved_files,
                })
            
            # Require ReportingAgent with no fallback
            if "report_generation" not in self.agents:
                raise RuntimeError("ReportingAgent is required but not found in agents dictionary")

            # Prepare a plain-text Brief-1 for reporting context while keeping original dict in state
            brief_1_text = ""
            if isinstance(brief_1, dict):
                brief_1_text = brief_1.get("research_brief", "") or brief_1.get("brief_1", "") or json.dumps(brief_1, ensure_ascii=False)
            elif isinstance(brief_1, str):
                brief_1_text = brief_1

            # Extract workflow information from state
            workflow_info = {
                "scoping_info": {
                    "questions": [state.get("clarification_question", "")] if state.get("clarification_question") else [],
                    "responses": [state.get("user_clarification_response", "")] if state.get("user_clarification_response") else [],
                    "reflections": "Scoping agent identified key clarification needs for the research query."
                },
                "brief_generation": {
                    "brief_1_process": "Brief-1 generated from user query and clarification responses",
                    "brief_1_reflections": "Research context established based on user requirements",
                    "brief_2_process": "Brief-2 generated from AutoML feature importance analysis",
                    "brief_2_reflections": "Data-driven feature importance scores extracted from model analysis"
                },
                "analysis_info": {
                    "reflections": "AutoML analysis completed with comprehensive model training and feature importance extraction"
                },
                "supervisor_info": {
                    "topics": state.get("deep_research", {}).get("research_topics", []),
                    "assignments": state.get("deep_research", {}).get("sub_agent_assignments", []),
                    "reflections": state.get("deep_research", {}).get("supervisor_reflections", []),
                    "final_summary": state.get("deep_research", {}).get("final_summary", "")
                },
                "sub_agent_info": {
                    "topics": state.get("deep_research", {}).get("individual_topics", []),
                    "thinking_process": state.get("deep_research", {}).get("sub_agent_thinking", []),
                    "evidence_analysis": state.get("deep_research", {}).get("evidence_analysis", []),
                    "findings": state.get("deep_research", {}).get("sub_agent_findings", []),
                    "reflections": state.get("deep_research", {}).get("sub_agent_reflections", [])
                }
            }

            report_result = await self.agents["report_generation"].process({
                "report_type": "comprehensive",
                "analysis_results": state.get("automl_results", {}) or {},
                "grounding_results": workflow_info,  # Pass workflow info as grounding_results
                "retrieved_data": evidence_store or [],
                "context": {
                    "user_goal": state.get("user_research_goal", ""),
                    "user_clarifications": {
                        "clarification_question": state.get("clarification_question", ""),
                        "clarification_response": state.get("user_clarification_response", ""),
                    },
                    "brief_1": brief_1_text,
                    "brief_2": brief_2,
                    "automl_artifacts_dir": str(latest_automl_dir) if latest_automl_dir else "",
                    "automl_artifacts": automl_artifacts,
                    "traced_evidence": traced_evidence,
                    "raw_data_path": state.get("raw_data_path", ""),
                    "target_features": state.get("target_features", []),
                    "excluded_features": state.get("excluded_features", []),
                    "execution_info": {
                        "start_time": state.get("start_time", ""),
                        "end_time": get_timestamp(),
                        "session_duration": 0.0,  # Will be calculated
                        "status": "completed"
                    }
                },
                "use_critic": False,
                "check_hallucination": False,
            })

            # Normalize reporting agent output
            normalized_report_content = ""
            normalized_sections = {}
            if isinstance(report_result, dict):
                # ReportingAgent returns {"report": {content, sections, metadata}, ...}
                if "report" in report_result and isinstance(report_result["report"], dict):
                    normalized_report_content = str(report_result["report"].get("content", ""))
                    normalized_sections = report_result["report"].get("sections", {}) or {}
                elif "summary" in report_result:
                    normalized_report_content = str(report_result.get("summary", ""))
                elif "technical_report" in report_result:
                    normalized_report_content = str(report_result.get("technical_report", ""))
                elif "custom_report" in report_result:
                    normalized_report_content = str(report_result.get("custom_report", ""))
                else:
                    normalized_report_content = str(report_result)
            else:
                normalized_report_content = str(report_result)

            # Best-effort export to PDF from sections
            report_artifacts: list[str] = []
            try:
                # Try to import PDF generation libraries
                try:
                    from reportlab.lib.pagesizes import A4
                    from reportlab.pdfgen import canvas
                    from reportlab.lib.units import cm
                    from reportlab.lib.utils import ImageReader
                    from PIL import Image
                except ImportError as import_error:
                    raise ImportError(f"PDF generation libraries not available: {import_error}")
                reports_dir = framework_root / "reports"
                reports_dir.mkdir(exist_ok=True)
                
                # Generate PDF filename with UUID and timestamp
                import uuid
                run_uuid = str(uuid.uuid4())[:8]  # Short UUID for readability
                timestamp = get_timestamp().replace(":", "-").replace(" ", "_")
                pdf_filename = f"triagent_report_{run_uuid}_{timestamp}.pdf"
                pdf_path = reports_dir / pdf_filename
                c = canvas.Canvas(str(pdf_path), pagesize=A4)
                width, height = A4
                y = height - 2*cm
                c.setFont("Helvetica-Bold", 14)
                c.drawString(2*cm, y, "TriAgent Research Report")
                y -= 1*cm
                c.setFont("Helvetica", 10)
                
                # Add text content
                if normalized_sections:
                    for title_key, content in normalized_sections.items():
                        title = str(title_key).replace("_", " ").title()
                        if y < 3*cm:
                            c.showPage(); y = height - 2*cm; c.setFont("Helvetica", 10)
                        c.setFont("Helvetica-Bold", 11)
                        c.drawString(2*cm, y, title)
                        y -= 0.6*cm
                        c.setFont("Helvetica", 9)
                        for line in str(content).splitlines():
                            for chunk in [line[i:i+110] for i in range(0, len(line), 110)]:
                                if y < 2*cm:
                                    c.showPage(); y = height - 2*cm; c.setFont("Helvetica", 9)
                                c.drawString(2*cm, y, chunk)
                                y -= 0.4*cm
                        y -= 0.3*cm
                else:
                    # Single content fallback
                    c.setFont("Helvetica", 9)
                    for line in normalized_report_content.splitlines():
                        for chunk in [line[i:i+110] for i in range(0, len(line), 110)]:
                            if y < 2*cm:
                                c.showPage(); y = height - 2*cm; c.setFont("Helvetica", 9)
                            c.drawString(2*cm, y, chunk)
                            y -= 0.4*cm
                
                # Add AutoML plots if available
                automl_results = state.get("automl_results", {})
                plots_dir = automl_results.get("plots_dir")
                plots_list = automl_results.get("plots", [])
                
                if plots_dir and plots_list:
                    c.showPage()  # Start new page for plots
                    y = height - 2*cm
                    c.setFont("Helvetica-Bold", 12)
                    c.drawString(2*cm, y, "AutoML Analysis Plots")
                    y -= 1*cm
                    
                    plots_path = Path(plots_dir)
                    for plot_name in plots_list:
                        plot_path = plots_path / plot_name
                        if plot_path.exists():
                            try:
                                # Add plot title
                                c.setFont("Helvetica-Bold", 10)
                                plot_title = plot_name.replace(".png", "").replace("_", " ").title()
                                c.drawString(2*cm, y, plot_title)
                                y -= 0.5*cm
                                
                                # Add the image
                                img = ImageReader(str(plot_path))
                                img_width, img_height = img.getSize()
                                
                                # Scale image to fit page width (with margins)
                                max_width = width - 4*cm
                                max_height = height - 6*cm
                                
                                scale_w = max_width / img_width
                                scale_h = max_height / img_height
                                scale = min(scale_w, scale_h, 0.8)  # Max 80% of page
                                
                                scaled_width = img_width * scale
                                scaled_height = img_height * scale
                                
                                # Center image horizontally
                                x_offset = (width - scaled_width) / 2
                                
                                # Check if image fits on current page
                                if y - scaled_height < 2*cm:
                                    c.showPage()
                                    y = height - 2*cm
                                
                                c.drawImage(img, x_offset, y - scaled_height, 
                                          width=scaled_width, height=scaled_height)
                                y -= scaled_height + 1*cm
                                
                            except Exception as e:
                                self.logger.warning(f"Failed to add plot {plot_name}: {e}")
                                continue
                
                c.save()
                report_artifacts.append(str(pdf_path))
            except Exception as e:
                self.logger.warning(f"PDF generation failed: {e}")
                # Ignore PDF generation failure; keep content only
                pass
            
            # Assess report quality using hallucination grader
            quality_assessment = {}
            if self.tools.get("hallucination_grader"):
                try:
                    quality_assessment = await self.tools["hallucination_grader"].execute({
                        "generated_text": report_result.get("report_content", ""),
                        "evidence": evidence_store,
                        "assessment_types": ["evidence_support", "claim_grounding", "factual_consistency"]
                    })
                except Exception as e:
                    self.logger.warning(f"Quality assessment failed: {e}")
                    quality_assessment = {"error": str(e)}
            
            # Update state with report generation results
            state["report_generation"] = ReportGenerationState(
                research_findings=research_results,
                evidence_store=evidence_store,
                brief_1=brief_1,
                brief_2=brief_2,
                report_content=report_result.get("report_content", ""),
                quality_assessment=quality_assessment,
                evidence_citations=len(evidence_store),
                report_artifacts=report_result.get("report_artifacts", []),
                status="completed"
            )
            
            # Update final report
            state["final_report"] = {
                "content": normalized_report_content,
                "quality_assessment": quality_assessment,
                "evidence_citations": len(evidence_store),
                "report_artifacts": report_artifacts
            }
            
            # Update final status
            state["status"] = "completed"
            state["end_time"] = "now"  # Would be actual datetime in real implementation
            
            self.logger.info("✅ Report generation stage completed successfully")
            self.logger.info(f"📄 Final report generated with {len(evidence_store)} evidence citations")
            
        except Exception as e:
            self.logger.error(f"Report generation stage failed: {e}")
            state["report_generation"] = ReportGenerationState(
                research_findings=[],
                evidence_store=[],
                brief_1={},
                brief_2={},
                report_content="",
                quality_assessment={},
                evidence_citations=0,
                report_artifacts=[],
                status="failed"
            )
            state["status"] = "failed"
        
        return state 