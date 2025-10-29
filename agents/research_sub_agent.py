"""
Research Sub-Agent for TriAgent Framework

This agent handles topic-specific research execution:
1. Receives a research topic and context
2. Executes research using available tools
3. Generates findings with evidence support
4. Provides grounding analysis and quality assessment
"""

import uuid
import json
from typing import Dict, Any, List, Optional
from typing_extensions import TypedDict
from pathlib import Path
import asyncio
import subprocess
import re
import os
import sys

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from datetime import datetime
from pydantic import BaseModel, Field

from .base_agent import BaseAgent, AgentConfig
try:
    from ..core.configuration import load_configuration
    from ..graph.state import ResearchSubAgentState, ResearchFinding, EvidenceItem
except ImportError:
    from core.configuration import load_configuration
    from graph.state import ResearchSubAgentState, ResearchFinding, EvidenceItem
try:
    from ..core import (
        research_sub_agent_system_prompt,
        research_execution_prompt,
        compress_research_system_prompt,
        compress_research_simple_human_message,
        get_today_str,
        get_timestamp,
    )
except ImportError:
    from core import (
        research_sub_agent_system_prompt,
        research_execution_prompt,
        compress_research_system_prompt,
        compress_research_simple_human_message,
        get_today_str,
        get_timestamp,
    )


class ResearchClaim(BaseModel):
    """Research claim with evidence support."""
    claim_id: str = Field(description="Unique identifier for the claim")
    claim_statement: str = Field(description="The claim being made")
    evidence_ids: List[str] = Field(description="IDs of supporting evidence")
    confidence_level: float = Field(description="Confidence in the claim (0-1)")
    claim_type: str = Field(description="Type of claim (fact, inference, hypothesis)")


class GroundingAnalysis(BaseModel):
    """Analysis of claim grounding and support."""
    grounded_flag: bool = Field(description="Whether the claim is grounded in evidence")
    grounding_score: float = Field(description="Grounding score (0-1)")
    grounding_rationale: str = Field(description="Explanation of grounding assessment")
    evidence_strength: str = Field(description="Strength of supporting evidence")
    gaps_in_evidence: List[str] = Field(description="Gaps or limitations in evidence")


class ResearchSubAgent(BaseAgent):
    """
    Research Sub-Agent for topic-specific research execution.
    
    This agent is responsible for:
    1. Executing research on a specific topic
    2. Retrieving and grading evidence
    3. Generating grounded findings
    4. Assessing novelty when evidence is insufficient
    """
    
    def __init__(self, config: Optional[AgentConfig] = None):
        """Initialize the research sub-agent."""
        cfg = load_configuration()
        default_config = AgentConfig(
            model_name=cfg.research_model,
            temperature=cfg.research_temperature,  # Lower temperature for more consistent output
            system_prompt=research_sub_agent_system_prompt,
            tools=[],  # Will be populated with research tools
            memory_enabled=True,
            output_dir="data/output"
        )
        
        if config:
            # Merge with default config
            for key, value in config.items():
                if key in default_config:
                    default_config[key] = value
        
        super().__init__("research_sub_agent", default_config)
        
        # Research execution state
        self.research_topic: Optional[Dict[str, Any]] = None
        self.research_context: Optional[Dict[str, Any]] = None
        self.queries_executed: List[str] = []
        self.evidence_retrieved: List[Dict[str, Any]] = []
        self.research_iterations: int = 0
        
        # Output state
        self.findings: List[Dict[str, Any]] = []
        self.grounding_analysis: Dict[str, Any] = {}
        self.evidence_ids: List[str] = []
        
        # Quality metrics
        self.relevance_scores: List[float] = []
        self.grounding_scores: List[float] = []
        
        self.logger.info("Research Sub-Agent initialized")
        # Central configuration
        self.configuration = load_configuration()
        # Prefer subprocess-based RAG runner for isolation
        self.use_rag_subprocess: bool = True
        
        # Optional JSONL tracing
        self._trace_dir = Path("data/output/traces/research_sub_agent")
        try:
            self._trace_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        self._trace_path = None

    def _init_trace_session(self, topic: Dict[str, Any]) -> None:
        try:
            topic_slug = (topic.get("topic_name") or topic.get("name") or "topic").strip().replace(" ", "_")[:60]
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            self._trace_path = self._trace_dir / f"trace_{ts}_{topic_slug}.jsonl"
        except Exception:
            self._trace_path = None

    def _trace_write(self, event: str, payload: Dict[str, Any]) -> None:
        try:
            if not self._trace_path:
                return
            rec = {"ts": datetime.now().isoformat(), "event": event, "payload": payload}
            with open(self._trace_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def _rag_runner_path(self) -> Path:
        # research_sub_agent.py → agents/ → triagent_framework/ → tools/rag/rag_tool_runner.py
        here = Path(__file__).resolve()
        triagent_framework_dir = here.parent.parent  # .../triagent_framework
        runner = triagent_framework_dir / "tools" / "rag" / "rag_tool_runner.py"
        return runner

    def _parse_rag_stdout(self, stdout_text: str) -> Dict[str, Any]:
        try:
            m = re.search(r"JSON_RESULT_START\n([\s\S]*?)\nJSON_RESULT_END", stdout_text)
            if not m:
                return json.loads(stdout_text)
            return json.loads(m.group(1))
        except Exception:
            return {}

    async def _run_rag_subprocess(self, query: str, per_source_m: int = 30, per_source_n: int = 8, max_articles: int = 8, timeout_secs: int = 300) -> Dict[str, Any]:
        runner = self._rag_runner_path()
        if not runner.exists():
            self.logger.warning(f"rag_tool_runner.py not found at: {runner}")
            return {}
        env = os.environ.copy()
        env["TRIAGENT_RAG_SINGLE_PROCESS"] = "1"
        env.setdefault("JOBLIB_MULTIPROCESSING", "0")
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
        env.setdefault("NUMEXPR_NUM_THREADS", "1")
        env["PER_SOURCE_M"] = str(per_source_m)
        env["PER_SOURCE_N"] = str(per_source_n)
        env["TRIAGENT_MAX_ARTICLES"] = str(max_articles)
        # Force FAISS mode to avoid ChromaDB concurrency issues
        env["TRIAGENT_VECTOR_DB"] = "faiss"
        env["TRIAGENT_RAG_SERVER_MODE"] = "false"
        try:
            run_id = uuid.uuid4().hex
            env.setdefault("TRIAGENT_DATA_DIR", f"/tmp/triagent_run_{run_id}")
        except Exception:
            pass

        def _invoke():
            return subprocess.run(
                [sys.executable, str(runner), query],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
                env=env,
            )

        try:
            proc = await asyncio.wait_for(asyncio.to_thread(_invoke), timeout=timeout_secs)
        except asyncio.TimeoutError:
            self.logger.warning(f"RAG subprocess timed out for query: {query[:120]}")
            return {}
        stdout_text = proc.stdout or ""
        if proc.returncode != 0:
            self.logger.warning(f"RAG subprocess exit code {proc.returncode}. Output head: {stdout_text[:400]}")
            return {}
        return self._parse_rag_stdout(stdout_text)

    def _safe_normalize_score(self, value: Any, default: float = 0.5) -> float:
        try:
            v = float(value)
            if not (v == v) or v == float('inf') or v == float('-inf'):
                return default
            if v > 1.0:
                v = v / 100.0
            if v < 0.0:
                v = 0.0
            if v > 1.0:
                v = 1.0
            return v
        except Exception:
            return default

    async def _grade_evidence_llm(self, topic_name: str, query: str, content: str) -> Dict[str, float]:
        try:
            model = getattr(self, "model", None)
            if model is None:
                return {"relevance_score": 0.5, "grounding_score": 0.0}
            system_msg = SystemMessage(content=(
                "You are a strict research evidence grader. Score both: (1) relevance to the research query/topic,"
                " and (2) grounding (factual support and credibility). Return a JSON object with fields:"
                " relevance_score, grounding_score, each in [0,1]."
            ))
            excerpt = content[:1200]
            human_msg = HumanMessage(content=(
                f"Topic: {topic_name}\nQuery: {query}\n\nEvidence excerpt:\n{excerpt}\n\n"
                "Respond with JSON only, like: {\"relevance_score\":0.72,\"grounding_score\":0.55}"
            ))
            resp = await model.ainvoke([system_msg, human_msg])
            text = str(getattr(resp, 'content', resp))
            try:
                data = json.loads(text)
                rel = self._safe_normalize_score(data.get("relevance_score"), 0.5)
                grd = self._safe_normalize_score(data.get("grounding_score"), 0.0)
                return {"relevance_score": rel, "grounding_score": grd}
            except Exception:
                return {"relevance_score": 0.5, "grounding_score": 0.0}
        except Exception:
            return {"relevance_score": 0.5, "grounding_score": 0.0}
    
    async def _initialize_data_availability(self, research_context: Dict[str, Any]):
        """
        No-op: SubAgent does not perform any data availability preparation.
        Retrieval will be delegated to rag_tool_runner via the provided tool.
        """
        try:
            self.logger.info("🔍 Skipping data availability initialization (delegated to RAG runner)")
        except Exception:
            pass
    
    async def _initialize_comprehensive_data_sources(self, research_context: Dict[str, Any]):
        try:
            self.logger.info("🚀 Skipping data source initialization (delegated to RAG runner)")
        except Exception:
            pass
    
    async def _query_all_vector_databases(self, query: str, research_plan: Dict[str, Any], 
                                        max_results_per_db: int = 10) -> List[Dict[str, Any]]:
        """
        Query all available vector databases for comprehensive research coverage.
        
        Args:
            query: Research query
            research_plan: Research plan context
            max_results_per_db: Maximum results per vector database
            
        Returns:
            List of evidence items from all vector databases
        """
        try:
            self.logger.info(f"🔍 Querying all available vector databases for: {query[:100]}...")
            
            all_evidence = []
            
            if not hasattr(self, 'available_vector_dbs') or not self.available_vector_dbs:
                self.logger.warning("No vector databases available for querying")
                return all_evidence
            
            # Query each available vector database
            for vector_db_name in self.available_vector_dbs:
                try:
                    self.logger.info(f"  📚 Querying {vector_db_name}...")
                    
                    # Query the vector database
                    search_result = await self.rag_tool.execute({
                        "operation": "search",
                        "query": query,
                        "vector_db_name": vector_db_name,
                        "max_results": max_results_per_db,
                        "context": {"source": vector_db_name, "query": query}
                    })
                    
                    if search_result and search_result.get("status") == "success":
                        documents = search_result.get("result", {}).get("documents", [])
                        
                        # Convert to evidence format
                        for doc in documents:
                            evidence = self._convert_document_to_evidence(doc, vector_db_name, query)
                            if evidence:
                                all_evidence.append(evidence)
                        
                        self.logger.info(f"    ✅ Found {len(documents)} documents in {vector_db_name}")
                    else:
                        self.logger.warning(f"    ⚠️ No results from {vector_db_name}")
                        
                except Exception as e:
                    self.logger.warning(f"    ❌ Failed to query {vector_db_name}: {e}")
                    continue
            
            self.logger.info(f"🔍 Total evidence collected from all vector databases: {len(all_evidence)}")
            return all_evidence
            
        except Exception as e:
            self.logger.error(f"Failed to query all vector databases: {e}")
            return []
    
    def _convert_document_to_evidence(self, doc: Dict[str, Any], vector_db_name: str, query: str) -> Optional[Dict[str, Any]]:
        """
        Convert a document from vector database to evidence format.
        
        Args:
            doc: Document from vector database
            vector_db_name: Name of the vector database
            query: Original research query
            
        Returns:
            Evidence item or None if conversion fails
        """
        try:
            # Extract basic information
            title = doc.get("title", "Unknown Document")
            content = doc.get("content", "")
            similarity_score = doc.get("similarity_score", 0.0)
            
            # Determine source type and grounding score based on vector database
            source_type = vector_db_name
            grounding_score = self._get_grounding_score_for_source(vector_db_name)
            
            # Create evidence item
            evidence = {
                "title": title,
                "content": content,
                "source_type": source_type,
                "tool_used": f"RAG Tool ({vector_db_name})",
                "relevance_score": similarity_score,
                "grounding_score": grounding_score,
                "provenance": {
                    "source": vector_db_name,
                    "query": query,
                    "workflow": f"Vector Database Query → {vector_db_name}"
                },
                "metadata": {
                    "chunk_id": doc.get("chunk_id", ""),
                    "vector_db": vector_db_name,
                    "source": doc.get("source", "unknown"),
                    "source_type": doc.get("source_type", "unknown")
                }
            }
            
            # Add source-specific metadata
            if "doi" in doc:
                evidence["metadata"]["doi"] = doc["doi"]
            if "url" in doc:
                evidence["metadata"]["url"] = doc["url"]
            if "publication_date" in doc:
                evidence["metadata"]["publication_date"] = doc["publication_date"]
            
            return evidence
            
        except Exception as e:
            self.logger.warning(f"Failed to convert document to evidence: {e}")
            return None
    
    def _get_grounding_score_for_source(self, vector_db_name: str) -> float:
        """
        Get grounding score for a specific vector database source.
        
        Args:
            vector_db_name: Name of the vector database
            
        Returns:
            Grounding score (0-1)
        """
        # Define grounding scores for different source types
        grounding_scores = {
            "biorxiv_vector_db": 0.9,      # Peer-reviewed preprints
            "medrxiv_vector_db": 0.9,      # Peer-reviewed preprints
            "external_resources_vector_db": 0.8,  # External PDFs
            "fetched_articles_vector_db": 0.95,   # Full-text articles
            "websearch_vector_db": 0.7,    # Web search results
            "fulltext_vector_db": 0.95     # Full-text articles
        }
        
        return grounding_scores.get(vector_db_name, 0.7)  # Default score
    
    async def _execute_comprehensive_literature_search(self, query: str, research_plan: Dict[str, Any], 
                                                     iteration: int) -> List[Dict[str, Any]]:
        """
        Execute comprehensive literature search using OptimizedRAGRunner.
        This will automatically check for existing scraped files and use them.
        
        Args:
            query: Research query
            research_plan: Research plan context
            iteration: Current iteration number
            
        Returns:
            List of evidence items from comprehensive search
        """
        try:
            self.logger.info(f"🔍 Executing comprehensive literature search using OptimizedRAGRunner for: {query[:100]}...")
            
            # Check if OptimizedRAGRunner is available
            if not hasattr(self, 'optimized_rag_runner') or not self.optimized_rag_runner:
                self.logger.warning("OptimizedRAGRunner not available, falling back to individual tools")
                return await self._execute_fallback_literature_search(query, research_plan, iteration)
            
            # Use OptimizedRAGRunner to process query through complete pipeline
            # This will automatically check for existing scraped files at:
            # - /Users/keremdelikoyun/Desktop/TriAgent/framework/triagent_framework/data/scraping/scraped/biorxiv/biorxiv.json
            # - /Users/keremdelikoyun/Desktop/TriAgent/framework/triagent_framework/data/scraping/scraped/medrxiv/medrxiv.json
            rag_result = await self.optimized_rag_runner.process_query(query)
            
            if not rag_result or rag_result.get("status") != "success":
                self.logger.warning("OptimizedRAGRunner query processing failed")
                return await self._execute_fallback_literature_search(query, research_plan, iteration)
            
            # Extract results from the pipeline
            final_results = rag_result.get("final_results", [])
            if not final_results:
                self.logger.info("No literature content found")
                return []
            
            # Convert to evidence format
            evidence_items = []
            for result in final_results:
                evidence = {
                    "title": result.get("title", "Literature Result"),
                    "content": result.get("content", ""),
                    "source_type": result.get("source_type", "literature"),
                    "tool_used": "OptimizedRAGRunner",
                    "relevance_score": result.get("final_similarity_score", 0.0),
                    "grounding_score": 0.0,  # Will be updated by retrieval grader
                    "provenance": {
                        "source": result.get("source", "literature"),
                        "iteration": iteration + 1,
                        "query": query,
                        "vector_db": result.get("vector_db", "unknown")
                    },
                    "metadata": {
                        "topic": research_plan.get("topic_name", "Unknown"),
                        "iteration": iteration + 1,
                        "doi": result.get("metadata", {}).get("doi", ""),
                        "authors": result.get("metadata", {}).get("authors", []),
                        "date": result.get("metadata", {}).get("date", ""),
                        "is_full_document": result.get("is_full_document", False),
                        "retrieval_type": result.get("retrieval_type", "chunk")
                    }
                }
                evidence_items.append(evidence)
            
            self.logger.info(f"🔍 Comprehensive literature search completed using OptimizedRAGRunner:")
            self.logger.info(f"   - Total evidence items: {len(evidence_items)}")
            self.logger.info(f"   - Pipeline results: {rag_result.get('pipeline_results', {})}")
            
            return evidence_items
            
        except Exception as e:
            self.logger.error(f"Comprehensive literature search failed: {e}")
            return await self._execute_fallback_literature_search(query, research_plan, iteration)
    
    async def _execute_fallback_literature_search(self, query: str, research_plan: Dict[str, Any], 
                                                iteration: int) -> List[Dict[str, Any]]:
        """
        Fallback literature search using individual RAG tools.
        
        Args:
            query: Research query
            research_plan: Research plan context
            iteration: Current iteration number
            
        Returns:
            List of evidence items from fallback search
        """
        try:
            self.logger.info(f"🔄 Executing fallback literature search for: {query[:100]}...")
            
            evidence_items = []
            
            # Step 1: Query all available vector databases
            vector_db_evidence = await self._query_all_vector_databases(query, research_plan)
            if vector_db_evidence:
                evidence_items.extend(vector_db_evidence)
                self.logger.info(f"📚 Vector database search: {len(vector_db_evidence)} evidence items")
            
            # Step 2: Execute traditional literature workflows for additional coverage
            biorxiv_evidence = await self._execute_literature_workflow(query, research_plan, iteration)
            if biorxiv_evidence:
                evidence_items.extend(biorxiv_evidence)
                self.logger.info(f"📄 BioRxiv/MedRxiv workflow: {len(biorxiv_evidence)} evidence items")
            
            # Step 3: Execute full-text workflow for DOIs found
            fulltext_evidence = await self._execute_fulltext_workflow(query, research_plan, iteration)
            if fulltext_evidence:
                evidence_items.extend(fulltext_evidence)
                self.logger.info(f"📖 Full-text workflow: {len(fulltext_evidence)} evidence items")
            
            # Step 4: Remove duplicates based on content similarity
            deduplicated_evidence = self._deduplicate_evidence(evidence_items)
            
            self.logger.info(f"🔍 Fallback literature search completed:")
            self.logger.info(f"   - Total evidence items: {len(evidence_items)}")
            self.logger.info(f"   - After deduplication: {len(deduplicated_evidence)}")
            
            return deduplicated_evidence
            
        except Exception as e:
            self.logger.error(f"Fallback literature search failed: {e}")
            return []
    
    def _deduplicate_evidence(self, evidence_items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Remove duplicate evidence items based on content similarity.
        
        Args:
            evidence_items: List of evidence items
            
        Returns:
            Deduplicated list of evidence items
        """
        try:
            if not evidence_items:
                return []
            
            deduplicated = []
            seen_contents = set()
            
            for evidence in evidence_items:
                content = evidence.get("content", "")
                if not content:
                    continue
                
                # Create a simple hash of the content for deduplication
                content_hash = hash(content[:200])  # Use first 200 characters
                
                if content_hash not in seen_contents:
                    seen_contents.add(content_hash)
                    deduplicated.append(evidence)
                else:
                    # Keep the one with higher relevance score
                    existing_idx = next(i for i, e in enumerate(deduplicated) 
                                      if hash(e.get("content", "")[:200]) == content_hash)
                    
                    if evidence.get("relevance_score", 0) > deduplicated[existing_idx].get("relevance_score", 0):
                        deduplicated[existing_idx] = evidence
            
            return deduplicated
            
        except Exception as e:
            self.logger.warning(f"Evidence deduplication failed: {e}")
            return evidence_items
    
    def _has_sufficient_evidence(self, iteration_result: Dict[str, Any]) -> bool:
        """
        Check if the current iteration has gathered sufficient evidence to stop research.
        
        Args:
            iteration_result: Result from a single research iteration
            
        Returns:
            True if sufficient evidence has been gathered, False otherwise
        """
        try:
            # Check if we have any evidence at all
            evidence_items = iteration_result.get("evidence_retrieved", [])
            if not evidence_items:
                return False
            
            # Check minimum evidence threshold
            min_evidence_threshold = 3
            if len(evidence_items) < min_evidence_threshold:
                return False
            
            # Check if we have high-quality evidence (relevance score > 0.7)
            high_quality_evidence = [
                item for item in evidence_items 
                if item.get("relevance_score", 0) > 0.7
            ]
            
            if len(high_quality_evidence) >= 2:
                self.logger.info(f"Sufficient high-quality evidence found: {len(high_quality_evidence)} items")
                return True
            
            # Check if we have enough total evidence with decent quality
            decent_quality_evidence = [
                item for item in evidence_items 
                if item.get("relevance_score", 0) > 0.5
            ]
            
            if len(decent_quality_evidence) >= 5:
                self.logger.info(f"Sufficient decent-quality evidence found: {len(decent_quality_evidence)} items")
                return True
            
            # Check if we've reached maximum iterations (fallback)
            max_iterations = 3
            if self.research_iterations >= max_iterations:
                self.logger.info(f"Maximum iterations reached: {self.research_iterations}")
                return True
            
            return False
            
        except Exception as e:
            self.logger.warning(f"Error checking evidence sufficiency: {e}")
            return False
    
    async def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process the research request and execute topic-specific research.
        
        Args:
            input_data: Dictionary containing research topic, context, and tools
            
        Returns:
            Dictionary containing research findings and evidence
        """
        try:
            self.logger.info("Starting research execution with REAL tools")
            
            # Extract input data
            topic = input_data.get("topic", {})
            research_context = input_data.get("research_context", {})
            tools = input_data.get("tools", {})
            
            # Init tracing
            self._init_trace_session(topic)
            self._trace_write("process_start", {"topic": topic, "has_tools": bool(tools)})

            if not topic:
                raise ValueError("Research topic is required")
            
            # Store research context and tools
            self.research_topic = topic
            self.research_context = research_context
            
            # Store tools for real research execution
            if tools:
                self.rag_tool = tools.get("rag")  # This is now OptimizedRAGRunner
                self.websearch_tool = tools.get("websearch")  # None - handled by OptimizedRAGRunner
                self.retrieval_grader = tools.get("retrieval_grader")  # None - handled by OptimizedRAGRunner
                
                self.logger.info(f"Tools received: RAG={self.rag_tool is not None}, "
                               f"WebSearch={self.websearch_tool is not None}, "
                               f"Grader={self.retrieval_grader is not None}")
                
                # Check if we have OptimizedRAGRunner
                if self.rag_tool and hasattr(self.rag_tool, 'process_query'):
                    self.logger.info("✅ OptimizedRAGRunner detected - using comprehensive research pipeline")
                else:
                    self.logger.warning("⚠️ RAG tool is not OptimizedRAGRunner - research capabilities may be limited")
            else:
                raise ValueError("Research tools are required for real research execution")
            
            # Initialize data availability check
            await self._initialize_data_availability(research_context)
            
            # Initialize comprehensive data sources only if the tool supports it
            if hasattr(self.rag_tool, 'initialize') and callable(getattr(self.rag_tool, 'initialize', None)):
                try:
                    await self._initialize_comprehensive_data_sources(research_context)
                    self.logger.info("✅ OptimizedRAGRunner initialized successfully")
                except Exception as e:
                    self.logger.warning(f"Comprehensive data source initialization failed: {e}")
                    self.logger.warning("Will use fallback individual tools")
            else:
                self.logger.info("Skipping comprehensive tool initialization (adapter mode)")
            
            # Step 1: Plan research approach
            research_plan = self._create_research_plan(topic, research_context)
            
            # Step 2: Execute research iterations with REAL tools
            research_results = await self._execute_research_iterations(research_plan)
            
            # Step 3: Generate findings from REAL evidence
            findings = self._generate_research_findings(research_results)
            
            # Step 4: Grounding assessment disabled
            grounding_analysis = {
                "grounded_flag": False,
                "grounding_score": 0.0,
                "grounding_rationale": "Aggregate grounding and novelty will be assessed by supervisor across sub-agent findings.",
                "evidence_strength": "pending_supervisor_assessment",
                "gaps_in_evidence": ["Supervisor to evaluate evidence sufficiency and gaps"],
            }
            
            # Step 5: Compress research using LLM-based compression (Deep Research style)
            compressed_research, raw_notes = await self._compress_research()
            self._trace_write("compression_done", {"compressed_len": len(compressed_research or ""), "notes_items": len(raw_notes or [])})
            
            # Step 6: Create research sub-agent state
            sub_agent_state = ResearchSubAgentState(
                topic=topic,
                research_context=research_context,
                queries_executed=self.queries_executed,
                evidence_retrieved=self.evidence_retrieved,
                research_iterations=self.research_iterations,
                findings=findings,
                grounding_analysis=grounding_analysis,
                evidence_ids=self.evidence_ids,
                relevance_scores=self.relevance_scores,
                grounding_scores=self.grounding_scores
            )
            
            self.logger.info("Research execution completed successfully with REAL tools")
            
            result = {
                "status": "success",
                "compressed_research": compressed_research,
                "raw_notes": raw_notes,
                "findings": findings,
                "evidence_store": self.evidence_retrieved,
                "grounding_analysis": grounding_analysis,
                "sub_agent_state": sub_agent_state,
                "tool_usage_summary": {
                    "rag_tool_used": hasattr(self, 'rag_tool') and self.rag_tool is not None,
                    "websearch_tool_used": hasattr(self, 'websearch_tool') and self.websearch_tool is not None,
                    "total_evidence_collected": len(self.evidence_retrieved),
                    "evidence_sources": list(set([e.get("source_type", "unknown") for e in self.evidence_retrieved]))
                }
            }
            self._trace_write("process_end", {"status": result["status"], "evidence_count": len(self.evidence_retrieved)})
            return result
            
        except Exception as e:
            self.logger.error(f"Research execution failed: {e}")
            self._trace_write("error", {"where": "process", "error": str(e)})
            raise
    
    def _create_research_plan(self, topic: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Create a research plan for the given topic.
        
        Args:
            topic: Research topic definition
            context: Research context including Brief-1 and Brief-2
            
        Returns:
            Research plan dictionary
        """
        try:
            topic_name = topic.get("topic_name", "Unknown Topic")
            topic_description = topic.get("topic_description", "")
            research_questions = topic.get("research_questions", [])
            
            # Create research queries based on topic and context (refined, topic-bound)
            queries: List[str] = []

            # Extract acceptance criteria and topic keywords from Brief-2
            acceptance_criteria = ""
            brief_1 = context.get("brief_1", {}) if isinstance(context, dict) else {}
            brief_2_raw = context.get("brief_2") if isinstance(context, dict) else None
            
            # Handle brief_1 and brief_2 as either dict or string
            if isinstance(brief_1, str):
                brief_1_text = brief_1
                brief_1 = {"research_brief": brief_1_text}
            elif isinstance(brief_1, dict):
                brief_1_text = brief_1.get("research_brief", "")
            else:
                brief_1_text = ""
                brief_1 = {}
                
            brief_2_text = brief_2_raw if isinstance(brief_2_raw, str) else ""
            if isinstance(brief_2_raw, dict):
                brief_2_text = brief_2_raw.get("research_brief", "") or str(brief_2_raw)
                
            if isinstance(context, dict):
                rc = context.get("acceptance_criteria") or context.get("criteria")
                if isinstance(rc, str):
                    acceptance_criteria = rc[:240]

            # Heuristic: extract top keywords from Brief-2 text (comma/space split)
            topic_keywords: List[str] = []
            try:
                for token in re.split(r"[\s,;:/]+", brief_2_text.lower())[:30]:
                    if token and token.isalpha() and len(token) > 2:
                        if token not in topic_keywords:
                            topic_keywords.append(token)
                topic_keywords = topic_keywords[:8]
            except Exception:
                topic_keywords = []

            # Build primary query strictly tied to topic_name and acceptance criteria
            base_query = f"{topic_name}." if topic_name else ""
            if acceptance_criteria:
                base_query = f"{base_query} Acceptance: {acceptance_criteria}."
            if topic_keywords:
                base_query = f"{base_query} Keywords: {' '.join(topic_keywords)}."
            if brief_1_text:
                base_query = f"{base_query} Context: {brief_1_text[:200]}..."
            if base_query:
                queries.append(base_query)

            # Augment with question-based variants plus negatives to avoid prior urls
            negatives = []
            try:
                # Include cross-subagent exclusions if provided by supervisor
                excluded_urls_ctx = []
                if isinstance(context, dict):
                    excluded_urls_ctx = context.get("excluded_urls", []) or []
                seen_urls = {e.get('metadata', {}).get('url') for e in self.evidence_retrieved if isinstance(e, dict)}
                seen_urls.update({u for u in excluded_urls_ctx if isinstance(u, str)})
                negatives = [f"-url:{u}" for u in list(seen_urls)[:5] if u]
            except Exception:
                negatives = []

            for question in research_questions or [f"What are the key aspects of {topic_name}?"]:
                q = f"{topic_name}: {question}"
                if acceptance_criteria:
                    q = f"{q} Acceptance: {acceptance_criteria}"
                if topic_keywords:
                    q = f"{q} Keywords: {' '.join(topic_keywords)}"
                if negatives:
                    q = f"{q} {' '.join(negatives)}"
                queries.append(q)
            
            plan = {
                "topic_name": topic_name,
                "topic_description": topic_description,
                "research_queries": queries,
                "expected_outcomes": topic.get("expected_outcomes", []),
                "priority": topic.get("priority", 3),
                "estimated_complexity": topic.get("estimated_complexity", "medium")
            }
            
            return plan
            
        except Exception as e:
            self.logger.warning(f"Failed to create research plan: {e}")
            return {
                "topic_name": "Unknown",
                "research_queries": ["General research on the topic"],
                "expected_outcomes": ["Understanding of the topic"],
                "priority": 3,
                "estimated_complexity": "medium"
            }
    
    async def _execute_research_iterations(self, research_plan: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Execute research iterations to gather evidence and insights.
        
        Args:
            research_plan: Research plan for the topic
            
        Returns:
            List of research results from each iteration
        """
        try:
            self.logger.info(f"Executing research iterations for: {research_plan['topic_name']}")
            
            research_results = []
            max_iterations = 3  # Limit research iterations
            
            for iteration in range(max_iterations):
                try:
                    self.logger.info(f"Research iteration {iteration + 1}")
                    
                    # Execute research for this iteration
                    iteration_result = await self._execute_single_iteration(
                        research_plan, iteration
                    )
                    
                    research_results.append(iteration_result)
                    self.research_iterations += 1
                    
                    # Check if we have sufficient evidence
                    if self._has_sufficient_evidence(iteration_result):
                        self.logger.info("Sufficient evidence gathered, stopping iterations")
                        break
                    
                except Exception as e:
                    self.logger.warning(f"Research iteration {iteration + 1} failed: {e}")
                    break
            
            return research_results
            
        except Exception as e:
            self.logger.error(f"Failed to execute research iterations: {e}")
            return []
    
    async def _execute_single_iteration(self, research_plan: Dict[str, Any], 
                                       iteration: int) -> Dict[str, Any]:
        """
        Execute a single research iteration using REAL tools.
        
        Args:
            research_plan: Research plan for the topic
            iteration: Current iteration number
            
        Returns:
            Results from this iteration with REAL evidence
        """
        try:
            self.logger.info(f"Executing research iteration {iteration + 1} with REAL tools")
            
            # Get research queries for this iteration, with paraphrases to widen breadth
            research_queries = research_plan.get("research_queries", [])
            if iteration == 0 and research_queries:
                seed = research_queries[0]
                # Add two paraphrases for wider recall
                research_queries = [
                    seed,
                    f"{seed} systematic review clinical trials",
                    f"{seed} biomarkers cohort study meta-analysis",
                ] + research_queries[1:]
            if iteration < len(research_queries):
                query = research_queries[iteration]
            else:
                query = f"Research on {research_plan['topic_name']} - iteration {iteration + 1}"
            
            self.queries_executed.append(query)
            
            # Execute REAL research using available tools or fall back to LLM-only synthesis
            try:
                real_evidence = await self._execute_real_research(query, research_plan, iteration)
            except Exception as e:
                self.logger.warning(f"Tool-based research unavailable, switching to LLM-only synthesis: {e}")
                # Use prompts from core.prompts instead of hardcoded strings
                try:
                    topic_name = research_plan.get("topic_name", "Unknown Topic")
                    topic_description = research_plan.get("topic_description", "")
                    research_questions = research_plan.get("research_questions", [])

                    # Build compact research context text (Brief-1/Brief-2)
                    context_text = ""
                    if isinstance(self.research_context, dict):
                        b1 = self.research_context.get("brief_1", {})
                        b2 = self.research_context.get("brief_2", {})
                        # Normalize to strings
                        if isinstance(b1, dict):
                            b1_text = str(b1.get("research_brief", "") or b1.get("brief_1", ""))
                        else:
                            b1_text = str(b1)
                        if isinstance(b2, dict):
                            b2_text = str(b2.get("analysis_summary", ""))
                        else:
                            b2_text = str(b2)
                        context_text = f"Brief-1: {b1_text[:800]}\nBrief-2: {b2_text[:800]}"

                    human_content = research_execution_prompt.format(
                        topic_name=topic_name,
                        topic_description=topic_description,
                        research_questions=str(research_questions),
                        research_context=context_text,
                    )
                    plan_msg = [
                        SystemMessage(content=research_sub_agent_system_prompt),
                        HumanMessage(content=human_content),
                    ]
                    llm_summary = await self.model.ainvoke(plan_msg)
                    real_evidence = [{
                        "title": "LLM Research Plan",
                        "content": str(getattr(llm_summary, 'content', '')),
                        "source_type": "llm_only",
                        "metadata": {"query": query},
                    }]
                except Exception as inner_e:
                    self.logger.warning(f"LLM-only synthesis using prompts failed: {inner_e}")
                    real_evidence = []
            
            # Store real evidence with scoring
            for evidence in real_evidence:
                evidence_id = str(uuid.uuid4())
                evidence["evidence_id"] = evidence_id
                # Ensure required fields for downstream validation
                try:
                    meta = evidence.get("metadata", {}) if isinstance(evidence.get("metadata"), dict) else {}
                    url = meta.get("url") or evidence.get("url") or ""
                    doi = meta.get("doi") or evidence.get("doi") or ""
                    # Set source_citation preferring DOI then URL
                    evidence["source_citation"] = doi or url or ""
                    # Guarantee non-empty title/content
                    title = evidence.get("title")
                    content = evidence.get("content")
                    if not isinstance(title, str) or not title.strip():
                        # Fallback to trimmed content
                        trimmed = (content or "").strip()
                        evidence["title"] = (trimmed[:80] + "...") if len(trimmed) > 80 else (trimmed or "unknown")
                    if not isinstance(content, str) or len(content.strip()) < 120:
                        # Skip overly short snippets to avoid validation warnings
                        continue
                except Exception:
                    pass
                self.evidence_ids.append(evidence_id)
                self.evidence_retrieved.append(evidence)
                
                # Assign scores from available signals; fallback to LLM grader, then heuristic
                rel = None
                grd = None
                try:
                    # Prefer runner scores if present
                    rel = evidence.get("relevance_score") or evidence.get("final_similarity_score") or evidence.get("re_rank_score") or evidence.get("similarity_score")
                    rel = self._safe_normalize_score(rel, 0.5)
                except Exception:
                    rel = 0.5
                try:
                    # Optionally grade with LLM for grounding/relevance
                    graded = await self._grade_evidence_llm(
                        topic_name=research_plan.get("topic_name", "Unknown Topic"),
                        query=query,
                        content=str(evidence.get("content", ""))
                    )
                    # Blend: take LLM grounding; average relevance with runner score
                    grd = graded.get("grounding_score", 0.0)
                    llm_rel = graded.get("relevance_score", 0.5)
                    rel = (rel + llm_rel) / 2.0 if isinstance(rel, float) else llm_rel
                except Exception:
                    grd = 0.0 if grd is None else grd
                if grd is None:
                    grd = 0.0
                evidence["relevance_score"] = rel
                evidence["grounding_score"] = grd
                self.relevance_scores.append(rel)
            
            # Per-topic deduplication and diversity: drop duplicates and downweight repetitive sources
            try:
                # Dedup by URL or title
                seen: set = set()
                deduped: List[Dict[str, Any]] = []
                for ev in real_evidence:
                    url = (ev.get('metadata', {}) or {}).get('url')
                    key = url or ev.get('title')
                    if key and key not in seen:
                        seen.add(key)
                        deduped.append(ev)
                # Optional: simple diversity by source_type order and retrieval grading
                source_buckets: Dict[str, List[Dict[str, Any]]] = {}
                for ev in deduped:
                    st = ev.get('source_type', 'unknown')
                    source_buckets.setdefault(st, []).append(ev)
                # Interleave different sources
                interleaved: List[Dict[str, Any]] = []
                while any(source_buckets.values()):
                    for st in list(source_buckets.keys()):
                        bucket = source_buckets.get(st, [])
                        if bucket:
                            interleaved.append(bucket.pop(0))
                # If retrieval grader is available, filter low-relevance overlaps
                graded_evidence: List[Dict[str, Any]] = []
                if hasattr(self, 'retrieval_grader') and self.retrieval_grader is not None:
                    for ev in interleaved:
                        try:
                            grade = await self.retrieval_grader.execute({
                                "content": ev.get("content", ""),
                                "query": query,
                                "context": {"topic": research_plan.get("topic_name", "")},
                                "grading_type": "comprehensive",
                            })
                            score = ((grade or {}).get("grading_result", {}) or {}).get("overall_score", 0.0)
                            if score >= 0.65:
                                ev["relevance_score"] = max(ev.get("relevance_score", 0.0), score)
                                graded_evidence.append(ev)
                        except Exception:
                            graded_evidence.append(ev)
                    real_evidence = graded_evidence
                else:
                    real_evidence = interleaved
            except Exception:
                pass

            iteration_result = {
                "iteration": iteration + 1,
                "queries_executed": [query],
                "evidence_retrieved": real_evidence,
                "evidence_count": len(real_evidence),
                "average_relevance": sum(self.relevance_scores[-len(real_evidence):]) / len(real_evidence) if real_evidence else 0.0,
                "tool_usage": {
                    "rag_tool_used": hasattr(self, 'rag_tool'),
                    "websearch_tool_used": hasattr(self, 'websearch_tool'),
                    "evidence_sources": [e.get("source_type", "unknown") for e in real_evidence]
                }
            }
            
            return iteration_result
            
        except Exception as e:
            self.logger.error(f"Research iteration {iteration + 1} failed: {e}")
            return {
                "iteration": iteration + 1,
                "queries_executed": [f"Failed query for iteration {iteration + 1}"],
                "evidence_retrieved": [],
                "evidence_count": 0,
                "error": str(e)
            }

    def _generate_research_findings(self, research_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Generate structured findings from accumulated REAL evidence and research results.
        
        The function synthesizes high-level insights (type="insight") and evidence summaries
        (type="evidence_summary") suitable for downstream reporting and compression.
        """
        try:
            findings: List[Dict[str, Any]] = []

            # Aggregate evidence across iterations
            total_evidence = len(self.evidence_retrieved)
            avg_relevance = (
                sum(self.relevance_scores) / len(self.relevance_scores)
                if self.relevance_scores else 0.0
            )
            avg_grounding = (
                sum(self.grounding_scores) / len(self.grounding_scores)
                if self.grounding_scores else 0.0
            )

            # Top sources breakdown
            source_counts: Dict[str, int] = {}
            for ev in self.evidence_retrieved:
                source = ev.get("source_type", "unknown")
                source_counts[source] = source_counts.get(source, 0) + 1

            top_sources = sorted(source_counts.items(), key=lambda x: x[1], reverse=True)[:5]

            # Create an evidence summary finding
            findings.append({
                "type": "evidence_summary",
                "title": "Evidence Overview",
                "description": (
                    f"Collected {total_evidence} evidence items across {self.research_iterations} iterations. "
                    f"Average relevance={avg_relevance:.2f}, average grounding={avg_grounding:.2f}."
                ),
                "evidence_count": total_evidence,
                "top_sources": [{"source": s, "count": c} for s, c in top_sources]
            })

            # Derive simple insights from evidence content and metadata
            # Heuristic: high relevance and high grounding -> key insight
            high_value_evidence = [
                ev for ev in self.evidence_retrieved
                if ev.get("relevance_score", 0.0) >= 0.75 and ev.get("grounding_score", 0.0) >= 0.8
            ][:5]

            for ev in high_value_evidence:
                findings.append({
                    "type": "insight",
                    "title": ev.get("title", "Key Evidence Insight"),
                    "description": ev.get("content", "")[:500],
                    "confidence": min(1.0, 0.5 + 0.5 * ev.get("relevance_score", 0.0)),
                    "evidence_count": 1,
                    "provenance": ev.get("provenance", {}),
                })

            # If no high value evidence, still generate at least one generic insight
            if not high_value_evidence and total_evidence > 0:
                findings.append({
                    "type": "insight",
                    "title": "General Finding",
                    "description": "Relevant evidence has been collected, but further synthesis is required to extract high-confidence insights.",
                    "confidence": 0.5,
                    "evidence_count": total_evidence,
                })

            return findings
        except Exception as e:
            self.logger.warning(f"Failed to generate research findings: {e}")
            return []

    

    def _create_compressed_research_summary(
        self,
        topic: Dict[str, Any],
        findings: List[Dict[str, Any]],
        grounding_analysis: Dict[str, Any],
        research_results: List[Dict[str, Any]],
    ) -> str:
        """
        Create a concise, structured compressed research summary string.
        Includes Brief-1/Brief-2 context (TriAgent-specific) when available.
        """
        try:
            topic_name = (
                topic.get("topic_name")
                or topic.get("name")
                or "Unknown Topic"
            )

            # Evidence stats
            total_evidence = len(self.evidence_retrieved)
            iterations = self.research_iterations
            avg_relevance = (
                sum(self.relevance_scores) / len(self.relevance_scores)
                if self.relevance_scores else 0.0
            )
            avg_grounding = (
                sum(self.grounding_scores) / len(self.grounding_scores)
                if self.grounding_scores else 0.0
            )

            # Brief context (TriAgent-specific)
            brief_1_text = ""
            brief_2_summary = ""
            if isinstance(self.research_context, dict):
                b1 = self.research_context.get("brief_1", {})
                b2 = self.research_context.get("brief_2", {})
                brief_1_text = b1.get("research_brief", "")
                brief_2_summary = b2.get("analysis_summary", "")

            # Top 3 insights
            insights = [f for f in findings if f.get("type") == "insight"][:3]
            insights_lines = [
                f"- {ins.get('title', 'Insight')}: {ins.get('description','')[:200]}"
                for ins in insights
            ] or ["- No high-confidence insights extracted"]

            grounding_line = (
                f"Grounded={grounding_analysis.get('grounded_flag', False)} "
                f"(score={grounding_analysis.get('grounding_score', 0.0):.2f})"
            )

            summary_lines = [
                f"Topic: {topic_name}",
                f"Brief-1 context: {brief_1_text[:240]}" if brief_1_text else "",
                f"Brief-2 summary: {brief_2_summary[:240]}" if brief_2_summary else "",
                f"Iterations: {iterations} | Evidence items: {total_evidence}",
                f"Avg relevance: {avg_relevance:.2f} | Avg grounding: {avg_grounding:.2f}",
                grounding_line,
                "Key Insights:",
                *insights_lines,
            ]

            # Remove empty lines and join
            return "\n".join([ln for ln in summary_lines if ln])
        except Exception as e:
            self.logger.warning(f"Failed to create compressed research summary: {e}")
            return f"Compressed summary unavailable due to error: {e}"

    def _generate_raw_notes(self, research_results: List[Dict[str, Any]], findings: List[Dict[str, Any]]) -> List[str]:
        """Generate raw notes by concatenating tool outputs and iteration highlights."""
        try:
            notes: List[str] = []
            for result in research_results:
                it = result.get("iteration", "?")
                q = ", ".join(result.get("queries_executed", []))
                cnt = result.get("evidence_count", 0)
                notes.append(f"Iteration {it}: queries=[{q}] evidence_count={cnt}")

            # Append brief insight titles
            for ins in [f for f in findings if f.get("type") == "insight"][:5]:
                notes.append(f"Insight: {ins.get('title','(untitled)')}")

            return notes
        except Exception as e:
            self.logger.warning(f"Failed to generate raw notes: {e}")
            return []

    async def _compress_research(self) -> (str, List[str]):
        """Compress and synthesize research messages using compression prompts.

        Builds a message list from stored conversation-like artifacts and invokes the
        configured model to produce a cleaned, comprehensive report and raw notes.
        """
        try:
            # Build a synthetic conversation history from executed iterations and evidence
            researcher_messages: List[Any] = []

            # Include brief context as a starting HumanMessage for better conditioning
            if isinstance(self.research_context, dict):
                b1 = self.research_context.get("brief_1", {})
                b2 = self.research_context.get("brief_2", {})
                # Normalize to strings safely
                b1_text = ""
                if isinstance(b1, str):
                    b1_text = b1
                elif isinstance(b1, dict):
                    b1_text = str(b1.get("research_brief", "")) or str(b1.get("brief_1", ""))
                else:
                    b1_text = str(b1)

                b2_text = ""
                if isinstance(b2, str):
                    b2_text = b2
                elif isinstance(b2, dict):
                    b2_text = str(b2.get("analysis_summary", ""))
                else:
                    b2_text = str(b2)

                context_text = (
                    f"Brief-1: {b1_text[:800]}\n"
                    f"Brief-2: {b2_text[:800]}\n"
                )
                researcher_messages.append(HumanMessage(content=context_text))

            # Add a compact log of queries/evidence as plain text (no ToolMessages)
            if self.evidence_retrieved:
                evidence_text_lines: List[str] = ["Evidence log:"]
                for ev in self.evidence_retrieved[:50]:  # stricter cap
                    title = str(ev.get("title", "Evidence"))
                    meta = ev.get("metadata", {}) if isinstance(ev.get("metadata", {}), dict) else {}
                    url = meta.get("url")
                    doi = meta.get("doi")
                    content = str(ev.get("content", ""))[:600]
                    source_line = f"URL={url}" if url else (f"DOI={doi}" if doi else "")
                    evidence_text_lines.append(f"- {title} | {source_line}\n{content}")
                researcher_messages.append(HumanMessage(content="\n".join(evidence_text_lines)))

            # Add a final instruction to switch to compression mode
            researcher_messages.append(HumanMessage(content=compress_research_simple_human_message))

            # Compose full messages with system compression prompt
            system_content = compress_research_system_prompt.format(date=get_today_str())
            messages = [SystemMessage(content=system_content)] + researcher_messages

            # Minimal compression guards: trim message count and content
            try:
                max_msgs = 40
                if len(messages) > max_msgs:
                    messages = messages[:1] + messages[-(max_msgs - 1):]
            except Exception:
                pass

            # Execute compression using the configured research model (no separate auth path)
            # Reuse self.model which is initialized from cfg.research_model
            response = await self.model.ainvoke(messages)
            compressed_text = str(response.content) if response else "Compression unavailable (no model)."

            # Derive raw notes by concatenating text contents
            raw_notes = []
            for msg in researcher_messages:
                if isinstance(msg, (AIMessage, HumanMessage)):
                    raw_notes.append(str(msg.content))

            if not raw_notes:
                # Fallback to previous raw notes generator
                raw_notes = self._generate_raw_notes([], [])

            return compressed_text, ["\n".join(raw_notes)]
        except Exception as e:
            self.logger.warning(f"Compression failed: {e}")
            return (
                "Error synthesizing research report: compression step failed",
                self._generate_raw_notes([], []),
            )
    
    async def _execute_real_research(self, query: str, research_plan: Dict[str, Any], iteration: int) -> List[Dict[str, Any]]:
        """
        Execute REAL research using OptimizedRAGRunner:
        1. Use OptimizedRAGRunner to process query through complete pipeline
        2. This automatically checks for existing scraped files and uses them
        3. Performs web search + vector database search + full-text article fetching
        4. Returns comprehensive results from all sources
        
        Args:
            query: Research query to execute
            research_plan: Research plan for context
            iteration: Current iteration number
            
        Returns:
            List of real evidence items from OptimizedRAGRunner
        """
        try:
            real_evidence = []
            topic_name = research_plan.get("topic_name", "Unknown Topic")
            
            # Prefer subprocess runner to isolate event loop and signals
            self.logger.info(f"🔍 Executing research via rag_tool_runner subprocess for: {query[:100]}...")
            try:
                self._trace_write("rag_query_start", {"query": query[:300], "iteration": iteration + 1, "mode": "subprocess"})
            except Exception:
                pass
            rag_result = await self._run_rag_subprocess(query)
            try:
                # For runner, we mainly have per_source_results
                per_source = (rag_result or {}).get("per_source_results", {})
                total = sum(len(v or []) for v in per_source.values()) if isinstance(per_source, dict) else 0
                self._trace_write("rag_query_response", {"per_source_total": total})
            except Exception:
                pass
            if not rag_result:
                self.logger.warning("RAG subprocess returned no result")
                return []
            # Gather items from all sources
            aggregated: List[Dict[str, Any]] = []
            per_source = rag_result.get("per_source_results", {}) if isinstance(rag_result, dict) else {}
            for src, items in (per_source or {}).items():
                if not isinstance(items, list):
                    continue
                for result in items:
                    aggregated.append({
                        "title": result.get("title", "Research Result"),
                        "content": result.get("content", result.get("text", "")),
                        "source_type": src,
                        "tool_used": "rag_tool_runner",
                        "relevance_score": result.get("re_rank_score", result.get("similarity_score", 0.0)),
                        "grounding_score": 0.0,
                        "provenance": {
                            "source": result.get("source", src),
                            "iteration": iteration + 1,
                            "query": query,
                            "vector_db": result.get("vector_db", "unknown")
                        },
                        "metadata": {
                            "topic": research_plan.get("topic_name", "Unknown Topic"),
                            "iteration": iteration + 1,
                            "doi": result.get("doi", result.get("metadata", {}).get("doi", "")),
                            "authors": result.get("authors", result.get("metadata", {}).get("authors", [])),
                            "date": result.get("date", result.get("metadata", {}).get("date", "")),
                            "is_full_document": result.get("is_full_document", False),
                            "retrieval_type": result.get("retrieval_type", result.get("type", "chunk")),
                            "url": result.get("url", result.get("metadata", {}).get("url", ""))
                        }
                    })
            if not aggregated:
                self.logger.info("No evidence aggregated from subprocess retrieval")
                return []
            
            self.logger.info(f"✅ RAG research completed: {len(aggregated)} evidence items (subprocess)")
            return aggregated
            
        except Exception as e:
            self.logger.error(f"Real research execution failed: {e}")
            return await self._execute_fallback_research(query, research_plan, iteration)
    
    async def _execute_fallback_research(self, query: str, research_plan: Dict[str, Any], iteration: int) -> List[Dict[str, Any]]:
        try:
            self.logger.info("🔄 Fallback disabled; using only RAG adapter")
            return []
        except Exception:
            return []
    
    async def _execute_websearch_workflow(self, query: str, research_plan: Dict[str, Any], 
                                        iteration: int) -> List[Dict[str, Any]]:
        """
        Execute WebSearch workflow:
        WebSearch → RAG Tool chunking/indexing → Vector DB → Re-ranking → Retrieval Grader
        
        Args:
            query: Research query
            research_plan: Research plan context
            iteration: Current iteration
            
        Returns:
            List of evidence items from WebSearch workflow
        """
        try:
            if not hasattr(self, 'websearch_tool') or not self.websearch_tool:
                self.logger.warning("WebSearch tool not available")
                return []
            
            self.logger.info(f"Executing WebSearch workflow for query: {query[:100]}...")
            
            # Step 1: Execute WebSearch
            websearch_result = await self.websearch_tool.execute({
                "query": query,
                "topic": research_plan.get("topic_name", "Unknown"),
                "context": {
                    "research_questions": research_plan.get("research_questions", []),
                    "expected_outcomes": research_plan.get("expected_outcomes", []),
                    "iteration": iteration + 1
                }
            })
            
            if not websearch_result or websearch_result.get("status") != "success":
                self.logger.warning("WebSearch execution failed")
                return []
            
            # Step 2: Send WebSearch results to RAG Tool for chunking and indexing
            websearch_content = websearch_result.get("results", [])
            if not websearch_content:
                self.logger.info("No WebSearch content to process")
                return []
            
            # Convert WebSearch results to documents for RAG processing
            documents = []
            for result in websearch_content:
                doc = {
                    "title": result.get("title", "WebSearch Result"),
                    "content": result.get("content", result.get("snippet", "")),
                    "url": result.get("url", ""),
                    "source": "websearch",
                    "timestamp": datetime.now().isoformat(),
                    "query": query
                }
                documents.append(doc)
            
            # Step 3: Use RAG Tool to chunk and index WebSearch results
            if hasattr(self, 'rag_tool') and self.rag_tool:
                # Chunk the documents
                chunk_result = await self.rag_tool.execute({
                    "operation": "chunk",
                    "documents": documents,
                    "context": {"source": "websearch", "query": query}
                })
                
                if chunk_result and chunk_result.get("status") == "success":
                    # Index the chunks into WebSearch vector database
                    index_result = await self.rag_tool.execute({
                        "operation": "index",
                        "chunked_documents": chunk_result.get("result", {}).get("chunks", []),
                        "vector_db_name": "websearch_vector_db",
                        "context": {"source": "websearch", "query": query}
                    })
                    
                    if index_result and index_result.get("status") == "success":
                        # Step 4: Search the WebSearch vector database
                        search_result = await self.rag_tool.execute({
                            "operation": "search",
                            "query": query,
                            "vector_db_name": "websearch_vector_db",
                            "max_results": 10,
                            "context": {"source": "websearch", "query": query}
                        })
                        
                        if search_result and search_result.get("status") == "success":
                            # Step 5: Apply re-ranking to improve recall
                            ranked_results = await self._apply_reranking(
                                search_result.get("result", {}).get("documents", []),
                                query,
                                research_plan
                            )
                            
                            # Convert to evidence format
                            evidence_items = []
                            for result in ranked_results:
                                evidence = {
                                    "title": result.get("title", "WebSearch Evidence"),
                                    "content": result.get("content", ""),
                                    "source_type": "websearch_vector_db",
                                    "tool_used": "WebSearch + RAG Tool",
                                    "relevance_score": result.get("similarity_score", 0.0),
                                    "grounding_score": 0.8,  # WebSearch results are generally well-grounded
                                    "provenance": {
                                        "source": "websearch_vector_db",
                                        "iteration": iteration + 1,
                                        "query": query,
                                        "workflow": "WebSearch → RAG → Vector DB → Re-ranking"
                                    },
                                    "metadata": {
                                        "url": result.get("url", ""),
                                        "source": "websearch",
                                        "chunk_id": result.get("chunk_id", ""),
                                        "vector_db": "websearch_vector_db"
                                    }
                                }
                                evidence_items.append(evidence)
                            
                            self.logger.info(f"WebSearch workflow completed: {len(evidence_items)} evidence items")
                            return evidence_items
            
            # If RAG processing fails, raise an error instead of fallback
            self.logger.error("RAG processing failed for WebSearch workflow")
            raise RuntimeError("WebSearch RAG processing failed")
            
        except Exception as e:
            self.logger.error(f"WebSearch workflow failed: {e}")
            return []
    
    async def _execute_literature_workflow(self, query: str, research_plan: Dict[str, Any], 
                                         iteration: int) -> List[Dict[str, Any]]:
        """
        Execute BioRxiv/MedRxiv literature workflow:
        Scraped JSON → RAG Tool chunking/indexing → Vector DB → DOI extraction
        
        Args:
            query: Research query
            research_plan: Research plan context
            iteration: Current iteration
            
        Returns:
            List of evidence items from literature workflow
        """
        try:
            if not hasattr(self, 'rag_tool') or not self.rag_tool:
                self.logger.warning("RAG tool not available for literature workflow")
                return []
            
            self.logger.info(f"Executing literature workflow for query: {query[:100]}...")
            
            # Step 1: Search existing BioRxiv/MedRxiv vector databases
            biorxiv_results = await self.rag_tool.execute({
                "operation": "search",
                "query": query,
                "vector_db_name": "biorxiv_vector_db",
                "max_results": 10,
                "context": {"source": "biorxiv", "query": query}
            })
            
            medrxiv_results = await self.rag_tool.execute({
                "operation": "search",
                "query": query,
                "vector_db_name": "medrxiv_vector_db",
                "max_results": 10,
                "context": {"source": "medrxiv", "query": query}
            })
            
            evidence_items = []
            
            # Process BioRxiv results
            if biorxiv_results and biorxiv_results.get("status") == "success":
                biorxiv_docs = biorxiv_results.get("result", {}).get("documents", [])
                for doc in biorxiv_docs:
                    # Extract DOI for potential full-text fetching
                    doi = self._extract_doi_from_document(doc)
                    evidence = {
                        "title": doc.get("title", "BioRxiv Article"),
                        "content": doc.get("content", ""),
                        "source_type": "biorxiv_vector_db",
                        "tool_used": "RAG Tool (BioRxiv)",
                        "relevance_score": doc.get("similarity_score", 0.0),
                        "grounding_score": 0.9,  # Peer-reviewed preprints are well-grounded
                        "provenance": {
                            "source": "biorxiv_vector_db",
                            "iteration": iteration + 1,
                            "query": query,
                            "workflow": "BioRxiv JSON → RAG → Vector DB"
                        },
                        "metadata": {
                            "doi": doi,
                            "source": "biorxiv",
                            "chunk_id": doc.get("chunk_id", ""),
                            "vector_db": "biorxiv_vector_db",
                            "publication_date": doc.get("publication_date", "")
                        }
                    }
                    evidence_items.append(evidence)
            
            # Process MedRxiv results
            if medrxiv_results and medrxiv_results.get("status") == "success":
                medrxiv_docs = medrxiv_results.get("result", {}).get("documents", [])
                for doc in medrxiv_docs:
                    # Extract DOI for potential full-text fetching
                    doi = self._extract_doi_from_document(doc)
                    evidence = {
                        "title": doc.get("title", "MedRxiv Article"),
                        "content": doc.get("content", ""),
                        "source_type": "medrxiv_vector_db",
                        "tool_used": "RAG Tool (MedRxiv)",
                        "relevance_score": doc.get("similarity_score", 0.0),
                        "grounding_score": 0.9,  # Peer-reviewed preprints are well-grounded
                        "provenance": {
                            "source": "medrxiv_vector_db",
                            "iteration": iteration + 1,
                            "query": query,
                            "workflow": "MedRxiv JSON → RAG → Vector DB"
                        },
                        "metadata": {
                            "doi": doi,
                            "source": "medrxiv",
                            "chunk_id": doc.get("chunk_id", ""),
                            "vector_db": "medrxiv_vector_db",
                            "publication_date": doc.get("publication_date", "")
                        }
                    }
                    evidence_items.append(evidence)
            
            self.logger.info(f"Literature workflow completed: {len(evidence_items)} evidence items")
            return evidence_items
            
        except Exception as e:
            self.logger.error(f"Literature workflow failed: {e}")
            return []
    
    async def _execute_fulltext_workflow(self, query: str, research_plan: Dict[str, Any], 
                                       iteration: int) -> List[Dict[str, Any]]:
        """
        Execute full-text article workflow:
        DOI extraction → Full-text fetching → RAG Tool chunking/indexing → Vector DB
        
        Args:
            query: Research query
            research_plan: Research plan context
            iteration: Current iteration
            
        Returns:
            List of evidence items from full-text workflow
        """
        try:
            if not hasattr(self, 'rag_tool') or not self.rag_tool:
                self.logger.warning("RAG tool not available for full-text workflow")
                return []
            
            self.logger.info(f"Executing full-text workflow for query: {query[:100]}...")
            
            # Get DOIs from previous evidence (if any)
            dois_to_fetch = self._collect_dois_for_fetching()
            if not dois_to_fetch:
                self.logger.info("No DOIs available for full-text fetching")
                return []
            
            evidence_items = []
            
            # Step 1: Fetch full-text articles for collected DOIs
            for doi in dois_to_fetch[:5]:  # Limit to 5 articles per iteration
                try:
                    fetch_result = await self.rag_tool.execute({
                        "operation": "fetch_full_text",
                        "doi": doi,
                        "context": {"query": query, "iteration": iteration + 1}
                    })
                    
                    if fetch_result and fetch_result.get("status") == "success":
                        fulltext_doc = fetch_result.get("result", {})
                        
                        # Step 2: Use RAG Tool to chunk and index full-text article
                        chunk_result = await self.rag_tool.execute({
                            "operation": "chunk",
                            "documents": [fulltext_doc],
                            "context": {"source": "fulltext", "doi": doi, "query": query}
                        })
                        
                        if chunk_result and chunk_result.get("status") == "success":
                            # Index into full-text vector database
                            index_result = await self.rag_tool.execute({
                                "operation": "index",
                                "chunked_documents": chunk_result.get("result", {}).get("chunks", []),
                                "vector_db_name": "fulltext_vector_db",
                                "context": {"source": "fulltext", "doi": doi, "query": query}
                            })
                            
                            if index_result and index_result.get("status") == "success":
                                # Step 3: Search the full-text vector database
                                search_result = await self.rag_tool.execute({
                                    "operation": "search",
                                    "query": query,
                                    "vector_db_name": "fulltext_vector_db",
                                    "max_results": 5,
                                    "context": {"source": "fulltext", "doi": doi, "query": query}
                                })
                                
                                if search_result and search_result.get("status") == "success":
                                    # Apply re-ranking
                                    ranked_results = await self._apply_reranking(
                                        search_result.get("result", {}).get("documents", []),
                                        query,
                                        research_plan
                                    )
                                    
                                    # Convert to evidence format
                                    for result in ranked_results:
                                        evidence = {
                                            "title": result.get("title", "Full-text Evidence"),
                                            "content": result.get("content", ""),
                                            "source_type": "fulltext_vector_db",
                                            "tool_used": "Full-text Fetch + RAG Tool",
                                            "relevance_score": result.get("similarity_score", 0.0),
                                            "grounding_score": 0.95,  # Full-text articles are highly grounded
                                            "provenance": {
                                                "source": "fulltext_vector_db",
                                                "iteration": iteration + 1,
                                                "query": query,
                                                "workflow": "DOI → Full-text → RAG → Vector DB",
                                                "doi": doi
                                            },
                                            "metadata": {
                                                "doi": doi,
                                                "source": "fulltext",
                                                "chunk_id": result.get("chunk_id", ""),
                                                "vector_db": "fulltext_vector_db",
                                                "article_type": "full_text"
                                            }
                                        }
                                        evidence_items.append(evidence)
                
                except Exception as e:
                    self.logger.warning(f"Failed to process DOI {doi}: {e}")
                    continue
            
            self.logger.info(f"Full-text workflow completed: {len(evidence_items)} evidence items")
            return evidence_items
            
        except Exception as e:
            self.logger.error(f"Full-text workflow failed: {e}")
            return []
    
    async def _apply_reranking(self, documents: List[Dict[str, Any]], query: str, 
                              research_plan: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Apply re-ranking to improve recall after initial retrieval.
        
        Args:
            documents: Retrieved documents
            query: Research query
            research_plan: Research plan context
            
        Returns:
            Re-ranked documents
        """
        try:
            if not documents:
                return []
            
            # Simple re-ranking based on multiple factors
            for doc in documents:
                # Base similarity score
                base_score = doc.get("similarity_score", 0.0)
                
                # Content relevance boost
                content_relevance = self._calculate_content_relevance(doc.get("content", ""), query)
                
                # Source credibility boost
                source_credibility = self._get_source_credibility(doc.get("source", ""))
                
                # Recency boost (if available)
                recency_boost = self._calculate_recency_boost(doc.get("publication_date", ""))
                
                # Combined score
                final_score = (base_score * 0.4 + 
                             content_relevance * 0.3 + 
                             source_credibility * 0.2 + 
                             recency_boost * 0.1)
                
                doc["reranked_score"] = final_score
            
            # Sort by re-ranked score
            reranked_docs = sorted(documents, key=lambda x: x.get("reranked_score", 0.0), reverse=True)
            
            self.logger.info(f"Applied re-ranking to {len(reranked_docs)} documents")
            return reranked_docs
            
        except Exception as e:
            self.logger.error(f"Re-ranking failed: {e}")
            return documents  # Return original documents if re-ranking fails
    
    async def _apply_retrieval_grader(self, evidence: List[Dict[str, Any]], query: str, 
                                     research_plan: Dict[str, Any], iteration: int) -> List[Dict[str, Any]]:
        """
        Apply retrieval grader to assess relevance of retrieved evidence.
        
        Args:
            evidence: Retrieved evidence items
            query: Research query
            research_plan: Research plan context
            iteration: Current iteration
            
        Returns:
            Graded evidence items
        """
        try:
            if not evidence:
                return []
            
            if not hasattr(self, 'retrieval_grader') or not self.retrieval_grader:
                self.logger.warning("Retrieval grader not available, skipping grading")
                return evidence
            
            self.logger.info(f"Applying retrieval grader to {len(evidence)} evidence items")
            
            graded_evidence = []
            
            for item in evidence:
                try:
                    # Grade the evidence item
                    grade_result = await self.retrieval_grader.execute({
                        "query": query,
                        "document": item.get("content", ""),
                        "metadata": item.get("metadata", {}),
                        "context": {
                            "topic": research_plan.get("topic_name", ""),
                            "research_questions": research_plan.get("research_questions", []),
                            "iteration": iteration + 1
                        }
                    })
                    
                    if grade_result and grade_result.get("status") == "success":
                        # Update evidence with grading results
                        item["retrieval_grade"] = grade_result.get("result", {}).get("grade", "unknown")
                        item["relevance_score"] = grade_result.get("result", {}).get("relevance_score", item.get("relevance_score", 0.0))
                        item["grounding_score"] = grade_result.get("result", {}).get("grounding_score", item.get("grounding_score", 0.0))
                        
                        # Only include evidence that passes relevance threshold
                        if item.get("relevance_score", 0.0) >= 0.6:  # Configurable threshold
                            graded_evidence.append(item)
                        else:
                            self.logger.info(f"Evidence item filtered out due to low relevance: {item.get('title', 'Unknown')}")
                    else:
                        # If grading fails, include with default scores
                        item["retrieval_grade"] = "ungraded"
                        graded_evidence.append(item)
                
                except Exception as e:
                    self.logger.warning(f"Failed to grade evidence item: {e}")
                    item["retrieval_grade"] = "error"
                    graded_evidence.append(item)
            
            self.logger.info(f"Retrieval grading completed: {len(graded_evidence)} relevant items out of {len(evidence)}")
            return graded_evidence
            
        except Exception as e:
            self.logger.error(f"Retrieval grading failed: {e}")
            return evidence  # Return original evidence if grading fails
    
    async def _rephrase_query(self, original_query: str, research_plan: Dict[str, Any], 
                             iteration: int) -> Optional[str]:
        """
        Rephrase the query to improve retrieval if no relevant evidence found.
        
        Args:
            original_query: Original research query
            research_plan: Research plan context
            iteration: Current iteration
            
        Returns:
            Rephrased query or None if rephrasing fails
        """
        try:
            self.logger.info(f"Attempting to rephrase query: {original_query[:100]}...")
            
            # Simple query rephrasing strategies
            rephrasing_strategies = [
                f"alternative terms for: {original_query}",
                f"related concepts to: {original_query}",
                f"broader scope of: {original_query}",
                f"specific aspects of: {original_query}",
                f"recent developments in: {original_query}"
            ]
            
            if iteration < len(rephrasing_strategies):
                rephrased = rephrasing_strategies[iteration]
                self.logger.info(f"Query rephrased to: {rephrased}")
                return rephrased
            
            return None
            
        except Exception as e:
            self.logger.error(f"Query rephrasing failed: {e}")
            return None
    
    def _create_novel_finding(self, query: str, research_plan: Dict[str, Any], 
                             iteration: int) -> Optional[Dict[str, Any]]:
        """
        Create a novel finding when no relevant evidence is found in literature.
        
        Args:
            query: Research query
            research_plan: Research plan context
            iteration: Current iteration
            
        Returns:
            Novel finding evidence item or None
        """
        try:
            topic_name = research_plan.get("topic_name", "Unknown Topic")
            
            novel_finding = {
                "title": f"Potential Novel Finding: {topic_name}",
                "content": f"This research topic '{topic_name}' appears to be novel as no relevant evidence was found in the literature after {iteration + 1} search attempts. This may indicate a research gap or emerging area of study.",
                "source_type": "novel_finding",
                "tool_used": "Novel Finding Detection",
                "relevance_score": 0.8,  # High relevance as it's directly related to the topic
                "grounding_score": 0.3,  # Low grounding as it's not based on existing literature
                "provenance": {
                    "source": "novel_finding_detection",
                    "iteration": iteration + 1,
                    "query": query,
                    "workflow": "No relevant evidence found → Novel finding flagged"
                },
                "metadata": {
                    "finding_type": "novel",
                    "confidence": "medium",
                    "research_gap": True,
                    "recommendation": "Consider this as a potential novel research direction"
                }
            }
            
            self.logger.info(f"Created novel finding for topic: {topic_name}")
            return novel_finding
            
        except Exception as e:
            self.logger.error(f"Failed to create novel finding: {e}")
            return None
    
    def _extract_doi_from_document(self, document: Dict[str, Any]) -> Optional[str]:
        """Extract DOI from document metadata."""
        try:
            # Try multiple DOI extraction methods
            doi = document.get("doi")
            if doi:
                return doi
            
            # Check metadata
            metadata = document.get("metadata", {})
            doi = metadata.get("doi")
            if doi:
                return doi
            
            # Check content for DOI pattern
            content = document.get("content", "")
            import re
            doi_pattern = r'\b(10\.\d{4,}(?:\.\d+)*\/\S+(?:(?!["&\'<>])\S)*)\b'
            doi_match = re.search(doi_pattern, content)
            if doi_match:
                return doi_match.group(1)
            
            return None
            
        except Exception as e:
            self.logger.warning(f"DOI extraction failed: {e}")
            return None
    
    def _collect_dois_for_fetching(self) -> List[str]:
        """Collect DOIs from current evidence for full-text fetching."""
        try:
            dois = []
            for evidence in self.evidence_retrieved:
                doi = evidence.get("metadata", {}).get("doi")
                if doi and doi not in dois:
                    dois.append(doi)
            return dois
        except Exception as e:
            self.logger.error(f"DOI collection failed: {e}")
            return []
    
    def _calculate_content_relevance(self, content: str, query: str) -> float:
        """Calculate content relevance score."""
        try:
            if not content or not query:
                return 0.0
            
            # Simple keyword matching
            query_words = set(query.lower().split())
            content_words = set(content.lower().split())
            
            if not query_words:
                return 0.0
            
            intersection = query_words.intersection(content_words)
            relevance = len(intersection) / len(query_words)
            
            return min(relevance, 1.0)
            
        except Exception as e:
            self.logger.warning(f"Content relevance calculation failed: {e}")
            return 0.0
    
    def _get_source_credibility(self, source: str) -> float:
        """Get source credibility score."""
        try:
            credibility_scores = {
                "fulltext": 0.95,
                "biorxiv": 0.85,
                "medrxiv": 0.85,
                "websearch": 0.70,
                "websearch_vector_db": 0.75,
                "biorxiv_vector_db": 0.90,
                "medrxiv_vector_db": 0.90,
                "fulltext_vector_db": 0.95
            }
            
            return credibility_scores.get(source, 0.5)
            
        except Exception as e:
            self.logger.warning(f"Source credibility calculation failed: {e}")
            return 0.5
    
    def _calculate_recency_boost(self, publication_date: str) -> float:
        """Calculate recency boost score."""
        try:
            if not publication_date:
                return 0.5
            
            # Simple recency boost (recent = higher score)
            from datetime import datetime
            try:
                pub_date = datetime.fromisoformat(publication_date.replace('Z', '+00:00'))
                current_date = datetime.now()
                days_old = (current_date - pub_date).days
                
                if days_old < 365:  # Less than 1 year
                    return 0.9
                elif days_old < 1095:  # Less than 3 years
                    return 0.7
                else:  # Older
                    return 0.5
                    
            except ValueError:
                return 0.5
                
        except Exception as e:
            self.logger.warning(f"Recency boost calculation failed: {e}")
            return 0.5 
    
    def _check_data_exists(self, file_path: str) -> bool:
        """
        Check if a data file exists and has content.
        
        Args:
            file_path: Path to the JSON file to check
            
        Returns:
            True if file exists and has content, False otherwise
        """
        try:
            import json
            
            file_path_obj = Path(file_path)
            if not file_path_obj.exists():
                return False
            
            # Check if file has content
            if file_path_obj.stat().st_size == 0:
                return False
            
            # Try to load JSON to verify it's valid
            with open(file_path_obj, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
            # Check if data has content
            if isinstance(data, list) and len(data) == 0:
                return False
            elif isinstance(data, dict) and not data:
                return False
                
            return True
            
        except Exception as e:
            self.logger.warning(f"Failed to check data file {file_path}: {e}")
            return False
    
    def _get_scraping_keywords_from_query(self, query: str, research_plan: Dict[str, Any]) -> List[str]:
        """
        Extract relevant keywords from research query for targeted scraping.
        
        Args:
            query: Research query
            research_plan: Research plan context
            
        Returns:
            List of keywords for scraping
        """
        try:
            keywords = []
            
            # Extract keywords from query
            query_words = query.lower().split()
            
            # Filter out common words and keep relevant terms
            common_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'can', 'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them'}
            
            for word in query_words:
                # Remove punctuation and keep words longer than 3 characters
                clean_word = ''.join(c for c in word if c.isalnum())
                if len(clean_word) > 3 and clean_word not in common_words:
                    keywords.append(clean_word)
            
            # Add keywords from research plan if available
            if research_plan.get("research_questions"):
                for question in research_plan["research_questions"]:
                    question_words = question.lower().split()
                    for word in question_words:
                        clean_word = ''.join(c for c in word if c.isalnum())
                        if len(clean_word) > 3 and clean_word not in common_words and clean_word not in keywords:
                            keywords.append(clean_word)
            
            # Limit to top 10 most relevant keywords
            return keywords[:10]
            
        except Exception as e:
            self.logger.warning(f"Failed to extract scraping keywords: {e}")
            # Fallback: use basic keywords from query
            return [word.lower() for word in query.split() if len(word) > 3][:5]
    
    async def _ensure_data_availability(self, query: str, research_plan: Dict[str, Any]) -> Dict[str, bool]:
        """
        Ensure that required data files exist and are indexed using OptimizedRAGRunner.
        
        Args:
            query: Research query
            research_plan: Research plan context
            
        Returns:
            Dictionary indicating data availability status
        """
        try:
            self.logger.info("Checking data availability using OptimizedRAGRunner")
            
            # Use OptimizedRAGRunner to ensure data is available and indexed
            if hasattr(self, 'optimized_rag_runner') and self.optimized_rag_runner:
                try:
                    self.logger.info("Initializing vector databases with OptimizedRAGRunner...")
                    await self.optimized_rag_runner.initialize_vector_databases()
                    self.logger.info("✅ Vector databases initialized successfully")
                    return {"biorxiv": True, "medrxiv": True}
                except Exception as e:
                    self.logger.error(f"Failed to initialize vector databases: {e}")
                    return {"biorxiv": False, "medrxiv": False}
            else:
                self.logger.warning("OptimizedRAGRunner not available, falling back to basic check")
                # Fallback: just check if the JSON files exist
                data_paths = {
                    "biorxiv": "data/scraping/scraped/biorxiv/biorxiv.json",
                    "medrxiv": "data/scraping/scraped/medrxiv/medrxiv.json"
                }
                
                data_status = {}
                for source, file_path in data_paths.items():
                    json_exists = self._check_data_exists(file_path)
                    data_status[source] = json_exists
                    if json_exists:
                        self.logger.info(f"✅ {source} JSON file exists: {file_path}")
                    else:
                        self.logger.warning(f"❌ {source} JSON file not found: {file_path}")
                
                return data_status
            
        except Exception as e:
            self.logger.error(f"Data availability check failed: {e}")
            return {"biorxiv": False, "medrxiv": False}
    
    async def _check_vector_db_exists(self, vector_db_name: str) -> bool:
        """
        Check if a vector database exists and has content.
        
        Args:
            vector_db_name: Name of the vector database to check
            
        Returns:
            True if vector database exists and has content, False otherwise
        """
        try:
            if not hasattr(self, 'rag_tool') or not self.rag_tool:
                return False
            
            # Try to search the vector database to see if it has content
            search_result = await self.rag_tool.execute({
                "operation": "search",
                "query": "test query",
                "vector_db_name": vector_db_name,
                "max_results": 1,
                "context": {"test": True}
            })
            
            if search_result and search_result.get("status") == "success":
                documents = search_result.get("result", {}).get("documents", [])
                return len(documents) > 0
            
            return False
            
        except Exception as e:
            self.logger.warning(f"Failed to check vector database {vector_db_name}: {e}")
            return False
    
    async def _index_existing_json_data(self, source: str, json_file_path: str):
        """
        Index existing JSON data into vector database.
        
        Args:
            source: Data source (biorxiv or medrxiv)
            json_file_path: Path to the JSON file
        """
        try:
            self.logger.info(f"Indexing existing {source} JSON data: {json_file_path}")
            
            if not hasattr(self, 'rag_tool') or not self.rag_tool:
                self.logger.warning("RAG tool not available for indexing")
                return
            
            # Load JSON data
            import json
            with open(json_file_path, 'r', encoding='utf-8') as f:
                articles = json.load(f)
            
            if not articles:
                self.logger.warning(f"No articles found in {json_file_path}")
                return
            
            # Convert articles to documents for RAG processing
            documents = []
            for article in articles[:100]:  # Limit to first 100 articles for performance
                if isinstance(article, dict):
                    doc = {
                        "title": article.get("title", f"{source} Article"),
                        "content": article.get("abstract", article.get("content", "")),
                        "url": article.get("url", ""),
                        "source": source,
                        "doi": article.get("doi", ""),
                        "publication_date": article.get("publication_date", ""),
                        "metadata": article
                    }
                    documents.append(doc)
            
            if documents:
                # Chunk the documents
                chunk_result = await self.rag_tool.execute({
                    "operation": "chunk",
                    "documents": documents,
                    "context": {"source": source, "operation": "index_existing"}
                })
                
                if chunk_result and chunk_result.get("status") == "success":
                    # Index the chunks
                    index_result = await self.rag_tool.execute({
                        "operation": "index",
                        "chunked_documents": chunk_result.get("result", {}).get("chunks", []),
                        "vector_db_name": f"{source}_vector_db",
                        "context": {"source": source, "operation": "index_existing"}
                    })
                    
                    if index_result and index_result.get("status") == "success":
                        self.logger.info(f"✅ Successfully indexed {len(documents)} {source} articles")
                    else:
                        self.logger.warning(f"Failed to index {source} articles")
                else:
                    self.logger.warning(f"Failed to chunk {source} articles")
            
        except Exception as e:
            self.logger.error(f"Failed to index existing {source} JSON data: {e}")
    
    async def _scrape_source_with_keywords(self, source: str, keywords: List[str], research_plan: Dict[str, Any]) -> bool:
        """
        Scrape articles from a specific source using keywords.
        
        Args:
            source: Data source (biorxiv or medrxiv)
            keywords: Keywords to search for
            research_plan: Research plan context
            
        Returns:
            True if scraping was successful, False otherwise
        """
        try:
            self.logger.info(f"Scraping {source} with keywords: {keywords[:5]}...")
            
            # Create scraper instance
            if source == "biorxiv":
                try:
                    from ...tools.scrapers.biorxiv_scraper import BioRxivScraper
                except ImportError:
                    from tools.scrapers.biorxiv_scraper import BioRxivScraper
                scraper = BioRxivScraper()
            elif source == "medrxiv":
                try:
                    from ...tools.scrapers.medrxiv_scraper import MedRxivScraper
                except ImportError:
                    from tools.scrapers.medrxiv_scraper import MedRxivScraper
                scraper = MedRxivScraper()
            else:
                self.logger.warning(f"Unknown source: {source}")
                return False
            
            # Set output file path
            output_dir = Path("data/scraping/scraped") / source
            output_dir.mkdir(parents=True, exist_ok=True)
            output_file = output_dir / f"{source}.json"
            
            scraper.set_output_file(output_file)
            
            # Perform keyword-based scraping
            articles = await scraper.scrape(keywords=keywords)
            
            if articles:
                self.logger.info(f"✅ Successfully scraped {len(articles)} {source} articles")
                return True
            else:
                self.logger.warning(f"No articles found for {source} with keywords: {keywords}")
                return False
                
        except Exception as e:
            self.logger.error(f"Failed to scrape {source} with keywords: {e}")
            return False
    
    async def _index_scraped_data(self, source: str):
        """
        Index newly scraped data into vector database.
        
        Args:
            source: Data source (biorxiv or medrxiv)
        """
        try:
            json_file_path = f"data/scraping/scraped/{source}/{source}.json"
            await self._index_existing_json_data(source, json_file_path)
            
        except Exception as e:
            self.logger.error(f"Failed to index scraped {source} data: {e}")
    
    async def _check_and_update_article_coverage(self, query: str, research_plan: Dict[str, Any]) -> Dict[str, Any]:
        """
        Check if we have sufficient article coverage for the query.
        If not, perform additional targeted scraping.
        
        Args:
            query: Research query
            research_plan: Research plan context
            
        Returns:
            Dictionary with coverage information and any additional scraping results
        """
        try:
            self.logger.info("Checking article coverage for research query")
            
            coverage_info = {}
            
            for source in ["biorxiv", "medrxiv"]:
                # Check current vector database content
                vector_db_exists = await self._check_vector_db_exists(f"{source}_vector_db")
                
                if vector_db_exists:
                    # Test search to see if we get relevant results
                    test_search = await self.rag_tool.execute({
                        "operation": "search",
                        "query": query,
                        "vector_db_name": f"{source}_vector_db",
                        "max_results": 5,
                        "context": {"source": source, "query": query, "test": True}
                    })
                    
                    if test_search and test_search.get("status") == "success":
                        results = test_search.get("result", {}).get("documents", [])
                        relevant_results = [r for r in results if r.get("similarity_score", 0) > 0.6]
                        
                        if len(relevant_results) >= 3:
                            coverage_info[source] = {
                                "status": "sufficient",
                                "relevant_results": len(relevant_results),
                                "total_results": len(results)
                            }
                        else:
                            coverage_info[source] = {
                                "status": "insufficient",
                                "relevant_results": len(relevant_results),
                                "total_results": len(results),
                                "action": "additional_scraping_needed"
                            }
                            
                            # Perform additional targeted scraping
                            keywords = self._get_scraping_keywords_from_query(query, research_plan)
                            self.logger.info(f"🔍 Additional {source} scraping needed for better coverage")
                            
                            scraped = await self._scrape_source_with_keywords(source, keywords, research_plan)
                            if scraped:
                                await self._index_scraped_data(source)
                                coverage_info[source]["additional_scraping"] = "completed"
                else:
                    coverage_info[source] = {
                        "status": "no_vector_db",
                        "action": "initial_scraping_needed"
                    }
            
            return coverage_info
            
        except Exception as e:
            self.logger.error(f"Article coverage check failed: {e}")
            return {} 