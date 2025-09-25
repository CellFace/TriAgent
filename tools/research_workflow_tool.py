"""
Research Workflow Tool for TriAgent v2.0 Framework

This tool implements the corrected research workflow:
1. Brief-1 (User Research Goal) + Brief-2 (AutoML Findings) → Research Supervisor Agent
2. Research Supervisor Agent → Research Sub-Agents
3. Sub-Agents use both WebSearch and RAG tools for research
4. RAG tool handles literature scraping, indexing, and retrieval
5. WebSearch tool stores results in vector database through RAG tool
"""

import uuid
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional, Union
from datetime import datetime
import json
import asyncio

from .base_tool import AnalysisTool
from .rag.rag_tool import EnhancedRAGTool
from .websearch.websearch_tool import EnhancedWebSearchTool


class ResearchWorkflowTool(AnalysisTool):
    """
    Research Workflow Tool that orchestrates the complete research process.
    
    This tool implements the corrected framework flow:
    - Combines Brief-1 (user goals) and Brief-2 (AutoML findings)
    - Coordinates research supervisor agent
    - Manages research sub-agents
    - Integrates WebSearch and RAG tools
    - Provides comprehensive research results
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize the Research Workflow tool."""
        default_config = {
            "max_sub_agents": 5,
            "research_timeout": 3600,  # 1 hour
            "enable_parallel_research": True,
            "max_websearch_results": 50,
            "max_literature_results": 100,
            "output_dir": "data/research_workflow",
            "enable_quality_gates": True
        }
        
        if config:
            default_config.update(config)
        
        super().__init__("research_workflow_tool", default_config)
        
        # Initialize integrated tools
        self.rag_tool = None
        self.websearch_tool = None
        self.research_sub_agents = []
        
        # Initialize tools
        self._initialize_tools()
        
        # Setup output directory
        self._setup_output_directory()
        
        self.logger.info("Research Workflow Tool initialized")
    
    def _initialize_tools(self):
        """Initialize RAG and WebSearch tools."""
        try:
            self.rag_tool = EnhancedRAGTool()
            self.websearch_tool = EnhancedWebSearchTool()
            self.logger.info("Integrated tools initialized successfully")
        except Exception as e:
            self.logger.warning(f"Failed to initialize some tools: {e}")
    
    def _setup_output_directory(self):
        """Setup output directory for research results."""
        Path(self.config["output_dir"]).mkdir(parents=True, exist_ok=True)
    
    async def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute the complete research workflow.
        
        Args:
            input_data: Dictionary containing:
                - brief_1: User research goal and target features
                - brief_2: AutoML analysis findings and insights
                - research_queries: List of research queries for sub-agents
                - research_scope: Scope and constraints for research
                
        Returns:
            Dictionary containing complete research workflow results
        """
        try:
            self.logger.info("Starting research workflow execution")
            
            # Extract input parameters
            brief_1 = input_data.get("brief_1", {})
            brief_2 = input_data.get("brief_2", {})
            research_queries = input_data.get("research_queries", [])
            research_scope = input_data.get("research_scope", {})
            
            if not brief_1 or not brief_2:
                raise ValueError("Both brief_1 and brief_2 are required")
            
            # Step 1: Combine Brief-1 and Brief-2 for Research Supervisor
            combined_brief = await self._combine_research_briefs(brief_1, brief_2)
            
            # Step 2: Research Supervisor Agent Planning
            research_plan = await self._research_supervisor_planning(combined_brief, research_scope)
            
            # Step 3: Execute Research Sub-Agents
            research_results = await self._execute_research_sub_agents(
                research_plan, research_queries
            )
            
            # Step 4: Quality Gates and Validation
            if self.config["enable_quality_gates"]:
                quality_results = await self._apply_quality_gates(research_results)
            else:
                quality_results = {"status": "quality_gates_disabled"}
            
            # Step 5: Consolidate and Organize Results
            final_results = await self._consolidate_research_results(
                combined_brief, research_plan, research_results, quality_results
            )
            
            # Record successful execution
            self._record_usage(success=True)
            
            self.logger.info("Research workflow completed successfully")
            
            return {
                "status": "success",
                "tool_id": self.tool_id,
                "workflow_id": str(uuid.uuid4()),
                "timestamp": datetime.now().isoformat(),
                "combined_brief": combined_brief,
                "research_plan": research_plan,
                "research_results": research_results,
                "quality_results": quality_results,
                "final_results": final_results,
                "output_directory": str(self.output_dir)
            }
            
        except Exception as e:
            self.logger.error(f"Research workflow failed: {e}")
            self._record_usage(success=False)
            raise
    
    async def _combine_research_briefs(self, brief_1: Dict[str, Any], 
                                      brief_2: Dict[str, Any]) -> Dict[str, Any]:
        """
        Combine Brief-1 (User Research Goal) and Brief-2 (AutoML Findings).
        
        This implements the corrected framework flow where both briefs
        provide different perspectives for deep research and grounding.
        """
        try:
            combined_brief = {
                "research_id": str(uuid.uuid4()),
                "timestamp": datetime.now().isoformat(),
                "brief_1_user_goals": {
                    "research_objective": brief_1.get("research_objective", ""),
                    "target_features": brief_1.get("target_features", []),
                    "constraints": brief_1.get("constraints", []),
                    "success_criteria": brief_1.get("success_criteria", []),
                    "user_requirements": brief_1.get("user_requirements", {})
                },
                "brief_2_automl_findings": {
                    "task_type": brief_2.get("task_type", ""),
                    "best_model": brief_2.get("best_model", ""),
                    "feature_importance": brief_2.get("feature_importance", {}),
                    "biomarkers": brief_2.get("biomarkers", []),
                    "data_insights": brief_2.get("data_insights", {}),
                    "recommendations": brief_2.get("recommendations", [])
                },
                "combined_insights": {
                    "research_focus_areas": self._identify_research_focus_areas(brief_1, brief_2),
                    "literature_search_queries": self._generate_literature_queries(brief_1, brief_2),
                    "websearch_queries": self._generate_websearch_queries(brief_1, brief_2),
                    "research_priorities": self._prioritize_research_areas(brief_1, brief_2)
                }
            }
            
            self.logger.info(f"Combined research briefs: {len(combined_brief['combined_insights']['research_focus_areas'])} focus areas")
            return combined_brief
            
        except Exception as e:
            self.logger.error(f"Failed to combine research briefs: {e}")
            raise
    
    def _identify_research_focus_areas(self, brief_1: Dict[str, Any], 
                                      brief_2: Dict[str, Any]) -> List[str]:
        """Identify research focus areas based on combined briefs."""
        focus_areas = []
        
        # From user goals (Brief-1)
        if brief_1.get("research_objective"):
            focus_areas.append(f"User Objective: {brief_1['research_objective']}")
        
        target_features = brief_1.get("target_features", [])
        for feature in target_features:
            focus_areas.append(f"Target Feature Research: {feature}")
        
        # From AutoML findings (Brief-2)
        if brief_2.get("task_type"):
            focus_areas.append(f"ML Task Type: {brief_2['task_type']}")
        
        biomarkers = brief_2.get("biomarkers", [])
        for biomarker in biomarkers[:5]:  # Top 5 biomarkers
            focus_areas.append(f"Biomarker Analysis: {biomarker.get('name', 'Unknown')}")
        
        return focus_areas
    
    def _generate_literature_queries(self, brief_1: Dict[str, Any], 
                                   brief_2: Dict[str, Any]) -> List[str]:
        """Generate literature search queries for RAG tool."""
        queries = []
        
        # Combine user objectives with AutoML findings
        if brief_1.get("research_objective"):
            queries.append(brief_1["research_objective"])
        
        # Add biomarker-specific queries
        biomarkers = brief_2.get("biomarkers", [])
        for biomarker in biomarkers[:3]:  # Top 3 biomarkers
            biomarker_name = biomarker.get("name", "")
            if biomarker_name:
                queries.append(f"{biomarker_name} biomarker research")
                queries.append(f"{biomarker_name} clinical applications")
        
        # Add task-specific queries
        task_type = brief_2.get("task_type", "")
        if task_type:
            queries.append(f"{task_type} machine learning applications")
            queries.append(f"{task_type} clinical decision support")
        
        return queries
    
    def _generate_websearch_queries(self, brief_1: Dict[str, Any], 
                                  brief_2: Dict[str, Any]) -> List[str]:
        """Generate web search queries for WebSearch tool."""
        queries = []
        
        # Current research trends
        if brief_1.get("research_objective"):
            queries.append(f"latest research {brief_1['research_objective']} 2024")
        
        # Clinical applications
        task_type = brief_2.get("task_type", "")
        if task_type:
            queries.append(f"{task_type} clinical trials 2024")
            queries.append(f"{task_type} healthcare applications")
        
        # Regulatory and guidelines
        queries.append("clinical guidelines biomarker validation")
        queries.append("FDA biomarker approval process")
        
        return queries
    
    def _prioritize_research_areas(self, brief_1: Dict[str, Any], 
                                 brief_2: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Prioritize research areas based on combined briefs."""
        priorities = []
        
        # High priority: User objectives
        if brief_1.get("research_objective"):
            priorities.append({
                "area": brief_1["research_objective"],
                "priority": "high",
                "reason": "Direct user requirement",
                "source": "brief_1"
            })
        
        # High priority: Top biomarkers
        biomarkers = brief_2.get("biomarkers", [])
        for i, biomarker in enumerate(biomarkers[:3]):
            priorities.append({
                "area": f"Biomarker: {biomarker.get('name', 'Unknown')}",
                "priority": "high" if i == 0 else "medium",
                "reason": f"AutoML feature importance rank {i+1}",
                "source": "brief_2"
            })
        
        # Medium priority: Task-specific research
        task_type = brief_2.get("task_type", "")
        if task_type:
            priorities.append({
                "area": f"{task_type} methodology",
                "priority": "medium",
                "reason": "Supporting research for ML approach",
                "source": "brief_2"
            })
        
        return priorities
    
    async def _research_supervisor_planning(self, combined_brief: Dict[str, Any], 
                                          research_scope: Dict[str, Any]) -> Dict[str, Any]:
        """Research Supervisor Agent planning based on combined briefs."""
        try:
            research_plan = {
                "plan_id": str(uuid.uuid4()),
                "timestamp": datetime.now().isoformat(),
                "research_objectives": combined_brief["combined_insights"]["research_focus_areas"],
                "sub_agent_assignments": self._assign_research_sub_agents(combined_brief),
                "research_timeline": self._create_research_timeline(research_scope),
                "quality_gates": self._define_quality_gates(),
                "expected_outcomes": self._define_expected_outcomes(combined_brief)
            }
            
            self.logger.info(f"Research plan created with {len(research_plan['sub_agent_assignments'])} sub-agents")
            return research_plan
            
        except Exception as e:
            self.logger.error(f"Research supervisor planning failed: {e}")
            raise
    
    def _assign_research_sub_agents(self, combined_brief: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Assign research tasks to sub-agents."""
        assignments = []
        
        # Literature research sub-agent
        literature_queries = combined_brief["combined_insights"]["literature_search_queries"]
        if literature_queries:
            assignments.append({
                "agent_id": f"literature_agent_{uuid.uuid4().hex[:8]}",
                "agent_type": "literature_research",
                "primary_tool": "rag_tool",
                "secondary_tool": "websearch_tool",
                "queries": literature_queries[:3],  # Top 3 queries
                "focus_area": "Academic literature and research papers",
                "expected_output": "Literature review and evidence synthesis"
            })
        
        # Clinical applications sub-agent
        websearch_queries = combined_brief["combined_insights"]["websearch_queries"]
        if websearch_queries:
            assignments.append({
                "agent_id": f"clinical_agent_{uuid.uuid4().hex[:8]}",
                "agent_type": "clinical_research",
                "primary_tool": "websearch_tool",
                "secondary_tool": "rag_tool",
                "queries": websearch_queries[:3],  # Top 3 queries
                "focus_area": "Clinical applications and current research",
                "expected_output": "Clinical relevance and application insights"
            })
        
        # Biomarker validation sub-agent
        biomarkers = combined_brief["brief_2_automl_findings"].get("biomarkers", [])
        if biomarkers:
            assignments.append({
                "agent_id": f"biomarker_agent_{uuid.uuid4().hex[:8]}",
                "agent_type": "biomarker_research",
                "primary_tool": "rag_tool",
                "secondary_tool": "websearch_tool",
                "queries": [f"biomarker validation {b.get('name', '')}" for b in biomarkers[:2]],
                "focus_area": "Biomarker validation and clinical significance",
                "expected_output": "Biomarker validation evidence and guidelines"
            })
        
        return assignments
    
    def _create_research_timeline(self, research_scope: Dict[str, Any]) -> Dict[str, Any]:
        """Create research timeline based on scope."""
        base_time = research_scope.get("time_budget_minutes", 60)
        
        return {
            "total_duration_minutes": base_time,
            "phases": {
                "literature_review": int(base_time * 0.4),
                "clinical_research": int(base_time * 0.3),
                "biomarker_analysis": int(base_time * 0.2),
                "synthesis": int(base_time * 0.1)
            },
            "milestones": [
                {"phase": "literature_review", "completion": "40%"},
                {"phase": "clinical_research", "completion": "70%"},
                {"phase": "biomarker_analysis", "completion": "90%"},
                {"phase": "synthesis", "completion": "100%"}
            ]
        }
    
    def _define_quality_gates(self) -> List[Dict[str, Any]]:
        """Define quality gates for research validation."""
        return [
            {
                "gate_id": "literature_quality",
                "name": "Literature Quality Gate",
                "criteria": ["relevance", "credibility", "recency"],
                "threshold": 0.7
            },
            {
                "gate_id": "clinical_relevance",
                "name": "Clinical Relevance Gate",
                "criteria": ["clinical_significance", "applicability", "evidence_strength"],
                "threshold": 0.6
            },
            {
                "gate_id": "biomarker_validation",
                "name": "Biomarker Validation Gate",
                "criteria": ["validation_evidence", "clinical_utility", "regulatory_status"],
                "threshold": 0.8
            }
        ]
    
    def _define_expected_outcomes(self, combined_brief: Dict[str, Any]) -> List[str]:
        """Define expected research outcomes."""
        outcomes = [
            "Comprehensive literature review on research topic",
            "Clinical application insights and current research trends",
            "Biomarker validation evidence and clinical significance",
            "Synthesized research findings with actionable recommendations",
            "Quality-assessed evidence base for decision making"
        ]
        
        # Add specific outcomes based on briefs
        if combined_brief["brief_1_user_goals"].get("research_objective"):
            outcomes.append(f"Specific insights on: {combined_brief['brief_1_user_goals']['research_objective']}")
        
        return outcomes
    
    async def _execute_research_sub_agents(self, research_plan: Dict[str, Any], 
                                         research_queries: List[str]) -> Dict[str, Any]:
        """Execute research sub-agents with their assigned tasks."""
        try:
            sub_agent_results = {}
            
            for assignment in research_plan["sub_agent_assignments"]:
                agent_id = assignment["agent_id"]
                agent_type = assignment["agent_type"]
                
                self.logger.info(f"Executing {agent_type} sub-agent: {agent_id}")
                
                # Execute sub-agent research
                agent_result = await self._execute_single_sub_agent(assignment, research_queries)
                sub_agent_results[agent_id] = agent_result
                
                # Apply quality gate for this agent
                if self.config["enable_quality_gates"]:
                    agent_quality = await self._apply_agent_quality_gate(agent_result, assignment)
                    sub_agent_results[agent_id]["quality_assessment"] = agent_quality
                
                self.logger.info(f"Sub-agent {agent_id} completed with quality score: {agent_result.get('quality_score', 'N/A')}")
            
            return {
                "total_sub_agents": len(sub_agent_results),
                "completed_agents": len([r for r in sub_agent_results.values() if r.get("status") == "completed"]),
                "sub_agent_results": sub_agent_results,
                "overall_quality_score": self._calculate_overall_quality(sub_agent_results)
            }
            
        except Exception as e:
            self.logger.error(f"Sub-agent execution failed: {e}")
            raise
    
    async def _execute_single_sub_agent(self, assignment: Dict[str, Any], 
                                       research_queries: List[str]) -> Dict[str, Any]:
        """Execute a single research sub-agent."""
        try:
            agent_id = assignment["agent_id"]
            agent_type = assignment["agent_type"]
            primary_tool = assignment["primary_tool"]
            queries = assignment["queries"]
            
            results = {
                "agent_id": agent_id,
                "agent_type": agent_type,
                "status": "completed",
                "timestamp": datetime.now().isoformat(),
                "queries_executed": queries,
                "results": {},
                "quality_score": 0.0
            }
            
            # Execute primary tool research
            if primary_tool == "rag_tool" and self.rag_tool:
                rag_results = await self._execute_rag_research(queries, agent_type)
                results["results"]["rag_research"] = rag_results
                results["quality_score"] += 0.6  # Base score for RAG research
            
            elif primary_tool == "websearch_tool" and self.websearch_tool:
                websearch_results = await self._execute_websearch_research(queries, agent_type)
                results["results"]["websearch_research"] = websearch_results
                results["quality_score"] += 0.6  # Base score for websearch research
            
            # Execute secondary tool research
            secondary_tool = assignment["secondary_tool"]
            if secondary_tool == "rag_tool" and self.rag_tool:
                secondary_results = await self._execute_rag_research(queries[:1], agent_type)  # Single query
                results["results"]["secondary_rag_research"] = secondary_results
                results["quality_score"] += 0.2  # Additional score for secondary research
            
            elif secondary_tool == "websearch_tool" and self.websearch_tool:
                secondary_results = await self._execute_websearch_research(queries[:1], agent_type)  # Single query
                results["results"]["secondary_websearch_research"] = secondary_results
                results["quality_score"] += 0.2  # Additional score for secondary research
            
            # Cap quality score at 1.0
            results["quality_score"] = min(results["quality_score"], 1.0)
            
            return results
            
        except Exception as e:
            self.logger.error(f"Sub-agent {assignment['agent_id']} execution failed: {e}")
            return {
                "agent_id": assignment["agent_id"],
                "agent_type": assignment["agent_type"],
                "status": "failed",
                "error": str(e),
                "quality_score": 0.0
            }
    
    async def _execute_rag_research(self, queries: List[str], agent_type: str) -> Dict[str, Any]:
        """Execute RAG tool research for literature and full-text articles."""
        try:
            all_results = {}
            
            for query in queries:
                # Perform integrated literature search
                rag_result = await self.rag_tool.execute({
                    "operation": "integrated_search",
                    "query": query,
                    "keywords": query.split()
                })
                
                if rag_result["status"] == "success":
                    all_results[query] = rag_result["result"]
                else:
                    all_results[query] = {"error": "RAG search failed"}
            
            return {
                "total_queries": len(queries),
                "successful_searches": len([r for r in all_results.values() if "error" not in r]),
                "search_results": all_results,
                "agent_type": agent_type
            }
            
        except Exception as e:
            self.logger.error(f"RAG research execution failed: {e}")
            return {"error": str(e), "agent_type": agent_type}
    
    async def _execute_websearch_research(self, queries: List[str], agent_type: str) -> Dict[str, Any]:
        """Execute WebSearch tool research for current trends and clinical applications."""
        try:
            all_results = {}
            
            for query in queries:
                websearch_result = await self.websearch_tool.execute({
                    "query": query,
                    "search_type": "web",
                    "max_results": 20,
                    "store_in_vector_db": True
                })
                
                if websearch_result["status"] == "success":
                    all_results[query] = websearch_result
                else:
                    all_results[query] = {"error": "WebSearch failed"}
            
            return {
                "total_queries": len(queries),
                "successful_searches": len([r for r in all_results.values() if "error" not in r]),
                "search_results": all_results,
                "agent_type": agent_type
            }
            
        except Exception as e:
            self.logger.error(f"WebSearch research execution failed: {e}")
            return {"error": str(e), "agent_type": agent_type}
    
    async def _apply_agent_quality_gate(self, agent_result: Dict[str, Any], 
                                       assignment: Dict[str, Any]) -> Dict[str, Any]:
        """Apply quality gate assessment for a single sub-agent."""
        try:
            quality_score = agent_result.get("quality_score", 0.0)
            agent_type = assignment["agent_type"]
            
            # Define quality thresholds based on agent type
            quality_thresholds = {
                "literature_research": 0.7,
                "clinical_research": 0.6,
                "biomarker_research": 0.8
            }
            
            threshold = quality_thresholds.get(agent_type, 0.6)
            passed = quality_score >= threshold
            
            quality_assessment = {
                "quality_score": quality_score,
                "threshold": threshold,
                "passed": passed,
                "assessment": "passed" if passed else "failed",
                "recommendations": self._generate_quality_recommendations(agent_result, passed)
            }
            
            return quality_assessment
            
        except Exception as e:
            self.logger.error(f"Quality gate assessment failed: {e}")
            return {"error": str(e), "passed": False}
    
    def _generate_quality_recommendations(self, agent_result: Dict[str, Any], 
                                        passed: bool) -> List[str]:
        """Generate recommendations based on quality assessment."""
        recommendations = []
        
        if not passed:
            recommendations.append("Consider expanding research scope")
            recommendations.append("Review query formulation for better results")
            recommendations.append("Increase research time allocation")
        
        if agent_result.get("results"):
            result_count = len(agent_result["results"])
            if result_count < 3:
                recommendations.append("Expand search queries for more comprehensive coverage")
            elif result_count > 20:
                recommendations.append("Consider filtering results for higher relevance")
        
        return recommendations
    
    def _calculate_overall_quality(self, sub_agent_results: Dict[str, Any]) -> float:
        """Calculate overall quality score across all sub-agents."""
        if not sub_agent_results:
            return 0.0
        
        total_score = 0.0
        valid_agents = 0
        
        for agent_result in sub_agent_results.values():
            if agent_result.get("status") == "completed":
                quality_score = agent_result.get("quality_score", 0.0)
                total_score += quality_score
                valid_agents += 1
        
        return total_score / valid_agents if valid_agents > 0 else 0.0
    
    async def _apply_quality_gates(self, research_results: Dict[str, Any]) -> Dict[str, Any]:
        """Apply overall quality gates to research results."""
        try:
            overall_quality = research_results.get("overall_quality_score", 0.0)
            
            quality_gates = {
                "overall_research_quality": {
                    "score": overall_quality,
                    "threshold": 0.6,
                    "passed": overall_quality >= 0.6,
                    "assessment": "passed" if overall_quality >= 0.6 else "failed"
                },
                "sub_agent_completion": {
                    "score": research_results.get("completed_agents", 0) / research_results.get("total_sub_agents", 1),
                    "threshold": 0.8,
                    "passed": research_results.get("completed_agents", 0) >= research_results.get("total_sub_agents", 1) * 0.8,
                    "assessment": "passed" if research_results.get("completed_agents", 0) >= research_results.get("total_sub_agents", 1) * 0.8 else "failed"
                }
            }
            
            # Overall assessment
            all_passed = all(gate["passed"] for gate in quality_gates.values())
            quality_gates["overall_assessment"] = {
                "status": "passed" if all_passed else "failed",
                "total_gates": len(quality_gates),
                "passed_gates": sum(1 for gate in quality_gates.values() if gate.get("passed", False))
            }
            
            return quality_gates
            
        except Exception as e:
            self.logger.error(f"Quality gates application failed: {e}")
            return {"error": str(e), "overall_assessment": {"status": "failed"}}
    
    async def _consolidate_research_results(self, combined_brief: Dict[str, Any], 
                                          research_plan: Dict[str, Any], 
                                          research_results: Dict[str, Any], 
                                          quality_results: Dict[str, Any]) -> Dict[str, Any]:
        """Consolidate all research results into final output."""
        try:
            # Create comprehensive research summary
            research_summary = {
                "research_id": combined_brief["research_id"],
                "execution_timestamp": datetime.now().isoformat(),
                "research_objectives": combined_brief["combined_insights"]["research_focus_areas"],
                "execution_summary": {
                    "total_sub_agents": research_results.get("total_sub_agents", 0),
                    "completed_agents": research_results.get("completed_agents", 0),
                    "overall_quality_score": research_results.get("overall_quality_score", 0.0),
                    "quality_gates_passed": quality_results.get("overall_assessment", {}).get("passed_gates", 0),
                    "total_quality_gates": quality_results.get("overall_assessment", {}).get("total_gates", 0)
                },
                "research_findings": self._extract_research_findings(research_results),
                "recommendations": self._generate_research_recommendations(combined_brief, research_results, quality_results),
                "next_steps": self._suggest_next_steps(quality_results)
            }
            
            # Save consolidated results
            output_file = Path(self.config["output_dir"]) / f"research_summary_{combined_brief['research_id']}.json"
            with open(output_file, 'w') as f:
                json.dump(research_summary, f, indent=2, default=str)
            
            self.logger.info(f"Research results consolidated and saved to: {output_file}")
            
            return {
                "summary": research_summary,
                "output_file": str(output_file),
                "total_findings": len(research_summary["research_findings"]),
                "recommendations_count": len(research_summary["recommendations"])
            }
            
        except Exception as e:
            self.logger.error(f"Research results consolidation failed: {e}")
            raise
    
    def _extract_research_findings(self, research_results: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract key findings from research results."""
        findings = []
        
        sub_agent_results = research_results.get("sub_agent_results", {})
        
        for agent_id, agent_result in sub_agent_results.items():
            if agent_result.get("status") == "completed":
                agent_type = agent_result.get("agent_type", "unknown")
                
                # Extract findings from RAG research
                rag_results = agent_result.get("results", {}).get("rag_research", {})
                if rag_results and "search_results" in rag_results:
                    for query, result in rag_results["search_results"].items():
                        if "error" not in result:
                            findings.append({
                                "source": "literature",
                                "agent_type": agent_type,
                                "query": query,
                                "findings_count": result.get("total_articles", 0),
                                "key_insights": self._extract_key_insights(result)
                            })
                
                # Extract findings from websearch research
                websearch_results = agent_result.get("results", {}).get("websearch_research", {})
                if websearch_results and "search_results" in websearch_results:
                    for query, result in websearch_results["search_results"].items():
                        if "error" not in result:
                            findings.append({
                                "source": "websearch",
                                "agent_type": agent_type,
                                "query": query,
                                "findings_count": result.get("total_results", 0),
                                "key_insights": self._extract_key_insights(result)
                            })
        
        return findings
    
    def _extract_key_insights(self, result: Dict[str, Any]) -> List[str]:
        """Extract key insights from research results."""
        insights = []
        
        # Extract from literature results
        if "literature_scraped" in result:
            literature_data = result["literature_scraped"]
            if "total_articles" in literature_data:
                insights.append(f"Found {literature_data['total_articles']} relevant articles")
        
        # Extract from websearch results
        if "results" in result:
            websearch_results = result["results"]
            if len(websearch_results) > 0:
                insights.append(f"Retrieved {len(websearch_results)} web search results")
                
                # Add top result insights
                top_results = websearch_results[:3]
                for i, res in enumerate(top_results):
                    if res.get("title"):
                        insights.append(f"Top result {i+1}: {res['title'][:100]}...")
        
        return insights
    
    def _generate_research_recommendations(self, combined_brief: Dict[str, Any], 
                                         research_results: Dict[str, Any], 
                                         quality_results: Dict[str, Any]) -> List[str]:
        """Generate research recommendations based on findings."""
        recommendations = []
        
        # Quality-based recommendations
        overall_quality = research_results.get("overall_quality_score", 0.0)
        if overall_quality < 0.6:
            recommendations.append("Consider expanding research scope and time allocation")
            recommendations.append("Review and refine research queries for better results")
        
        # Coverage-based recommendations
        completed_agents = research_results.get("completed_agents", 0)
        total_agents = research_results.get("total_sub_agents", 1)
        if completed_agents < total_agents:
            recommendations.append("Address failed sub-agent executions for comprehensive coverage")
        
        # Specific recommendations based on briefs
        if combined_brief["brief_2_automl_findings"].get("biomarkers"):
            recommendations.append("Focus on biomarker validation literature for clinical relevance")
        
        if combined_brief["brief_1_user_goals"].get("target_features"):
            recommendations.append("Prioritize research on user-specified target features")
        
        return recommendations
    
    def _suggest_next_steps(self, quality_results: Dict[str, Any]) -> List[str]:
        """Suggest next steps based on quality assessment."""
        next_steps = []
        
        overall_assessment = quality_results.get("overall_assessment", {})
        if overall_assessment.get("status") == "passed":
            next_steps.append("Proceed with research synthesis and report generation")
            next_steps.append("Validate findings with domain experts")
            next_steps.append("Prepare actionable recommendations for implementation")
        else:
            next_steps.append("Address quality gate failures before proceeding")
            next_steps.append("Expand research scope or refine queries")
            next_steps.append("Consider additional research time allocation")
        
        next_steps.append("Document research methodology and findings")
        next_steps.append("Plan follow-up research based on identified gaps")
        
        return next_steps
    
    def get_capabilities(self) -> Dict[str, Any]:
        """Get tool capabilities and configuration."""
        return {
            "tool_name": self.tool_name,
            "tool_type": self.tool_type,
            "max_sub_agents": self.config["max_sub_agents"],
            "enable_parallel_research": self.config["enable_parallel_research"],
            "enable_quality_gates": self.config["enable_quality_gates"],
            "integrated_tools": ["EnhancedRAGTool", "EnhancedWebSearchTool"],
            "research_phases": ["planning", "execution", "quality_assessment", "consolidation"],
            "status": "active"
        } 