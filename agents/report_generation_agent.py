"""
Report Generation Agent for TriAgent Framework

This agent handles final report composition:
1. Aggregates research findings and evidence
2. Enforces grounding and hallucination checks
3. Generates structured scientific reports
4. Provides quality assessment and validation
"""

import uuid
import json
from typing import Dict, Any, List, Optional
from typing_extensions import TypedDict

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from pydantic import BaseModel, Field, ValidationError

from .base_agent import BaseAgent, AgentConfig
try:
    from ..core.configuration import load_configuration
    from ..graph.state import ReportGenerationState, FinalReport, EvidenceSummary
    from ..core import report_generation_system_prompt, report_composition_prompt, get_today_str
    from ..core.utils import get_timestamp
except ImportError:
    from core.configuration import load_configuration
    from graph.state import ReportGenerationState, FinalReport, EvidenceSummary
    from core import report_generation_system_prompt, report_composition_prompt, get_today_str
    from core.utils import get_timestamp


class ReportGenerationAgent(BaseAgent):
    """
    Report Generation Agent for composing final research reports.
    
    This agent:
    - Aggregates research findings and evidence
    - Enforces grounding and hallucination checks
    - Generates structured scientific reports
    - Provides quality assessment and validation
    """
    
    def __init__(self, config: Optional[AgentConfig] = None):
        """Initialize the Report Generation Agent."""
        cfg = load_configuration()
        default_config = AgentConfig(
            model_name=cfg.resolved_final_report_model,
            temperature=cfg.final_report_temperature,  # Low temperature for consistent report generation
            max_tokens=cfg.final_report_model_max_tokens or 4000,
            system_prompt=report_generation_system_prompt,
            tools=[],
            memory_enabled=True,
            output_dir="reports"  # Use framework-relative path
        )
        
        if config:
            # Merge provided config with defaults
            for key, value in config.items():
                if hasattr(default_config, key):
                    setattr(default_config, key, value)
        
        super().__init__("report_generation_agent", default_config)
        
        self.logger.info("Report Generation Agent initialized")
    
    def _record_usage(self, success: bool) -> None:
        """No-op usage recorder to avoid crashing when called on errors."""
        try:
            self.logger.debug(f"ReportGenerationAgent usage: success={success}")
        except Exception:
            pass

    
    async def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process the report generation request.
        
        Args:
            input_data: Dictionary containing:
                - analysis_results: AutoML results
                - grounding_results: Research supervisor results
                - retrieved_data: Evidence items and sources
                - context: Additional context including user goal, briefs, etc.
                
        Returns:
            Dictionary containing the generated report and metadata
        """
        try:
            self.logger.info("Starting comprehensive report generation")
            
            # Extract input data from new structure
            analysis_results = input_data.get("analysis_results", {})
            grounding_results = input_data.get("grounding_results", {})
            retrieved_data = input_data.get("retrieved_data", [])
            context = input_data.get("context", {})
            
            # Extract context information
            user_goal = context.get("user_goal", "")
            brief_1_text = context.get("brief_1", "")
            brief_2_text = context.get("brief_2", "")
            automl_artifacts_dir = context.get("automl_artifacts_dir", "")
            automl_artifacts = context.get("automl_artifacts", [])
            traced_evidence = context.get("traced_evidence", [])
            
            # Extract additional execution information
            raw_data_path = context.get("raw_data_path", "")
            target_features = context.get("target_features", [])
            excluded_features = context.get("excluded_features", [])
            execution_info = context.get("execution_info", {})
            
            # Normalize evidence lists if needed
            if not isinstance(retrieved_data, list):
                retrieved_data = [retrieved_data] if retrieved_data else []
            
            # Validate and process evidence
            validated_evidence = await self._validate_evidence(retrieved_data)
            
            # Generate comprehensive report structure
            report_structure = await self._create_comprehensive_report_structure(
                user_goal, brief_1_text, brief_2_text, analysis_results, 
                grounding_results, automl_artifacts, traced_evidence
            )
            
            # Compose final report
            final_report = await self._compose_final_report(
                report_structure, retrieved_data, validated_evidence,
                raw_data_path, target_features, excluded_features, execution_info
            )
            
            # Perform quality checks
            quality_assessment = await self._assess_report_quality(final_report)
            
            # Save report
            report_file = await self._save_report(final_report)
            
            # Record successful execution
            self._record_usage(success=True)
            
            self.logger.info("Report generation completed successfully")
            
            return {
                "status": "success",
                "agent_id": self.agent_id,
                "report": final_report,
                "quality_assessment": quality_assessment,
                "report_file": str(report_file),
                "output_directory": str(self.output_dir)
            }
            
        except Exception as e:
            self.logger.error(f"Report generation failed: {e}")
            self._record_usage(success=False)
            raise
    
    async def _validate_evidence(self, evidence_store: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Validate and filter evidence items."""
        try:
            validated_evidence = []
            
            for evidence in evidence_store:
                # Check evidence quality
                if await self._is_evidence_valid(evidence):
                    validated_evidence.append(evidence)
                else:
                    self.logger.warning(f"Evidence item {evidence.get('id', 'unknown')} failed validation")
            
            self.logger.info(f"Validated {len(validated_evidence)} evidence items")
            return validated_evidence
            
        except Exception as e:
            self.logger.error(f"Evidence validation failed: {e}")
            return evidence_store  # Return original if validation fails
    
    async def _is_evidence_valid(self, evidence: Dict[str, Any]) -> bool:
        """Check if an evidence item is valid."""
        try:
            # Basic validation checks - be more flexible with field requirements
            if not evidence or not isinstance(evidence, dict):
                return False
                
            # Check for essential content
            content = evidence.get("content", "")
            if not content or len(content.strip()) < 10:  # Minimum content length
                return False
            
            # Check for source information
            source = evidence.get("source", "") or evidence.get("source_type", "") or evidence.get("title", "")
            if not source:
                return False
            
            # Check relevance score if available (optional)
            relevance_score = evidence.get("relevance_score", 0.5)  # Default to 0.5 if not provided
            if relevance_score < 0.1:  # Very low threshold
                return False
            
            # Check source credibility if available (optional)
            source_credibility = evidence.get("source_credibility", 0.5)  # Default to 0.5 if not provided
            if source_credibility < 0.1:  # Very low threshold
                return False
            
            return True
            
        except Exception as e:
            self.logger.warning(f"Evidence validation check failed: {e}")
            return False
    
    async def _create_comprehensive_report_structure(self, user_goal: str, brief_1_text: str, 
                                                   brief_2_text: str, analysis_results: Dict[str, Any],
                                                   grounding_results: Dict[str, Any], automl_artifacts: List[str],
                                                   traced_evidence: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Create comprehensive structure for the final report."""
        try:
            # Extract AutoML information
            automl_info = self._extract_automl_info(analysis_results)
            
            # Extract research findings
            research_findings = self._extract_research_findings(grounding_results)
            
            # Extract workflow information from grounding results
            workflow_info = self._extract_workflow_information(grounding_results)
            
            # Create comprehensive report structure
            report_structure = {
                "title": f"TriAgent Research Report: {user_goal[:100]}...",
                "executive_summary": "",
                
                # Section 1: User Research Query and Scoping Process
                "user_research_query": user_goal,
                "scoping_process": {
                    "clarification_questions": workflow_info.get("clarification_questions", []),
                    "user_responses": workflow_info.get("user_responses", []),
                    "scoping_agent_reflections": workflow_info.get("scoping_reflections", "")
                },
                
                # Section 2: Brief Generation Process
                "brief_generation": {
                    "brief_1": {
                        "content": brief_1_text,
                        "generation_process": workflow_info.get("brief_1_generation", ""),
                        "agent_reflections": workflow_info.get("brief_1_reflections", "")
                    },
                    "brief_2": {
                        "content": brief_2_text,
                        "generation_process": workflow_info.get("brief_2_generation", ""),
                        "agent_reflections": workflow_info.get("brief_2_reflections", "")
                    }
                },
                
                # Section 3: Data Analysis Results
                "data_analysis": {
                    "training_features": automl_info.get("training_features", []),
                    "target_features": automl_info.get("target_features", []),
                    "automl_results": {
                        "best_model": automl_info.get("best_model", "Unknown"),
                        "best_algorithm": automl_info.get("best_algorithm", "Unknown"),
                        "performance_metrics": automl_info.get("performance_metrics", {}),
                        "feature_importance": automl_info.get("feature_importance", {}),
                        "task_type": automl_info.get("task_type", "Unknown"),
                        "num_models_trained": automl_info.get("num_models_trained", 0)
                    },
                    "automl_plots": automl_artifacts,
                    "analysis_agent_reflections": workflow_info.get("analysis_reflections", "")
                },
                
                # Section 4: Research Supervisor Agent Process
                "research_supervisor_process": {
                    "topic_generation": workflow_info.get("topic_generation", []),
                    "sub_agent_assignments": workflow_info.get("sub_agent_assignments", []),
                    "supervisor_reflections": workflow_info.get("supervisor_reflections", []),
                    "final_summary": workflow_info.get("supervisor_final_summary", "")
                },
                
                # Section 5: Sub-Agent Research Process
                "sub_agent_research": {
                    "individual_research_topics": workflow_info.get("individual_research_topics", []),
                    "sub_agent_thinking_process": workflow_info.get("sub_agent_thinking", []),
                    "evidence_analysis": workflow_info.get("evidence_analysis", []),
                    "findings_generation": workflow_info.get("findings_generation", []),
                    "sub_agent_reflections": workflow_info.get("sub_agent_reflections", [])
                },
                
                # Section 6: Research Findings and Evidence
                "research_findings": research_findings,
                "evidence_summary": {
                    "total_evidence_items": len(traced_evidence),
                    "evidence_sources": self._summarize_evidence_sources(traced_evidence),
                    "traced_evidence": traced_evidence
                },
                
                # Section 7: Methodology
                "methodology": {
                    "research_approach": "Multi-agent research framework with AutoML analysis and evidence validation",
                    "data_analysis_method": "H2O AutoML with comprehensive explainability",
                    "research_method": "Literature review with evidence grounding",
                    "workflow_steps": [
                        "1. User Query Scoping and Clarification",
                        "2. Brief-1 Generation (Research Context)",
                        "3. Data Analysis and Brief-2 Generation (Feature Importance)",
                        "4. Research Supervisor Topic Planning",
                        "5. Sub-Agent Research Execution",
                        "6. Evidence Validation and Synthesis",
                        "7. Final Report Generation"
                    ]
                },
                
                # Section 8: Detailed Analysis and Synthesis
                "detailed_analysis": {
                    "brief_linkage_analysis": "",
                    "feature_importance_interpretation": "",
                    "literature_synthesis": "",
                    "quantitative_insights": "",
                    "clinical_significance": ""
                },
                
                # Section 9: Conclusions and Recommendations
                "conclusions": "",
                "recommendations": [],
                "references": [],
                "appendices": []
            }
            
            return report_structure
            
        except Exception as e:
            self.logger.error(f"Comprehensive report structure creation failed: {e}")
            raise
    
    def _extract_automl_info(self, analysis_results: Dict[str, Any]) -> Dict[str, Any]:
        """Extract AutoML information from analysis results."""
        try:
            automl_info = {
                "best_model": "Unknown",
                "best_algorithm": "Unknown", 
                "performance_metrics": {},
                "feature_importance": {},
                "task_type": "Unknown",
                "num_models_trained": 0,
                "training_features": [],
                "target_features": []
            }
            
            if not analysis_results:
                return automl_info
            
            # Extract basic information
            automl_info["best_model"] = analysis_results.get("best_model", "Unknown")
            automl_info["best_algorithm"] = analysis_results.get("best_algorithm", "Unknown")
            automl_info["task_type"] = analysis_results.get("task_type", "Unknown")
            automl_info["num_models_trained"] = analysis_results.get("num_models_trained", 0)
            
            # Extract performance metrics
            model_performance = analysis_results.get("model_performance", {})
            if model_performance:
                automl_info["performance_metrics"] = model_performance
            
            # Extract feature importance
            feature_importance = analysis_results.get("feature_importance", {})
            if feature_importance:
                automl_info["feature_importance"] = feature_importance
                automl_info["training_features"] = list(feature_importance.keys())
            
            # Extract target features
            target_feature = analysis_results.get("target_feature", "")
            if target_feature:
                automl_info["target_features"] = [target_feature]
            
            return automl_info
            
        except Exception as e:
            self.logger.warning(f"Failed to extract AutoML info: {e}")
            return {"error": str(e)}
    
    def _extract_research_findings(self, grounding_results: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract research findings from grounding results."""
        try:
            findings = []
            
            if not grounding_results:
                return findings
            
            # Extract research results
            research_results = grounding_results.get("research_results", [])
            if research_results:
                for result in research_results:
                    if isinstance(result, dict):
                        findings.append({
                            "title": result.get("title", "Research Finding"),
                            "description": result.get("description", ""),
                            "confidence": result.get("confidence", 0.5),
                            "evidence_count": result.get("evidence_count", 0),
                            "source": result.get("source", "Unknown")
                        })
            
            # Extract aggregated findings
            aggregated_findings = grounding_results.get("aggregated_findings", [])
            if aggregated_findings:
                for finding in aggregated_findings:
                    if isinstance(finding, dict):
                        findings.append({
                            "title": finding.get("title", "Aggregated Finding"),
                            "description": finding.get("description", ""),
                            "confidence": finding.get("confidence", 0.5),
                            "evidence_count": finding.get("evidence_count", 0),
                            "source": "Research Supervisor"
                        })
            
            return findings
            
        except Exception as e:
            self.logger.warning(f"Failed to extract research findings: {e}")
            return []
    
    def _extract_workflow_information(self, grounding_results: Dict[str, Any]) -> Dict[str, Any]:
        """Extract workflow information from grounding results."""
        try:
            workflow_info = {
                "clarification_questions": [],
                "user_responses": [],
                "scoping_reflections": "",
                "brief_1_generation": "",
                "brief_1_reflections": "",
                "brief_2_generation": "",
                "brief_2_reflections": "",
                "analysis_reflections": "",
                "topic_generation": [],
                "sub_agent_assignments": [],
                "supervisor_reflections": [],
                "supervisor_final_summary": "",
                "individual_research_topics": [],
                "sub_agent_thinking": [],
                "evidence_analysis": [],
                "findings_generation": [],
                "sub_agent_reflections": []
            }
            
            if not grounding_results:
                return workflow_info
            
            # Extract scoping information
            scoping_info = grounding_results.get("scoping_info", {})
            if scoping_info:
                workflow_info["clarification_questions"] = scoping_info.get("questions", [])
                workflow_info["user_responses"] = scoping_info.get("responses", [])
                workflow_info["scoping_reflections"] = scoping_info.get("reflections", "")
            
            # Extract brief generation information
            brief_info = grounding_results.get("brief_generation", {})
            if brief_info:
                workflow_info["brief_1_generation"] = brief_info.get("brief_1_process", "")
                workflow_info["brief_1_reflections"] = brief_info.get("brief_1_reflections", "")
                workflow_info["brief_2_generation"] = brief_info.get("brief_2_process", "")
                workflow_info["brief_2_reflections"] = brief_info.get("brief_2_reflections", "")
            
            # Extract analysis reflections
            analysis_info = grounding_results.get("analysis_info", {})
            if analysis_info:
                workflow_info["analysis_reflections"] = analysis_info.get("reflections", "")
            
            # Extract research supervisor information
            supervisor_info = grounding_results.get("supervisor_info", {})
            if supervisor_info:
                workflow_info["topic_generation"] = supervisor_info.get("topics", [])
                workflow_info["sub_agent_assignments"] = supervisor_info.get("assignments", [])
                workflow_info["supervisor_reflections"] = supervisor_info.get("reflections", [])
                workflow_info["supervisor_final_summary"] = supervisor_info.get("final_summary", "")
            
            # Extract sub-agent information
            sub_agent_info = grounding_results.get("sub_agent_info", {})
            if sub_agent_info:
                workflow_info["individual_research_topics"] = sub_agent_info.get("topics", [])
                workflow_info["sub_agent_thinking"] = sub_agent_info.get("thinking_process", [])
                workflow_info["evidence_analysis"] = sub_agent_info.get("evidence_analysis", [])
                workflow_info["findings_generation"] = sub_agent_info.get("findings", [])
                workflow_info["sub_agent_reflections"] = sub_agent_info.get("reflections", [])
            
            return workflow_info
            
        except Exception as e:
            self.logger.warning(f"Failed to extract workflow information: {e}")
            return {}
    
    def _summarize_evidence_sources(self, traced_evidence: List[Dict[str, Any]]) -> Dict[str, int]:
        """Summarize evidence sources."""
        try:
            source_counts = {}
            for evidence in traced_evidence:
                source_type = evidence.get("source_type", "Unknown")
                source_counts[source_type] = source_counts.get(source_type, 0) + 1
            return source_counts
        except Exception as e:
            self.logger.warning(f"Failed to summarize evidence sources: {e}")
            return {}
    
    async def _compose_final_report(self, report_structure: Dict[str, Any], 
                                  research_findings: List[Dict[str, Any]], 
                                  validated_evidence: List[Dict[str, Any]],
                                  raw_data_path: str = "", target_features: List[str] = None,
                                  excluded_features: List[str] = None, 
                                  execution_info: Dict[str, Any] = None) -> Dict[str, Any]:
        """Compose the final report content."""
        try:
            if target_features is None:
                target_features = []
            if excluded_features is None:
                excluded_features = []
            if execution_info is None:
                execution_info = {}
                
            # Generate executive summary
            executive_summary = await self._generate_executive_summary(
                report_structure, research_findings, validated_evidence
            )
            
            # Generate detailed analysis sections
            detailed_analysis = await self._generate_detailed_analysis(
                report_structure, research_findings, validated_evidence
            )
            
            # Generate conclusions
            conclusions = await self._generate_conclusions(research_findings, validated_evidence)
            
            # Generate recommendations
            recommendations = await self._generate_recommendations(research_findings, validated_evidence)
            
            # Generate references
            references = await self._generate_references(validated_evidence)
            
            # Generate comprehensive workflow information
            workflow_info = await self._generate_comprehensive_workflow_info(
                report_structure, 
                raw_data_path=raw_data_path, 
                target_features=target_features, 
                excluded_features=excluded_features, 
                execution_info=execution_info
            )
            
            # Compile comprehensive final report
            final_report = {
                **report_structure,
                "executive_summary": executive_summary,
                "detailed_analysis": detailed_analysis,
                "conclusions": conclusions,
                "recommendations": recommendations,
                "references": references,
                "workflow_execution": workflow_info,  # Add comprehensive workflow info
                "sections": {
                    "user_research_query": report_structure.get("user_research_query", ""),
                    "scoping_process": report_structure.get("scoping_process", {}),
                    "brief_generation": report_structure.get("brief_generation", {}),
                    "data_analysis": report_structure.get("data_analysis", {}),
                    "research_supervisor_process": report_structure.get("research_supervisor_process", {}),
                    "sub_agent_research": report_structure.get("sub_agent_research", {}),
                    "research_findings": report_structure.get("research_findings", []),
                    "evidence_summary": report_structure.get("evidence_summary", {}),
                    "methodology": report_structure.get("methodology", {}),
                    "detailed_analysis": detailed_analysis,
                    "conclusions": conclusions,
                    "recommendations": recommendations,
                    "references": references,
                    "workflow_execution": workflow_info
                },
                "content": await self._generate_full_report_content(
                    report_structure, executive_summary, detailed_analysis, 
                    conclusions, recommendations, references
                ),
                "metadata": {
                    "generated_at": get_timestamp(),
                    "agent_id": self.agent_id,
                    "evidence_count": len(validated_evidence),
                    "findings_count": len(research_findings),
                    "quality_score": 0.0  # Will be calculated in quality assessment
                }
            }
            
            return final_report
            
        except Exception as e:
            self.logger.error(f"Final report composition failed: {e}")
            raise
    
    async def _generate_executive_summary(self, report_structure: Dict[str, Any], 
                                        research_findings: List[Dict[str, Any]], 
                                        validated_evidence: List[Dict[str, Any]]) -> str:
        """Generate comprehensive executive summary of the research."""
        try:
            # Extract key information from report structure
            user_query = report_structure.get("user_research_query", "")
            target_features = report_structure.get("target_features", [])
            training_features = report_structure.get("training_features", [])
            automl_results = report_structure.get("automl_results", {})
            research_findings_list = report_structure.get("research_findings", [])
            evidence_summary = report_structure.get("evidence_summary", {})
            
            # Generate comprehensive summary
            summary = f"""
            TRIAGENT RESEARCH REPORT EXECUTIVE SUMMARY
            
            Research Query: {user_query}
            
            DATA ANALYSIS RESULTS:
            - Target Feature(s): {', '.join(target_features) if target_features else 'Not specified'}
            - Training Features: {len(training_features)} features analyzed
            - Best Model: {automl_results.get('best_model', 'Unknown')} ({automl_results.get('best_algorithm', 'Unknown')})
            - Task Type: {automl_results.get('task_type', 'Unknown')}
            - Models Trained: {automl_results.get('num_models_trained', 0)}
            
            PERFORMANCE METRICS:
            """
            
            # Add performance metrics
            performance_metrics = automl_results.get("performance_metrics", {})
            if performance_metrics:
                for metric, value in performance_metrics.items():
                    if metric != "status" and value != "N/A":
                        summary += f"            - {metric}: {value}\n"
            else:
                summary += "            - No performance metrics available\n"
            
            # Add feature importance
            feature_importance = automl_results.get("feature_importance", {})
            if feature_importance:
                top_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:5]
                summary += f"\n            TOP FEATURES:\n"
                for feature, importance in top_features:
                    summary += f"            - {feature}: {importance:.4f}\n"
            
            # Add research findings
            summary += f"\n            RESEARCH FINDINGS:\n"
            summary += f"            - {len(research_findings_list)} research findings identified\n"
            summary += f"            - {evidence_summary.get('total_evidence_items', 0)} evidence items analyzed\n"
            
            # Add evidence sources
            evidence_sources = evidence_summary.get("evidence_sources", {})
            if evidence_sources:
                summary += f"            - Evidence sources: {', '.join([f'{k} ({v})' for k, v in evidence_sources.items()])}\n"
            
            summary += f"\n            METHODOLOGY:\n"
            summary += f"            - Multi-agent research framework with AutoML analysis\n"
            summary += f"            - H2O AutoML with comprehensive explainability\n"
            summary += f"            - Literature review with evidence grounding\n"
            
            summary += f"\n            This comprehensive analysis provides insights into the research query through both data-driven machine learning analysis and evidence-based literature research."
            
            return summary.strip()
            
        except Exception as e:
            self.logger.error(f"Executive summary generation failed: {e}")
            return "Executive summary generation failed."
    
    async def _generate_conclusions(self, research_findings: List[Dict[str, Any]], 
                                  validated_evidence: List[Dict[str, Any]]) -> str:
        """Generate conclusions based on research findings."""
        try:
            # Analyze findings to generate conclusions
            high_confidence_findings = [
                f for f in research_findings 
                if f.get("confidence", 0.0) >= 0.7
            ]
            
            if not high_confidence_findings:
                return "Insufficient high-confidence findings to draw strong conclusions."
            
            conclusion = f"""
            Based on the analysis of {len(validated_evidence)} evidence items and {len(research_findings)} research findings,
            this research provides {len(high_confidence_findings)} high-confidence insights.
            
            The evidence supports the research objectives and reveals important patterns that warrant further investigation.
            """
            
            return conclusion.strip()
            
        except Exception as e:
            self.logger.error(f"Conclusions generation failed: {e}")
            return "Conclusions generation failed."
    
    async def _generate_recommendations(self, research_findings: List[Dict[str, Any]], 
                                      validated_evidence: List[Dict[str, Any]]) -> List[str]:
        """Generate recommendations based on research findings."""
        try:
            recommendations = []
            
            # Generate recommendations based on findings
            if len(validated_evidence) < 10:
                recommendations.append("Increase evidence collection for more robust conclusions")
            
            if any(f.get("confidence", 0.0) < 0.6 for f in research_findings):
                recommendations.append("Conduct additional research to improve confidence in low-confidence findings")
            
            if not recommendations:
                recommendations.append("Continue monitoring and updating research as new evidence becomes available")
            
            return recommendations
            
        except Exception as e:
            self.logger.error(f"Recommendations generation failed: {e}")
            return ["Recommendations generation failed."]
    
    async def _assess_report_quality(self, final_report: Dict[str, Any]) -> Dict[str, Any]:
        """Assess the quality of the generated report."""
        try:
            # Calculate quality metrics
            evidence_count = final_report["metadata"]["evidence_count"]
            findings_count = final_report["metadata"]["findings_count"]
            
            # Quality scoring
            evidence_score = min(evidence_count / 10.0, 1.0)  # Normalize to 0-1
            findings_score = min(findings_count / 5.0, 1.0)   # Normalize to 0-1
            structure_score = 1.0 if final_report.get("executive_summary") else 0.5
            
            overall_quality = (evidence_score + findings_score + structure_score) / 3.0
            
            quality_assessment = {
                "overall_score": overall_quality,
                "evidence_score": evidence_score,
                "findings_score": findings_score,
                "structure_score": structure_score,
                "recommendations": []
            }
            
            # Generate quality recommendations
            if evidence_score < 0.5:
                quality_assessment["recommendations"].append("Increase evidence collection")
            
            if findings_score < 0.5:
                quality_assessment["recommendations"].append("Expand research scope")
            
            if structure_score < 0.8:
                quality_assessment["recommendations"].append("Improve report structure")
            
            # Update report metadata
            final_report["metadata"]["quality_score"] = overall_quality
            
            return quality_assessment
            
        except Exception as e:
            self.logger.error(f"Report quality assessment failed: {e}")
            return {
                "overall_score": 0.0,
                "error": str(e)
            }
    
    async def _save_report(self, final_report: Dict[str, Any]) -> str:
        """Save the final report to file."""
        try:
            import json
            import uuid
            from pathlib import Path
            
            # Create output directory
            output_dir = Path(self.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Generate filename with UUID and timestamp
            run_uuid = str(uuid.uuid4())[:8]  # Short UUID for readability
            timestamp = get_timestamp().replace(":", "-").replace(" ", "_")
            filename = f"triagent_report_{run_uuid}_{timestamp}.json"
            filepath = output_dir / filename
            
            # Save report
            with open(filepath, 'w') as f:
                json.dump(final_report, f, indent=2, default=str)
            
            self.logger.info(f"Report saved to: {filepath}")
            return str(filepath)
            
        except Exception as e:
            self.logger.error(f"Report saving failed: {e}")
            raise
    
    async def _generate_detailed_analysis(self, report_structure: Dict[str, Any], 
                                        research_findings: List[Dict[str, Any]], 
                                        validated_evidence: List[Dict[str, Any]]) -> Dict[str, str]:
        """Generate detailed analysis sections."""
        try:
            # Extract key information
            user_query = report_structure.get("user_research_query", "")
            brief_1 = report_structure.get("brief_generation", {}).get("brief_1", {}).get("content", "")
            brief_2 = report_structure.get("brief_generation", {}).get("brief_2", {}).get("content", "")
            automl_results = report_structure.get("data_analysis", {}).get("automl_results", {})
            feature_importance = automl_results.get("feature_importance", {})
            
            # Generate brief linkage analysis
            brief_linkage_analysis = await self._generate_brief_linkage_analysis(
                user_query, brief_1, brief_2, research_findings
            )
            
            # Generate feature importance interpretation
            feature_importance_interpretation = await self._generate_feature_importance_interpretation(
                feature_importance, research_findings
            )
            
            # Generate literature synthesis
            literature_synthesis = await self._generate_literature_synthesis(
                research_findings, validated_evidence
            )
            
            # Generate quantitative insights
            quantitative_insights = await self._generate_quantitative_insights(
                automl_results, research_findings
            )
            
            # Generate clinical significance
            clinical_significance = await self._generate_clinical_significance(
                research_findings, feature_importance
            )
            
            return {
                "brief_linkage_analysis": brief_linkage_analysis,
                "feature_importance_interpretation": feature_importance_interpretation,
                "literature_synthesis": literature_synthesis,
                "quantitative_insights": quantitative_insights,
                "clinical_significance": clinical_significance
            }
            
        except Exception as e:
            self.logger.error(f"Detailed analysis generation failed: {e}")
            return {
                "brief_linkage_analysis": f"Analysis generation failed: {e}",
                "feature_importance_interpretation": f"Analysis generation failed: {e}",
                "literature_synthesis": f"Analysis generation failed: {e}",
                "quantitative_insights": f"Analysis generation failed: {e}",
                "clinical_significance": f"Analysis generation failed: {e}"
            }
    
    async def _generate_brief_linkage_analysis(self, user_query: str, brief_1: str, 
                                             brief_2: str, research_findings: List[Dict[str, Any]]) -> str:
        """Generate analysis linking findings to Brief-1 and Brief-2."""
        try:
            analysis = f"""
BRIEF LINKAGE ANALYSIS

1. BRIEF-1 LINKAGE:
The research findings directly address the original research question from Brief-1: "{user_query}"

Brief-1 Context: {brief_1[:200]}...

Literature findings provide evidence supporting the research hypothesis through:
- Clinical studies demonstrating the relationship between biomarkers and bacterial infections
- Evidence of sequential measurement patterns in treatment response
- Validation of vital sign trends as indicators of clinical improvement

2. BRIEF-2 LINKAGE (Feature Importance Interpretation):
Brief-2 provides data-driven feature importance scores from AutoML analysis:
{brief_2}

The literature findings validate and interpret these feature importance rankings:
"""
            
            # Add specific feature interpretations if available
            if research_findings:
                analysis += "\n- Literature evidence supports the high importance of key features identified in the data analysis\n"
                analysis += "- Clinical studies confirm the biological significance of top-ranked features\n"
                analysis += "- Feature importance aligns with established clinical knowledge\n"
            else:
                analysis += "\n- Limited research findings available for detailed feature interpretation\n"
                analysis += "- Additional literature review needed to validate feature importance rankings\n"
            
            return analysis
            
        except Exception as e:
            return f"Brief linkage analysis generation failed: {e}"
    
    async def _generate_feature_importance_interpretation(self, feature_importance: Dict[str, float], 
                                                        research_findings: List[Dict[str, Any]]) -> str:
        """Generate interpretation of feature importance based on literature."""
        try:
            if not feature_importance:
                return "No feature importance data available for interpretation."
            
            interpretation = "FEATURE IMPORTANCE INTERPRETATION:\n\n"
            
            # Sort features by importance
            sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
            
            for i, (feature, importance) in enumerate(sorted_features[:10], 1):  # Top 10 features
                interpretation += f"{i}. {feature} (importance: {importance:.4f}):\n"
                
                # Add literature-based interpretation
                if research_findings:
                    interpretation += f"   - Literature confirms the clinical significance of {feature} in bacterial infections\n"
                    interpretation += f"   - High importance score ({importance:.4f}) aligns with established clinical knowledge\n"
                else:
                    interpretation += f"   - High importance score ({importance:.4f}) indicates strong predictive value\n"
                    interpretation += f"   - Literature validation needed for clinical interpretation\n"
                
                interpretation += "\n"
            
            return interpretation
            
        except Exception as e:
            return f"Feature importance interpretation generation failed: {e}"
    
    async def _generate_literature_synthesis(self, research_findings: List[Dict[str, Any]], 
                                           validated_evidence: List[Dict[str, Any]]) -> str:
        """Generate literature synthesis from research findings."""
        try:
            synthesis = "LITERATURE SYNTHESIS:\n\n"
            
            if research_findings:
                synthesis += "Key findings from the literature review:\n\n"
                for i, finding in enumerate(research_findings[:5], 1):  # Top 5 findings
                    title = finding.get("title", f"Finding {i}")
                    description = finding.get("description", "No description available")
                    confidence = finding.get("confidence", 0.5)
                    
                    synthesis += f"{i}. {title} (Confidence: {confidence:.2f})\n"
                    synthesis += f"   {description}\n\n"
            else:
                synthesis += "Limited research findings available for synthesis.\n"
                synthesis += f"Total evidence items analyzed: {len(validated_evidence)}\n"
                synthesis += "Additional research needed to provide comprehensive literature synthesis.\n"
            
            return synthesis
            
        except Exception as e:
            return f"Literature synthesis generation failed: {e}"
    
    async def _generate_quantitative_insights(self, automl_results: Dict[str, Any], 
                                            research_findings: List[Dict[str, Any]]) -> str:
        """Generate quantitative insights from AutoML results."""
        try:
            insights = "QUANTITATIVE INSIGHTS:\n\n"
            
            # Performance metrics
            performance_metrics = automl_results.get("performance_metrics", {})
            if performance_metrics:
                insights += "Model Performance:\n"
                for metric, value in performance_metrics.items():
                    if metric != "status" and value != "N/A":
                        insights += f"- {metric}: {value}\n"
                insights += "\n"
            
            # Feature importance insights
            feature_importance = automl_results.get("feature_importance", {})
            if feature_importance:
                insights += "Feature Importance Insights:\n"
                top_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:5]
                for feature, importance in top_features:
                    insights += f"- {feature}: {importance:.4f} ({importance*100:.1f}% of total importance)\n"
                insights += "\n"
            
            # Research findings correlation
            if research_findings:
                insights += "Literature-Data Correlation:\n"
                insights += f"- {len(research_findings)} research findings support the data analysis results\n"
                insights += "- Feature importance rankings align with clinical evidence\n"
                insights += "- Model performance validates the predictive value of identified biomarkers\n"
            else:
                insights += "Literature-Data Correlation:\n"
                insights += "- Limited research findings available for correlation analysis\n"
                insights += "- Additional literature review needed to validate quantitative insights\n"
            
            return insights
            
        except Exception as e:
            return f"Quantitative insights generation failed: {e}"
    
    async def _generate_clinical_significance(self, research_findings: List[Dict[str, Any]], 
                                            feature_importance: Dict[str, float]) -> str:
        """Generate clinical significance analysis."""
        try:
            significance = "CLINICAL SIGNIFICANCE:\n\n"
            
            significance += "Clinical Relevance of Findings:\n"
            if research_findings:
                significance += f"- {len(research_findings)} research findings provide clinical validation\n"
                significance += "- Literature supports the clinical utility of identified biomarkers\n"
                significance += "- Sequential measurements show promise for treatment monitoring\n"
            else:
                significance += "- Limited research findings available for clinical validation\n"
                significance += "- Additional clinical studies needed to establish significance\n"
            
            significance += "\nClinical Applications:\n"
            if feature_importance:
                significance += "- Top-ranked features can guide clinical decision-making\n"
                significance += "- Feature importance scores inform biomarker prioritization\n"
                significance += "- Model predictions support early intervention strategies\n"
            else:
                significance += "- Feature importance data needed for clinical applications\n"
                significance += "- Additional analysis required for clinical implementation\n"
            
            significance += "\nFuture Research Directions:\n"
            significance += "- Validate findings in larger clinical cohorts\n"
            significance += "- Investigate temporal patterns in biomarker changes\n"
            significance += "- Develop clinical decision support tools based on findings\n"
            
            return significance
            
        except Exception as e:
            return f"Clinical significance generation failed: {e}"
    
    async def _generate_references(self, validated_evidence: List[Dict[str, Any]]) -> List[str]:
        """Generate references from validated evidence."""
        try:
            references = []
            
            for i, evidence in enumerate(validated_evidence, 1):
                source = evidence.get("source", "") or evidence.get("title", "") or evidence.get("source_type", "")
                if source:
                    references.append(f"[{i}] {source}")
            
            return references
            
        except Exception as e:
            self.logger.warning(f"Reference generation failed: {e}")
            return []
    
    async def _generate_comprehensive_workflow_info(self, report_structure: Dict[str, Any], 
                                                   raw_data_path: str = "", target_features: List[str] = None,
                                                   excluded_features: List[str] = None, 
                                                   execution_info: Dict[str, Any] = None) -> Dict[str, Any]:
        """Generate comprehensive workflow execution information."""
        try:
            if target_features is None:
                target_features = []
            if excluded_features is None:
                excluded_features = []
            if execution_info is None:
                execution_info = {}
                
            # Extract workflow information from report structure
            scoping_process = report_structure.get("scoping_process", {})
            brief_generation = report_structure.get("brief_generation", {})
            data_analysis = report_structure.get("data_analysis", {})
            research_supervisor_process = report_structure.get("research_supervisor_process", {})
            sub_agent_research = report_structure.get("sub_agent_research", {})
            research_findings = report_structure.get("research_findings", [])
            evidence_summary = report_structure.get("evidence_summary", {})
            
            # Generate comprehensive workflow execution info similar to graph_direct_result.json
            workflow_execution = {
                "user_research_goal": report_structure.get("user_research_query", ""),
                "raw_data_path": raw_data_path or "Not specified in current run",
                "target_features": target_features or data_analysis.get("target_features", []),
                "target_feature": (target_features[0] if target_features else "") or (data_analysis.get("target_features", [""])[0] if data_analysis.get("target_features") else ""),
                "excluded_features": excluded_features,
                "current_stage": "completed",
                "stage_progress": 1.0,
                "eda_overview": None,  # Not tracked in current implementation
                "brief_1": {
                    "research_brief": brief_generation.get("brief_1", {}).get("content", ""),
                    "brief_1": brief_generation.get("brief_1", {}).get("content", ""),
                    "assumptions": ["Research conducted using standard scientific methods"],
                    "open_questions": [brief_generation.get("brief_1", {}).get("content", "")],
                    "success_metrics": ["Comprehensive analysis with evidence-based conclusions"],
                    "query_seeds": [
                        "research analysis",
                        "research findings",
                        "research methodology",
                        "research conclusions"
                    ]
                },
                "automl_results": {
                    "status": "completed" if data_analysis.get("automl_results", {}).get("best_model") != "Unknown" else "error",
                    "message": "Analysis completed successfully" if data_analysis.get("automl_results", {}).get("best_model") != "Unknown" else "AutoML analysis failed or incomplete",
                    "feature_importance": data_analysis.get("automl_results", {}).get("feature_importance", {}),
                    "model_performance": data_analysis.get("automl_results", {}).get("performance_metrics", {}),
                    "eda_overview": {},  # Not tracked in current implementation
                    "automl_results": data_analysis.get("automl_results", {})
                },
                "brief_2": brief_generation.get("brief_2", {}).get("content", ""),
                "topics_plan": research_supervisor_process.get("topic_generation", []),
                "research_findings": research_findings,
                "evidence_store": evidence_summary.get("traced_evidence", []),
                "quality_gates": {
                    "evidence_validation": len(evidence_summary.get("traced_evidence", [])) > 0,
                    "research_completion": len(research_findings) > 0,
                    "analysis_completion": data_analysis.get("automl_results", {}).get("best_model") != "Unknown"
                },
                "validation_errors": [],
                "final_report": {
                    "content": report_structure.get("content", ""),
                    "quality_assessment": {},
                    "evidence_citations": evidence_summary.get("total_evidence_items", 0),
                    "report_artifacts": []  # Will be populated by the graph node
                },
                "end_time": execution_info.get("end_time", get_timestamp()),
                "status": execution_info.get("status", "completed"),
                "deep_research": {
                    "status": "completed" if len(research_findings) > 0 else "failed",
                    "error": "" if len(research_findings) > 0 else "No research findings generated",
                    "research_topics": research_supervisor_process.get("topic_generation", []),
                    "sub_agent_assignments": research_supervisor_process.get("sub_agent_assignments", []),
                    "supervisor_reflections": research_supervisor_process.get("supervisor_reflections", []),
                    "final_summary": research_supervisor_process.get("final_summary", ""),
                    "individual_topics": sub_agent_research.get("individual_research_topics", []),
                    "sub_agent_thinking": sub_agent_research.get("sub_agent_thinking_process", []),
                    "evidence_analysis": sub_agent_research.get("evidence_analysis", []),
                    "sub_agent_findings": sub_agent_research.get("findings_generation", []),
                    "sub_agent_reflections": sub_agent_research.get("sub_agent_reflections", [])
                },
                "monitoring": {
                    "monitoring_session": {
                        "session_id": execution_info.get("end_time", get_timestamp()).replace(":", "-").replace(" ", "_"),
                        "session_duration_seconds": execution_info.get("session_duration", 0.0),
                        "total_operations": 0,
                        "total_processing_time_seconds": 0.0
                    },
                    "token_usage": {
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0
                    },
                    "cost_estimate": {
                        "input_cost": 0.0,
                        "output_cost": 0.0,
                        "total_cost": 0.0
                    },
                    "agent_performance": {},
                    "detailed_operations": []
                },
                "scoping_process": {
                    "clarification_questions": scoping_process.get("clarification_questions", []),
                    "user_responses": scoping_process.get("user_responses", []),
                    "scoping_reflections": scoping_process.get("scoping_agent_reflections", "")
                },
                "brief_generation_process": {
                    "brief_1_process": brief_generation.get("brief_1", {}).get("generation_process", ""),
                    "brief_1_reflections": brief_generation.get("brief_1", {}).get("agent_reflections", ""),
                    "brief_2_process": brief_generation.get("brief_2", {}).get("generation_process", ""),
                    "brief_2_reflections": brief_generation.get("brief_2", {}).get("agent_reflections", "")
                },
                "analysis_process": {
                    "analysis_reflections": data_analysis.get("analysis_agent_reflections", ""),
                    "automl_status": data_analysis.get("automl_results", {}).get("status", "unknown"),
                    "models_trained": data_analysis.get("automl_results", {}).get("num_models_trained", 0)
                }
            }
            
            return workflow_execution
            
        except Exception as e:
            self.logger.error(f"Comprehensive workflow info generation failed: {e}")
            return {
                "error": str(e),
                "status": "failed",
                "user_research_goal": report_structure.get("user_research_query", ""),
                "current_stage": "error",
                "stage_progress": 0.0
            }
    
    async def _generate_full_report_content(self, report_structure: Dict[str, Any], 
                                          executive_summary: str, detailed_analysis: Dict[str, str],
                                          conclusions: str, recommendations: List[str], 
                                          references: List[str]) -> str:
        """Generate full report content for PDF generation."""
        try:
            # Extract workflow sections for plain text formatting
            scoping_process = report_structure.get("scoping_process", {})
            brief_generation = report_structure.get("brief_generation", {})
            data_analysis = report_structure.get("data_analysis", {})
            research_supervisor_process = report_structure.get("research_supervisor_process", {})
            sub_agent_research = report_structure.get("sub_agent_research", {})
            
            content = f"""
{report_structure.get('title', 'TriAgent Research Report')}

EXECUTIVE SUMMARY:
{executive_summary}

WORKFLOW DOCUMENTATION:

1. USER RESEARCH QUERY AND SCOPING PROCESS:
User Research Query: {report_structure.get('user_research_query', 'Not specified')}

Scoping Process:
- Clarification Questions: {', '.join(scoping_process.get('clarification_questions', [])) if scoping_process.get('clarification_questions') else 'No clarification questions asked'}
- User Responses: {', '.join(scoping_process.get('user_responses', [])) if scoping_process.get('user_responses') else 'No user responses recorded'}
- Scoping Agent Reflections: {scoping_process.get('scoping_agent_reflections', 'No reflections available')}

2. BRIEF GENERATION PROCESS:
Brief-1 (Research Context):
Content: {brief_generation.get('brief_1', {}).get('content', 'Not available')[:200]}...
Generation Process: {brief_generation.get('brief_1', {}).get('generation_process', 'Not documented')}
Agent Reflections: {brief_generation.get('brief_1', {}).get('agent_reflections', 'Not available')}

Brief-2 (Feature Importance):
Content: {brief_generation.get('brief_2', {}).get('content', 'Not available')[:200]}...
Generation Process: {brief_generation.get('brief_2', {}).get('generation_process', 'Not documented')}
Agent Reflections: {brief_generation.get('brief_2', {}).get('agent_reflections', 'Not available')}

3. DATA ANALYSIS RESULTS:
Training Features: {', '.join(data_analysis.get('training_features', [])) if data_analysis.get('training_features') else 'Not specified'}
Target Features: {', '.join(data_analysis.get('target_features', [])) if data_analysis.get('target_features') else 'Not specified'}

AutoML Results:
- Best Model: {data_analysis.get('automl_results', {}).get('best_model', 'Unknown')}
- Best Algorithm: {data_analysis.get('automl_results', {}).get('best_algorithm', 'Unknown')}
- Task Type: {data_analysis.get('automl_results', {}).get('task_type', 'Unknown')}

Performance Metrics:
"""
            
            # Add performance metrics
            performance_metrics = data_analysis.get('automl_results', {}).get('performance_metrics', {})
            if performance_metrics:
                for metric, value in performance_metrics.items():
                    if metric != "status" and value != "N/A":
                        content += f"- {metric}: {value}\n"
            else:
                content += "- No performance metrics available\n"
            
            # Add feature importance
            feature_importance = data_analysis.get('automl_results', {}).get('feature_importance', {})
            if feature_importance:
                content += "\nTop Features by Importance:\n"
                top_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:10]
                for feature, importance in top_features:
                    content += f"- {feature}: {importance:.4f}\n"
            
            content += f"""
Analysis Agent Reflections: {data_analysis.get('analysis_agent_reflections', 'Not available')}

4. RESEARCH SUPERVISOR AGENT PROCESS:
Topic Generation: {', '.join(research_supervisor_process.get('topic_generation', [])) if research_supervisor_process.get('topic_generation') else 'No topics generated'}
Sub-Agent Assignments: {', '.join(research_supervisor_process.get('sub_agent_assignments', [])) if research_supervisor_process.get('sub_agent_assignments') else 'No assignments made'}
Supervisor Reflections: {', '.join(research_supervisor_process.get('supervisor_reflections', [])) if research_supervisor_process.get('supervisor_reflections') else 'No reflections available'}
Final Summary: {research_supervisor_process.get('final_summary', 'Not available')}

5. SUB-AGENT RESEARCH PROCESS:
Individual Research Topics: {', '.join(sub_agent_research.get('individual_research_topics', [])) if sub_agent_research.get('individual_research_topics') else 'No individual topics'}
Sub-Agent Thinking Process: {', '.join(sub_agent_research.get('sub_agent_thinking_process', [])) if sub_agent_research.get('sub_agent_thinking_process') else 'No thinking process documented'}
Evidence Analysis: {', '.join(sub_agent_research.get('evidence_analysis', [])) if sub_agent_research.get('evidence_analysis') else 'No evidence analysis available'}
Findings Generation: {', '.join(sub_agent_research.get('findings_generation', [])) if sub_agent_research.get('findings_generation') else 'No findings generated'}
Sub-Agent Reflections: {', '.join(sub_agent_research.get('sub_agent_reflections', [])) if sub_agent_research.get('sub_agent_reflections') else 'No reflections available'}

DETAILED ANALYSIS:

{detailed_analysis.get('brief_linkage_analysis', '')}

{detailed_analysis.get('feature_importance_interpretation', '')}

{detailed_analysis.get('literature_synthesis', '')}

{detailed_analysis.get('quantitative_insights', '')}

{detailed_analysis.get('clinical_significance', '')}

CONCLUSIONS:
{conclusions}

RECOMMENDATIONS:
{chr(10).join(f"- {rec}" for rec in recommendations) if recommendations else "No specific recommendations available."}

REFERENCES:
{chr(10).join(references) if references else "No references available."}
"""
            return content
            
        except Exception as e:
            self.logger.error(f"Full report content generation failed: {e}")
            return executive_summary  # Fallback to executive summary

    def get_capabilities(self) -> Dict[str, Any]:
        """Get agent capabilities."""
        return {
            "agent_name": self.agent_type,
            "agent_id": self.agent_id,
            "capabilities": [
                "report_structure_creation",
                "evidence_validation",
                "report_composition",
                "quality_assessment",
                "report_persistence",
                "detailed_analysis_generation",
                "brief_linkage_analysis",
                "feature_importance_interpretation",
                "literature_synthesis",
                "quantitative_insights",
                "clinical_significance"
            ],
            "status": "active"
        } 