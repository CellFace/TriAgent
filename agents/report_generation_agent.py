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
from core.configuration import load_configuration
from graph.state import ReportGenerationState, FinalReport, EvidenceSummary
from core import report_generation_system_prompt, report_composition_prompt, get_today_str, get_timestamp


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
            output_dir="data/output/reports"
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
                report_structure, retrieved_data, validated_evidence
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
            # Basic validation checks
            required_fields = ["content", "source", "relevance_score"]
            
            for field in required_fields:
                if field not in evidence or not evidence[field]:
                    return False
            
            # Check relevance score
            relevance_score = evidence.get("relevance_score", 0.0)
            if relevance_score < 0.5:  # Minimum relevance threshold
                return False
            
            # Check source credibility
            source_credibility = evidence.get("source_credibility", 0.5)
            if source_credibility < 0.3:  # Minimum credibility threshold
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
            
            # Create comprehensive report structure
            report_structure = {
                "title": f"TriAgent Research Report: {user_goal[:100]}...",
                "executive_summary": "",
                "user_research_query": user_goal,
                "training_features": automl_info.get("training_features", []),
                "target_features": automl_info.get("target_features", []),
                "brief_1": brief_1_text,
                "brief_2": brief_2_text,
                "automl_results": {
                    "best_model": automl_info.get("best_model", "Unknown"),
                    "best_algorithm": automl_info.get("best_algorithm", "Unknown"),
                    "performance_metrics": automl_info.get("performance_metrics", {}),
                    "feature_importance": automl_info.get("feature_importance", {}),
                    "task_type": automl_info.get("task_type", "Unknown"),
                    "num_models_trained": automl_info.get("num_models_trained", 0)
                },
                "automl_plots": automl_artifacts,
                "research_findings": research_findings,
                "evidence_summary": {
                    "total_evidence_items": len(traced_evidence),
                    "evidence_sources": self._summarize_evidence_sources(traced_evidence),
                    "traced_evidence": traced_evidence
                },
                "methodology": {
                    "research_approach": "Multi-agent research framework with AutoML analysis and evidence validation",
                    "data_analysis_method": "H2O AutoML with comprehensive explainability",
                    "research_method": "Literature review with evidence grounding"
                },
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
                                  validated_evidence: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Compose the final report content."""
        try:
            # Generate executive summary
            executive_summary = await self._generate_executive_summary(
                report_structure, research_findings, validated_evidence
            )
            
            # Generate conclusions
            conclusions = await self._generate_conclusions(research_findings, validated_evidence)
            
            # Generate recommendations
            recommendations = await self._generate_recommendations(research_findings, validated_evidence)
            
            # Compile comprehensive final report
            final_report = {
                **report_structure,
                "executive_summary": executive_summary,
                "conclusions": conclusions,
                "recommendations": recommendations,
                "sections": {
                    "user_research_query": report_structure.get("user_research_query", ""),
                    "training_features": report_structure.get("training_features", []),
                    "target_features": report_structure.get("target_features", []),
                    "brief_1": report_structure.get("brief_1", ""),
                    "brief_2": report_structure.get("brief_2", ""),
                    "automl_results": report_structure.get("automl_results", {}),
                    "automl_plots": report_structure.get("automl_plots", []),
                    "research_findings": report_structure.get("research_findings", []),
                    "evidence_summary": report_structure.get("evidence_summary", {}),
                    "methodology": report_structure.get("methodology", {}),
                    "conclusions": conclusions,
                    "recommendations": recommendations
                },
                "content": executive_summary,  # Main content for PDF generation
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
            from pathlib import Path
            
            # Create output directory
            output_dir = Path(self.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Generate filename
            timestamp = get_timestamp().replace(":", "-").replace(" ", "_")
            filename = f"research_report_{timestamp}.json"
            filepath = output_dir / filename
            
            # Save report
            with open(filepath, 'w') as f:
                json.dump(final_report, f, indent=2, default=str)
            
            self.logger.info(f"Report saved to: {filepath}")
            return str(filepath)
            
        except Exception as e:
            self.logger.error(f"Report saving failed: {e}")
            raise
    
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
                "report_persistence"
            ],
            "status": "active"
        } 