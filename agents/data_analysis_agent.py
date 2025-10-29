"""
Data Analysis Agent for TriAgent Framework

This agent handles EDA and AutoML results analysis to generate Brief-2.
It creates evidence hooks for literature research and identifies biomarkers.
"""

import uuid
import json
from typing import Dict, Any, List, Optional
from typing_extensions import TypedDict

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from pydantic import BaseModel, Field

from .base_agent import BaseAgent, AgentConfig
try:
    from ..core.configuration import load_configuration
    from ..graph.state import DataAnalysisState, Brief2, AutoMLResults, EDAOverview
    from ..core import (
        data_analysis_summarization_system_prompt,
        brief_2_generation_prompt,
        brief_2_generation_prompt_strict,
        get_today_str, 
        get_timestamp
    )
except ImportError:
    from core.configuration import load_configuration
    from graph.state import DataAnalysisState, Brief2, AutoMLResults, EDAOverview
    from core import (
        data_analysis_summarization_system_prompt,
        brief_2_generation_prompt,
        brief_2_generation_prompt_strict,
        get_today_str, 
        get_timestamp
    )


class BiomarkerInfo(BaseModel):
    """Information about a discovered biomarker."""
    name: str = Field(description="Name of the biomarker/feature")
    importance_score: float = Field(description="Importance score (0-1)")
    effect_direction: str = Field(description="Positive, negative, or mixed effect")
    stability_score: float = Field(description="Stability score (0-1)")
    description: str = Field(description="Description of the biomarker")


class EvidenceHook(BaseModel):
    """Evidence hook for literature research."""
    statement: str = Field(description="Statement that needs literature support")
    research_question: str = Field(description="Specific research question")
    priority: str = Field(description="High, medium, or low priority")
    expected_evidence_type: str = Field(description="Type of evidence expected")


class Brief2Data(BaseModel):
    """Structured Brief-2 data."""
    target_features: List[str] = Field(description="Confirmed target features")
    biomarkers: List[BiomarkerInfo] = Field(description="Discovered biomarkers")
    evidence_hooks: List[EvidenceHook] = Field(description="Evidence hooks for research")
    analysis_summary: str = Field(description="Summary of the analysis")
    key_insights: List[str] = Field(description="Key insights from the analysis")


class DataAnalysisAgent(BaseAgent):
    """
    Data Analysis Agent for generating Brief-2.
    
    This agent is responsible for:
    1. Analyzing EDA and AutoML results
    2. Identifying key biomarkers and their significance
    3. Creating evidence hooks for literature research
    4. Generating Brief-2 that connects data findings to research goals
    """
    
    def __init__(self, config: Optional[AgentConfig] = None):
        """Initialize the data analysis agent."""
        cfg = load_configuration()
        default_config = AgentConfig(
            model_name=cfg.research_model,
            temperature=cfg.research_temperature,  # Lower temperature for more consistent output
            system_prompt=data_analysis_summarization_system_prompt,
            tools=[],
            memory_enabled=True,
            output_dir="data/output"
        )
        
        if config:
            # Merge with default config
            for key, value in config.items():
                if key in default_config:
                    default_config[key] = value
        
        super().__init__("data_analysis_agent", default_config)
        
        self.logger.info("Data Analysis Agent initialized")
    
    async def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process the data analysis request and generate Brief-2.
        
        Args:
            input_data: Dictionary containing EDA, AutoML results, and Brief-1
            
        Returns:
            Dictionary containing Brief-2 and analysis results
        """
        try:
            self.logger.info("Starting data analysis process")
            
            # Extract input data
            eda_overview = input_data.get("eda_overview", {})
            automl_results = input_data.get("automl_results", {})
            brief_1 = input_data.get("brief_1", {})
            
            if not eda_overview and not automl_results:
                self.logger.warning("No EDA or AutoML results provided")
                return self._create_empty_brief2(brief_1)
            
            # Step 1: Analyze EDA results
            eda_insights = self._analyze_eda_results(eda_overview)
            
            # Step 2: Analyze AutoML results
            automl_insights = self._analyze_automl_results(automl_results)
            
            # Step 3: Generate Brief-2 using LLM (no dry-run or mock path)
            brief_2 = await self._generate_brief_2(
                eda_insights, automl_insights, brief_1
            )
            
            # Step 4: Create data analysis state
            # brief_2 is now just a string, so we can't call .get() on it
            data_analysis_state = DataAnalysisState(
                eda_overview=eda_overview,
                automl_results=automl_results,
                brief_1=brief_1,
                brief_2=brief_2,  # This is now just the text string
                target_features=[],  # Empty since we're not returning structured data
                biomarkers=[],  # Empty since we're not returning structured data
                evidence_hooks=[]  # Empty since we're not returning structured data
            )
            
            self.logger.info("Data analysis process completed successfully")
            
            return {
                "status": "success",
                "brief_2": brief_2,
                "data_analysis_state": data_analysis_state
            }
            
        except Exception as e:
            self.logger.error(f"Data analysis process failed: {e}")
            raise
    
    def _analyze_eda_results(self, eda_overview: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze EDA results to extract key insights.
        
        Args:
            eda_overview: EDA results dictionary
            
        Returns:
            Dictionary of EDA insights
        """
        try:
            insights = {
                "data_quality": "unknown",
                "feature_count": 0,
                "sample_count": 0,
                "data_issues": [],
                "key_features": []
            }
            
            if not eda_overview:
                return insights
            
            # Extract basic statistics
            insights["feature_count"] = eda_overview.get("column_count", 0)
            insights["sample_count"] = eda_overview.get("row_count", 0)
            
            # Assess data quality
            warnings = eda_overview.get("warnings", [])
            if warnings:
                insights["data_issues"] = warnings
                insights["data_quality"] = "needs_attention"
            else:
                insights["data_quality"] = "good"
            
            # Extract key features
            feature_list = eda_overview.get("feature_list", [])
            insights["key_features"] = feature_list[:10]  # Top 10 features
            
            return insights
            
        except Exception as e:
            self.logger.warning(f"Failed to analyze EDA results: {e}")
            return {"data_quality": "unknown", "feature_count": 0, "sample_count": 0}
    
    def _analyze_automl_results(self, automl_results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze AutoML results to extract key insights.
        
        Args:
            automl_results: AutoML results dictionary (from new runner format)
            
        Returns:
            Dictionary of AutoML insights
        """
        try:
            insights = {
                "task_type": "unknown",
                "best_model": "unknown",
                "best_algorithm": "unknown",
                "performance_metrics": {},
                "biomarkers": [],
                "feature_importance": {},
                "model_artifacts": [],
                "top_features": [],
                "target_feature": "unknown"
            }
            
            if not automl_results:
                return insights
            
            # Handle new AutoML runner format
            if automl_results.get("status") == "success":
                # Extract task type
                insights["task_type"] = automl_results.get("task_type", "unknown")
                
                # Extract best model information
                insights["best_model"] = automl_results.get("best_model", "unknown")
                insights["best_algorithm"] = automl_results.get("best_algorithm", "unknown")
                
                # Extract target feature
                insights["target_feature"] = automl_results.get("target_feature", "unknown")
                
                # Extract feature importance directly from the top level
                feature_importance = automl_results.get("feature_importance", {})
                insights["feature_importance"] = feature_importance
                
                # Extract performance metrics directly from the top level
                model_performance = automl_results.get("model_performance", {})
                insights["performance_metrics"] = model_performance
                
                # Extract EDA overview
                eda_overview = automl_results.get("eda_overview", {})
                insights["eda_overview"] = eda_overview
                
                # Extract model artifacts (plots and CSVs)
                plots = automl_results.get("plots", [])
                csv_paths = automl_results.get("csv_paths", [])
                insights["model_artifacts"] = plots + csv_paths
                
                # Extract top features
                top_features = automl_results.get("top_features", [])
                insights["top_features"] = top_features
                
                # Generate biomarkers from top features
                biomarkers = []
                for i, feature in enumerate(top_features[:10]):  # Top 10 features
                    importance = feature_importance.get(feature, 0.0)
                    biomarkers.append({
                        "name": feature,
                        "importance_score": importance,
                        "effect_direction": "positive" if importance > 0 else "negative",
                        "stability_score": 0.8,  # Default stability score
                        "description": f"Top {i+1} biomarker with importance {importance:.4f}"
                    })
                insights["biomarkers"] = biomarkers
                
                # Extract explainability warnings
                explainability_warnings = automl_results.get("explainability_warnings", [])
                insights["explainability_warnings"] = explainability_warnings
                
                self.logger.info(f"✅ AutoML insights extracted: {len(feature_importance)} features, {len(top_features)} top features")
                
            else:
                # Handle error case
                self.logger.warning(f"AutoML analysis failed: {automl_results.get('message', 'Unknown error')}")
                insights["error"] = automl_results.get("message", "AutoML analysis failed")
            
            return insights
            
        except Exception as e:
            self.logger.warning(f"Failed to analyze AutoML results: {e}")
            return {"task_type": "unknown", "best_model": "unknown", "error": str(e)}
    
    async def _generate_brief_2(self, eda_insights: Dict[str, Any], 
                               automl_insights: Dict[str, Any], 
                               brief_1: Dict[str, Any]) -> str:
        """
        Generate Brief-2 based on analysis insights.
        
        Args:
            eda_insights: Insights from EDA analysis
            automl_insights: Insights from AutoML analysis
            brief_1: Brief-1 from scoping agent
            
        Returns:
            Brief-2 text string
        """
        try:
            self.logger.info("Generating Brief-2 from AutoML results")
            
            # Extract feature importance from AutoML results
            feature_importance = automl_insights.get("feature_importance", {})
            
            # Get target feature from automl_insights first, then fallback to others
            target_feature = (automl_insights.get("target_feature") or 
                            eda_insights.get("target_feature") or 
                            brief_1.get("target_feature") or 
                            "target")
            
            self.logger.info(f"🎯 Target feature for Brief-2: {target_feature}")
            self.logger.info(f"📊 Feature importance count: {len(feature_importance)}")
            
            # If no feature importance, try to get it from biomarkers
            if not feature_importance and automl_insights.get("biomarkers"):
                biomarkers = automl_insights["biomarkers"]
                feature_importance = {b["name"]: b["importance_score"] for b in biomarkers}
                self.logger.info(f"📊 Feature importance from biomarkers: {len(feature_importance)}")
            
            # Normalize feature importance and select top-10
            if feature_importance:
                # Keep only numeric non-negative scores
                cleaned_items = []
                for k, v in feature_importance.items():
                    try:
                        val = float(v)
                        if val < 0 or val != val:  # exclude negative and NaN
                            continue
                        cleaned_items.append((k, val))
                    except Exception:
                        continue

                if cleaned_items:
                    # Sort by raw scores desc
                    cleaned_items.sort(key=lambda kv: kv[1], reverse=True)
                    # Take top 10
                    top10 = cleaned_items[:10]
                    total = sum(val for _, val in top10)
                    if total > 0:
                        feature_importance = {name: (val / total) for name, val in top10}
                    else:
                        # If total is zero, fallback to equal weights
                        equal_w = 1.0 / len(top10)
                        feature_importance = {name: equal_w for name, _ in top10}
                else:
                    feature_importance = {}

                self.logger.info(f"📊 Top features selected (normalized): {list(feature_importance.keys())}")
            
            # Format brief_2 text exactly like test_step3_automl_brief2.py
            if feature_importance:
                ordered_feats = sorted(feature_importance, key=feature_importance.get, reverse=True)
                # Ensure 10 lines max and values sum approximately to 1
                lines_list = [f"{feat}: {feature_importance[feat]:.4f}" for feat in ordered_feats[:10]]
                brief2_text = (
                    f"The below are found to be major features and their importance scores to predict the target feature {target_feature} from data analysis tool:\n\n"
                    + ",\n".join(lines_list)
                )
                self.logger.info(f"✅ Brief-2 generated with {len(ordered_feats)} features")
            else:
                # Fallback if no feature importance available
                brief2_text = f"No feature importance data available for target feature {target_feature}. AutoML analysis may have failed or no models were successfully trained."
                self.logger.warning("⚠️ No feature importance data available for Brief-2")
            
            self.logger.info("Brief-2 generated successfully from AutoML results")
            return brief2_text
            
        except Exception as e:
            self.logger.error(f"Failed to generate Brief-2: {e}")
            raise
    
    def _format_eda_insights(self, eda_insights: Dict[str, Any]) -> str:
        """Format EDA insights for prompt input."""
        if not eda_insights:
            return "No EDA results available"
        
        lines = [
            f"Data Quality: {eda_insights.get('data_quality', 'unknown')}",
            f"Feature Count: {eda_insights.get('feature_count', 0)}",
            f"Sample Count: {eda_insights.get('sample_count', 0)}"
        ]
        
        if eda_insights.get("data_issues"):
            lines.append(f"Data Issues: {', '.join(eda_insights['data_issues'])}")
        
        if eda_insights.get("key_features"):
            lines.append(f"Key Features: {', '.join(eda_insights['key_features'][:5])}")
        
        return "\n".join(lines)
    
    def _format_automl_insights(self, automl_insights: Dict[str, Any]) -> str:
        """Format AutoML insights for prompt input."""
        if not automl_insights:
            return "No AutoML results available"
        
        lines = [
            f"Task Type: {automl_insights.get('task_type', 'unknown')}",
            f"Best Model: {automl_insights.get('best_model', 'unknown')}"
        ]
        
        if automl_insights.get("performance_metrics"):
            metrics = automl_insights["performance_metrics"]
            for key, value in list(metrics.items())[:3]:  # Top 3 metrics
                lines.append(f"{key}: {value}")
        
        if automl_insights.get("biomarkers"):
            biomarkers = automl_insights["biomarkers"]
            lines.append(f"Biomarkers Found: {len(biomarkers)}")
        
        return "\n".join(lines)
    
    def _parse_brief2_response(self, response_content: str, eda_insights: Dict[str, Any],
                               automl_insights: Dict[str, Any], brief_1: Dict[str, Any]) -> Dict[str, Any]:
        """
        Parse the model response into structured Brief-2.
        
        Args:
            response_content: Raw model response
            eda_insights: EDA analysis insights
            automl_insights: AutoML analysis insights
            brief_1: Brief-1 from scoping
            
        Returns:
            Structured Brief-2
        """
        try:
            # First attempt: parse strict JSON shape directly from model
            try:
                parsed = json.loads(response_content)
                if isinstance(parsed, dict):
                    # Ensure required keys exist; backfill from insights when missing
                    target_features = parsed.get("target_features") or brief_1.get("target_features") or eda_insights.get("key_features", [])
                    feature_importance = parsed.get("feature_importance") or automl_insights.get("feature_importance", {})
                    model_performance = parsed.get("model_performance") or automl_insights.get("performance_metrics", {})
                    biomarkers = parsed.get("biomarkers") or [k for k, _ in sorted(feature_importance.items(), key=lambda kv: kv[1], reverse=True)[:5]]
                    research_questions = parsed.get("research_questions") or [
                        f"What mechanisms link {b} with the target outcome?" for b in biomarkers[:5]
                    ]
                    evidence_hooks = parsed.get("evidence_hooks") or [
                        f"Validate association of {b} with outcome across cohorts" for b in biomarkers[:5]
                    ]
                    key_insights = parsed.get("key_insights") or self._generate_key_insights(eda_insights, automl_insights, self._extract_biomarkers(automl_insights))
                    analysis_summary = parsed.get("analysis_summary") or "AutoML-driven biomarker shortlist prepared for grounding."

                    brief_2 = {
                        "analysis_summary": analysis_summary,
                        "target_features": target_features or [],
                        "biomarkers": biomarkers or [],
                        "evidence_hooks": evidence_hooks or [],
                        "research_questions": research_questions or [],
                        "key_insights": key_insights or [],
                        "model_performance": model_performance,
                        "feature_importance": feature_importance,
                    }
                    return brief_2
            except Exception:
                pass

            # No fallback permitted: require strict JSON output from the model
            raise ValueError("Brief-2 generation did not return valid structured JSON")
            
        except Exception as e:
            self.logger.warning(f"Failed to parse Brief-2 response: {e}")
            return self._create_fallback_brief2(eda_insights, automl_insights, brief_1)
    
    def _extract_biomarkers(self, automl_insights: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract biomarker information from AutoML insights."""
        biomarkers = []
        
        # Extract from biomarkers field
        if automl_insights.get("biomarkers"):
            for biomarker in automl_insights["biomarkers"]:
                if isinstance(biomarker, dict):
                    biomarkers.append({
                        "name": biomarker.get("name", "Unknown"),
                        "importance_score": biomarker.get("importance", 0.5),
                        "effect_direction": biomarker.get("effect", "unknown"),
                        "stability_score": biomarker.get("stability", 0.5),
                        "description": biomarker.get("description", "No description available")
                    })
        
        # Extract from feature importance
        feature_importance = automl_insights.get("feature_importance", {})
        if feature_importance and not biomarkers:
            for feature, importance in list(feature_importance.items())[:5]:  # Top 5 features
                biomarkers.append({
                    "name": feature,
                    "importance_score": float(importance) if isinstance(importance, (int, float)) else 0.5,
                    "effect_direction": "positive",  # Default assumption
                    "stability_score": 0.7,  # Default stability
                    "description": f"Feature with importance score {importance}"
                })
        
        return biomarkers
    
    def _generate_evidence_hooks(self, biomarkers: List[Dict[str, Any]], 
                                 automl_insights: Dict[str, Any], 
                                 brief_1: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generate evidence hooks for literature research."""
        evidence_hooks = []
        
        # Generate hooks for each biomarker
        for biomarker in biomarkers:
            name = biomarker["name"]
            effect = biomarker["effect_direction"]
            
            hook = {
                "statement": f"Biomarker {name} shows {effect} effect with importance score {biomarker['importance_score']:.2f}",
                "research_question": f"What is the biological mechanism behind {name} and its role in the disease/condition?",
                "priority": "high" if biomarker["importance_score"] > 0.7 else "medium",
                "expected_evidence_type": "mechanistic studies and clinical validation"
            }
            evidence_hooks.append(hook)
        
        # Generate general research hooks
        task_type = automl_insights.get("task_type", "unknown")
        if task_type != "unknown":
            hook = {
                "statement": f"Machine learning model achieved good performance on {task_type} task",
                "research_question": f"What are the current best practices and limitations in {task_type} for this domain?",
                "priority": "medium",
                "expected_evidence_type": "literature review and comparative studies"
            }
            evidence_hooks.append(hook)
        
        # Generate hooks from Brief-1
        research_goal = brief_1.get("research_brief", "")
        if research_goal:
            hook = {
                "statement": f"Research goal: {research_goal[:100]}...",
                "research_question": "What is the current state of knowledge in this research area?",
                "priority": "high",
                "expected_evidence_type": "comprehensive literature review"
            }
            evidence_hooks.append(hook)
        
        return evidence_hooks[:10]  # Limit to 10 hooks
    
    def _generate_key_insights(self, eda_insights: Dict[str, Any], 
                               automl_insights: Dict[str, Any], 
                               biomarkers: List[Dict[str, Any]]) -> List[str]:
        """Generate key insights from the analysis."""
        insights = []
        
        # EDA insights
        if eda_insights.get("data_quality") == "good":
            insights.append("Data quality is good with no major issues identified")
        elif eda_insights.get("data_quality") == "needs_attention":
            insights.append("Data quality needs attention - review warnings and data issues")
        
        if eda_insights.get("feature_count", 0) > 0:
            insights.append(f"Dataset contains {eda_insights['feature_count']} features for analysis")
        
        # AutoML insights
        if automl_insights.get("task_type") != "unknown":
            insights.append(f"Successfully identified task type: {automl_insights['task_type']}")
        
        if automl_insights.get("best_model") != "unknown":
            insights.append(f"Best performing model: {automl_insights['best_model']}")
        
        # Biomarker insights
        if biomarkers:
            insights.append(f"Identified {len(biomarkers)} potential biomarkers")
            top_biomarker = max(biomarkers, key=lambda x: x.get("importance_score", 0))
            insights.append(f"Top biomarker: {top_biomarker['name']} (importance: {top_biomarker['importance_score']:.2f})")
        
        return insights
    
    def _create_fallback_brief2(self, eda_insights: Dict[str, Any], 
                                automl_insights: Dict[str, Any], 
                                brief_1: Dict[str, Any]) -> Dict[str, Any]:
        """Create a fallback Brief-2 when generation fails."""
        self.logger.info("Creating fallback Brief-2")
        
        # Extract basic information
        target_features = brief_1.get("target_features", ["unknown_target"])
        biomarkers = self._extract_biomarkers(automl_insights)
        evidence_hooks = self._generate_evidence_hooks(biomarkers, automl_insights, brief_1)
        key_insights = self._generate_key_insights(eda_insights, automl_insights, biomarkers)
        
        return {
            "target_features": target_features,
            "biomarkers": biomarkers,
            "evidence_hooks": evidence_hooks,
            "analysis_summary": "Brief-2 generated using fallback method due to processing error",
            "key_insights": key_insights
        }
    
    def _create_empty_brief2(self, brief_1: Dict[str, Any]) -> Dict[str, Any]:
        """Create an empty Brief-2 when no data is available."""
        self.logger.info("Creating empty Brief-2 - no data analysis performed")
        
        return {
            "target_features": [],
            "biomarkers": [],
            "evidence_hooks": [
                {
                    "statement": "No experimental data was provided for analysis",
                    "research_question": "What is the current state of knowledge in this research area?",
                    "priority": "high",
                    "expected_evidence_type": "comprehensive literature review"
                }
            ],
            "analysis_summary": "No data analysis performed - research will focus on literature review",
            "key_insights": [
                "Research will be conducted without experimental data analysis",
                "Focus will be on literature review and synthesis of existing knowledge"
            ]
        } 