"""
State Definitions for TriAgent Framework

This module defines the state objects and data structures used across the TriAgent
workflow, including coordination state, research artifacts, and quality gates.
"""

import operator
from typing_extensions import Annotated, TypedDict, Sequence, Optional, List, Dict, Any
from typing import Union
from datetime import datetime
from pathlib import Path

from langchain_core.messages import BaseMessage
from langchain_core.tools import tool
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


# ===== CORE STATE DEFINITIONS =====

class TriAgentState(TypedDict):
    """
    Main state for the TriAgent workflow.
    
    Manages the entire research pipeline from user input to final report,
    tracking progress through all stages and accumulating artifacts.
    """
    
    # User inputs (read-only, set once at initialization)
    user_research_goal: str
    raw_data_path: Optional[str]
    target_features: Optional[List[str]]
    target_feature: Optional[str]  # Single target feature for AutoML
    excluded_features: Optional[List[str]]  # Features to exclude from AutoML training
    
    # Pipeline stages
    current_stage: str
    stage_progress: float
    
    # Agent outputs and artifacts
    eda_overview: Optional[Dict[str, Any]]
    brief_1: Optional[Dict[str, Any]]
    automl_results: Optional[Dict[str, Any]]
    brief_2: Optional[Dict[str, Any]]
    topics_plan: Optional[List[Dict[str, Any]]]
    research_findings: Annotated[List[Dict[str, Any]], operator.add]
    evidence_store: Annotated[List[Dict[str, Any]], operator.add]
    
    # Quality and validation
    quality_gates: Dict[str, bool]
    validation_errors: List[str]
    
    # Final outputs
    final_report: Optional[Dict[str, Any]]
    report_artifacts: List[str]
    
    # Metadata
    pipeline_id: str
    start_time: datetime
    end_time: Optional[datetime]
    status: str  # "running", "completed", "failed"
    # Deep research outputs (new)
    deep_research: Optional[Dict[str, Any]]
    # Detailed debug logs from supervised deep research (topics, subagents, scores)
    deep_research_debug: Optional[Dict[str, Any]]


class ScopingState(TypedDict):
    """
    State for the scoping phase.
    
    Manages research goal clarification and initial brief generation.
    """
    
    # Input
    user_messages: Annotated[Sequence[BaseMessage], add_messages]
    
    # Output
    research_brief: str
    clarified_goal: str
    assumptions: List[str]
    open_questions: List[str]
    
    # Status
    needs_clarification: bool
    clarification_question: Optional[str]


class DataAnalysisState(TypedDict):
    """
    State for the data analysis phase.
    
    Manages EDA and AutoML results, and generates Brief-2.
    """
    
    # Inputs
    eda_overview: Dict[str, Any]
    automl_results: Dict[str, Any]
    brief_1: Dict[str, Any]
    
    # Output
    brief_2: Union[Dict[str, Any], str]  # Can be either structured data or just text
    target_features: List[str]
    biomarkers: List[Dict[str, Any]]
    evidence_hooks: List[str]
    analysis_summary: str
    key_insights: List[str]
    
    # Status
    status: str  # "running", "completed", "failed"


class ResearchSupervisorState(TypedDict):
    """
    State for the research supervisor phase.
    
    Manages research planning, topic generation, and sub-agent coordination.
    """
    
    # Inputs
    brief_1: Dict[str, Any]
    brief_2: Dict[str, Any]
    research_brief: str
    
    # Outputs
    topics_plan: List[Dict[str, Any]]
    research_strategy: str
    active_sub_agents: List[str]
    completed_topics: List[str]
    aggregated_findings: List[Dict[str, Any]]
    
    # Conversation and iteration tracking
    supervisor_messages: Annotated[Sequence[BaseMessage], add_messages]
    research_iterations: int
    
    # Collected notes across tool runs
    notes: Annotated[List[str], operator.add]
    raw_notes: Annotated[List[str], operator.add]
    
    # Status
    status: str  # "planning", "executing", "completed", "failed"


class DeepResearchState(TypedDict):
    """
    State for the deep research phase (integrated Open Research + RAG).
    
    Captures retrieval results, topics, conversation, and final summary.
    """
    
    # Inputs
    brief_1: Dict[str, Any]
    brief_2: Union[Dict[str, Any], str]
    user_goal: str
    
    # Outputs
    retrieved: Dict[str, Any]
    assigned_topics: List[str]
    conversation: List[Dict[str, Any]]
    final_summary: str
    
    # Status
    status: str  # "running", "completed", "failed"

class ResearchSubAgentState(TypedDict):
    """
    State for individual research sub-agents.
    
    Manages topic-specific research execution and evidence collection.
    """
    
    # Input
    topic: Dict[str, Any]
    research_context: Dict[str, Any]
    
    # Output
    compressed_research: str
    raw_notes: List[str]
    findings: List[Dict[str, Any]]
    evidence_store: List[Dict[str, Any]]
    grounding_analysis: Dict[str, Any]
    sub_agent_state: Dict[str, Any]
    
    # Status
    status: str  # "planning", "executing", "completed", "failed"


class ReportGenerationState(TypedDict):
    """
    State for the report generation phase.
    
    Manages final report synthesis and quality assessment.
    """
    
    # Inputs
    research_findings: List[Dict[str, Any]]
    evidence_store: List[Dict[str, Any]]
    brief_1: Dict[str, Any]
    brief_2: Union[Dict[str, Any], str]
    
    # Outputs
    report_content: str
    quality_assessment: Dict[str, Any]
    evidence_citations: int
    report_artifacts: List[str]
    
    # Status
    status: str  # "generating", "completed", "failed"


# ===== TOOL SCHEMAS =====

@tool
class ConductResearch(BaseModel):
    """Call this tool to conduct research on a specific topic."""
    
    research_topic: str = Field(
        description="The topic to research. Should be a single topic, and should be described in high detail (at least a paragraph).",
    )
    
    research_context: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Additional context and constraints for the research topic."
    )


@tool
class ResearchComplete(BaseModel):
    """Tool for indicating that the research process is complete."""
    
    completion_summary: str = Field(
        description="Brief summary of what was accomplished and why research is complete."
    )


class ClarifyWithUser(BaseModel):
    """Model for user clarification requests."""
    
    need_clarification: bool = Field(
        description="Whether the user needs to be asked a clarifying question.",
    )
    question: str = Field(
        description="A question to ask the user to clarify the report scope",
    )
    verification: str = Field(
        description="Verify message that we will start research after the user has provided the necessary information.",
    )


# ===== ARTIFACT SCHEMAS =====

class EDAOverview(BaseModel):
    """Schema for EDA output."""
    
    row_count: int
    column_count: int
    feature_list: List[str]
    feature_dtypes: Dict[str, str]
    missingness_per_feature: Dict[str, float]
    basic_statistics: Dict[str, Dict[str, float]]
    warnings: List[str]
    quick_look_figures: List[str]
    data_quality_score: float


class Brief1(BaseModel):
    """Schema for Brief-1 (Scoping output)."""
    
    clarified_problem_statement: str
    intended_audience: str
    use_case: str
    assumptions: List[str]
    open_questions: List[str]
    success_metrics: List[str]
    query_seeds: List[str]


class AutoMLResults(BaseModel):
    """Schema for AutoML output."""
    
    leaderboard: List[Dict[str, Any]]
    selected_model: Dict[str, Any]
    global_metrics: Dict[str, float]
    calibration_diagnostics: Dict[str, Any]
    feature_importance: Dict[str, float]
    shap_summaries: Dict[str, Any]
    error_slices: List[Dict[str, Any]]
    plots_and_artifacts: List[str]
    biomarkers: List[Dict[str, Any]]


class Brief2(BaseModel):
    """Schema for Brief-2 (Data Analysis Summarization output)."""
    
    target_features: List[str]
    biomarkers: List[Dict[str, Any]]
    evidence_hooks: List[str]
    analysis_summary: str
    key_insights: List[str]


class TopicPlan(BaseModel):
    """Schema for research topic planning."""
    
    topic_id: str
    topic_name: str
    topic_description: str
    research_questions: List[str]
    expected_outcomes: List[str]
    priority: int
    estimated_complexity: str
    dependencies: List[str]
    estimated_duration: str


class ResearchFinding(BaseModel):
    """Schema for research findings."""
    
    finding_id: str
    topic_id: str
    finding_summary: str
    evidence_sources: List[str]
    confidence_score: float
    grounding_score: float
    relevance_score: float
    novelty_score: float
    limitations: List[str]
    recommendations: List[str]
    timestamp: datetime
    sub_agent_id: str


class EvidenceItem(BaseModel):
    """Schema for evidence items."""
    
    evidence_id: str
    source_type: str
    content: str
    relevance_score: float
    grounding_score: float
    source_citation: str
    metadata: Dict[str, Any]
    timestamp: datetime
    topic_id: str
    sub_agent_id: str


class EvidenceSummary(BaseModel):
    """Schema for evidence summary."""
    
    total_evidence: int
    evidence_by_source: Dict[str, int]
    average_relevance_score: float
    average_grounding_score: float
    evidence_quality_distribution: Dict[str, int]
    key_evidence_sources: List[str]
    evidence_gaps: List[str]


class FinalReport(BaseModel):
    """Schema for the final research report."""
    
    report_id: str
    title: str
    executive_summary: str
    goal: str
    data_and_methods: str
    results: str
    evidence_grounded_discussion: str
    limitations: str
    conclusion: str
    references: List[str]
    artifacts: List[str]
    quality_metrics: Dict[str, Any]


class QualityAssessment(BaseModel):
    """Schema for quality assessments."""
    
    assessment_id: str
    assessment_type: str  # "evidence_validation", "hallucination_detection", "retrieval_quality"
    overall_score: float
    component_scores: Dict[str, float]
    issues_found: List[str]
    recommendations: List[str]
    timestamp: datetime
    assessor_id: str 