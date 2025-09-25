"""
TriAgent v2.0 - Advanced Research and Analysis Framework

A comprehensive framework for transforming research goals and raw experimental data
into grounded, auditable scientific reports through intelligent agent coordination.

Key Features:
- Multi-agent research coordination
- Automated data analysis and AutoML
- Evidence-grounded literature research
- Quality gates and validation
- Comprehensive reporting with traceability

Usage:
    from triagentv2 import run_triagent_workflow
    
    results = await run_triagent_workflow(
        user_research_goal="Identify biomarkers for disease X",
        raw_data_path="path/to/data.csv",
        target_features=["disease_status"]
    )
"""

try:
    from .triagent_workflow import TriAgentWorkflow, run_triagent_workflow
except Exception:
    # Allow partial imports for tooling/tests that only need submodules
    TriAgentWorkflow = None  # type: ignore
    run_triagent_workflow = None  # type: ignore
from .graph.state import (
    TriAgentState, ScopingState, DataAnalysisState,
    ResearchSupervisorState, ResearchSubAgentState, ReportGenerationState
)
from .agents.base_agent import BaseAgent, AgentConfig, AgentState
from .core.utils import (
    get_today_str, get_timestamp, think_tool,
    validate_evidence_item, validate_research_finding,
    calculate_quality_score, assess_evidence_quality
)

# Version information
__version__ = "2.0.0"
__author__ = "TriAgent Team"
__description__ = "Advanced Research and Analysis Framework"

# Main exports
__all__ = [
    # Core workflow
    "TriAgentWorkflow",
    "run_triagent_workflow",
    
    # State definitions
    "TriAgentState",
    "ScopingState", 
    "DataAnalysisState",
    "ResearchSupervisorState",
    "ResearchSubAgentState",
    "ReportGenerationState",
    
    # Base classes
    "BaseAgent",
    "AgentConfig",
    "AgentState",
    
    # Utility functions
    "get_today_str",
    "get_timestamp",
    "think_tool",
    "validate_evidence_item",
    "validate_research_finding",
    "calculate_quality_score",
    "assess_evidence_quality",
    
    # Version info
    "__version__",
    "__author__",
    "__description__"
]

# Quick start function
def quick_start(research_goal: str, **kwargs):
    """
    Quick start function for simple TriAgent usage.
    
    Args:
        research_goal: Your research question or goal
        **kwargs: Additional arguments (raw_data_path, target_features, etc.)
        
    Returns:
        TriAgentWorkflow instance ready to execute
    """
    return TriAgentWorkflow().execute({
        "user_research_goal": research_goal,
        **kwargs
    })


# Framework information
def get_framework_info():
    """Get comprehensive information about the TriAgent framework."""
    return {
        "name": "TriAgent",
        "version": __version__,
        "description": __description__,
        "author": __author__,
        "components": {
            "agents": [
                "ScopingAgent",
                "DataAnalysisAgent", 
                "ResearchSupervisorAgent",
                "ResearchSubAgent",
                "ReportGenerationAgent"
            ],
            "tools": [
                "EDATool",
                "AutoMLTool",
                "RAGTool",
                "WebSearchTool",
                "ScrapingTool",
                "RetrievalGrader",
                "HallucinationGrader"
            ],
            "workflow_stages": [
                "Scoping",
                "Data Analysis",
                "Research Supervision", 
                "Report Generation"
            ]
        },
        "capabilities": [
            "Research goal clarification and scoping",
            "Automated exploratory data analysis",
            "AutoML model training and evaluation",
            "Evidence-grounded literature research",
            "Quality assessment and validation",
            "Comprehensive report generation",
            "Full traceability and audit trails"
        ]
    } 