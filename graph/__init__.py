"""
TriAgent v2.0 Graph Package

This package contains the clean, organized graph-based workflow architecture.
"""

from .graph import TriAgentGraph
from .workflow import TriAgentWorkflow
from .state import TriAgentState, ScopingState, DataAnalysisState, ReportGenerationState, DeepResearchState

__all__ = [
    "TriAgentGraph",
    "TriAgentWorkflow", 
    "TriAgentState",
    "ScopingState",
    "DataAnalysisState",
    "ReportGenerationState",
    "DeepResearchState"
]

__version__ = "2.0.0" 