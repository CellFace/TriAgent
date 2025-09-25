"""
TriAgent v2.0 - Agents Module

This module contains all the agent implementations for the TriAgent framework.
"""

from .base_agent import BaseAgent, AgentConfig, AgentState
from .scoping_agent import ScopingAgent, ClarificationResponse, ResearchBriefResponse
from .data_analysis_agent import DataAnalysisAgent, BiomarkerInfo, EvidenceHook, Brief2Data
from .research_supervisor_agent import ResearchSupervisorAgent, ResearchTopic, ResearchStrategy
from .research_sub_agent import ResearchSubAgent, ResearchClaim, GroundingAnalysis
from .report_generation_agent import ReportGenerationAgent
from .test_agent import TestAgent

__all__ = [
    # Base classes
    "BaseAgent",
    "AgentConfig", 
    "AgentState",
    
    # Core agents
    "ScopingAgent",
    "DataAnalysisAgent", 
    "ResearchSupervisorAgent",
    "ResearchSubAgent",
    "ReportGenerationAgent",
    
    # Response models
    "ClarificationResponse",
    "ResearchBriefResponse", 
    "BiomarkerInfo",
    "EvidenceHook",
    "Brief2Data",
    "ResearchTopic",
    "ResearchStrategy",
    "ResearchClaim",
    "GroundingAnalysis",
    
    # Test agent
    "TestAgent"
]

# Version info
__version__ = "2.0.0" 