"""
TriAgent v2.0 Tools Package

This package provides all the tools needed for the TriAgent research and analysis framework.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from .base_tool import (
    BaseTool, DataProcessingTool, AnalysisTool, 
    RetrievalTool, QualityAssessmentTool, MockTool
)

from .eda.eda_tool import EDATool
# from .automl.automl_tool import AutoMLTool  # Module not available
from .rag.rag_tool import EnhancedRAGTool
from .websearch.websearch_tool import EnhancedWebSearchTool
from .graders.retrieval_grader import RetrievalGrader
from .graders.hallucination_grader import HallucinationGrader

# New tools for research workflow
from .scrapers.biorxiv_scraper import BioRxivScraper
from .scrapers.medrxiv_scraper import MedRxivScraper
from .scrapers.scraper_factory import ScraperFactory
from .fetch_articles.fetch_articles import FullTextDownloader

# Research workflow orchestration
from .research_workflow_tool import ResearchWorkflowTool

__all__ = [
    # Base tool classes
    "BaseTool",
    "DataProcessingTool", 
    "AnalysisTool",
    "RetrievalTool",
    "QualityAssessmentTool",
    "MockTool",
    
    # Core analysis tools
    "EDATool",
    "AutoMLTool",
    
    # Information retrieval tools
    "EnhancedRAGTool",
    "EnhancedWebSearchTool",
    
    # Quality assessment tools
    "RetrievalGrader",
    "HallucinationGrader",
    
    # Research tools
    "BioRxivScraper",
    "MedRxivScraper", 
    "ScraperFactory",
    "FullTextDownloader",
    
    # Research workflow orchestration
    "ResearchWorkflowTool",
]

__version__ = "2.0.0" 