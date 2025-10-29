"""
TriAgent v2.0 Tools Package

This package provides all the tools needed for the TriAgent research and analysis framework.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

# Import base tools immediately (lightweight)
from .base_tool import (
    BaseTool, DataProcessingTool, AnalysisTool, 
    RetrievalTool, QualityAssessmentTool, MockTool
)

# Lazy imports for heavy tools (only import when needed)
def _get_eda_tool():
    from .eda.eda_tool import EDATool
    return EDATool

def _get_rag_tool():
    from .rag.rag_tool import EnhancedRAGTool
    return EnhancedRAGTool

def _get_websearch_tool():
    from .websearch.websearch_tool import EnhancedWebSearchTool
    return EnhancedWebSearchTool

def _get_retrieval_grader():
    from .graders.retrieval_grader import RetrievalGrader
    return RetrievalGrader

def _get_hallucination_grader():
    from .graders.hallucination_grader import HallucinationGrader
    return HallucinationGrader

def _get_biorxiv_scraper():
    from .scrapers.biorxiv_scraper import BioRxivScraper
    return BioRxivScraper

def _get_medrxiv_scraper():
    from .scrapers.medrxiv_scraper import MedRxivScraper
    return MedRxivScraper

def _get_scraper_factory():
    from .scrapers.scraper_factory import ScraperFactory
    return ScraperFactory

def _get_fetch_articles():
    from .fetch_articles.fetch_articles import FullTextDownloader
    return FullTextDownloader

def _get_research_workflow_tool():
    from .research_workflow_tool import ResearchWorkflowTool
    return ResearchWorkflowTool

# Create lazy import proxies
class LazyImport:
    def __init__(self, getter_func):
        self._getter = getter_func
        self._module = None
    
    def __getattr__(self, name):
        if self._module is None:
            self._module = self._getter()
        return getattr(self._module, name)

# Expose lazy imports
EDATool = LazyImport(_get_eda_tool)
EnhancedRAGTool = LazyImport(_get_rag_tool)
EnhancedWebSearchTool = LazyImport(_get_websearch_tool)
RetrievalGrader = LazyImport(_get_retrieval_grader)
HallucinationGrader = LazyImport(_get_hallucination_grader)
BioRxivScraper = LazyImport(_get_biorxiv_scraper)
MedRxivScraper = LazyImport(_get_medrxiv_scraper)
ScraperFactory = LazyImport(_get_scraper_factory)
FullTextDownloader = LazyImport(_get_fetch_articles)
ResearchWorkflowTool = LazyImport(_get_research_workflow_tool)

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