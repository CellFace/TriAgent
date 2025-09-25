#!/usr/bin/env python3
"""
Test script to verify tools integration in TriAgent v2.0
"""

import asyncio
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


async def test_tools_import():
    """Test that all tools can be imported successfully."""
    try:
        logger.info("Testing tools import...")
        
        # Test base tools
        from .base_tool import BaseTool, AnalysisTool, RetrievalTool
        logger.info("✅ Base tools imported successfully")
        
        # Test analysis tools
        from .eda.eda_tool import EDATool
        from .automl.automl_tool import AutoMLTool
        logger.info("✅ Analysis tools imported successfully")
        
        # Test retrieval tools
        from .rag.rag_tool import EnhancedRAGTool
        from .websearch.websearch_tool import EnhancedWebSearchTool
        logger.info("✅ Retrieval tools imported successfully")
        
        # Test quality assessment tools
        from .graders.retrieval_grader import RetrievalGrader
        from .graders.hallucination_grader import HallucinationGrader
        logger.info("✅ Quality assessment tools imported successfully")
        
        # Test research tools
        from .scrapers.biorxiv_scraper import BioRxivScraper
        from .scrapers.medrxiv_scraper import MedRxivScraper
        from .scrapers.scraper_factory import ScraperFactory
        from .fetch_articles.fetch_articles import FullTextDownloader
        logger.info("✅ Research tools imported successfully")
        
        # Test research workflow tool
        from .research_workflow_tool import ResearchWorkflowTool
        logger.info("✅ Research workflow tool imported successfully")
        
        logger.info("🎉 All tools imported successfully!")
        return True
        
    except Exception as e:
        logger.error(f"❌ Tool import failed: {e}")
        return False


async def test_tools_initialization():
    """Test that tools can be initialized successfully."""
    try:
        logger.info("Testing tools initialization...")
        
        # Test EnhancedRAGTool
        from .rag.rag_tool import EnhancedRAGTool
        rag_tool = EnhancedRAGTool()
        logger.info("✅ EnhancedRAGTool initialized successfully")
        
        # Test EnhancedWebSearchTool
        from .websearch.websearch_tool import EnhancedWebSearchTool
        websearch_tool = EnhancedWebSearchTool()
        logger.info("✅ EnhancedWebSearchTool initialized successfully")
        
        # Test ResearchWorkflowTool
        from .research_workflow_tool import ResearchWorkflowTool
        workflow_tool = ResearchWorkflowTool()
        logger.info("✅ ResearchWorkflowTool initialized successfully")
        
        logger.info("🎉 All tools initialized successfully!")
        return True
        
    except Exception as e:
        logger.error(f"❌ Tool initialization failed: {e}")
        return False


async def test_tools_capabilities():
    """Test that tools can report their capabilities."""
    try:
        logger.info("Testing tools capabilities...")
        
        # Test EnhancedRAGTool capabilities
        from .rag.rag_tool import EnhancedRAGTool
        rag_tool = EnhancedRAGTool()
        rag_capabilities = rag_tool.get_capabilities()
        logger.info(f"✅ EnhancedRAGTool capabilities: {rag_capabilities['tool_name']}")
        
        # Test EnhancedWebSearchTool capabilities
        from .websearch.websearch_tool import EnhancedWebSearchTool
        websearch_tool = EnhancedWebSearchTool()
        websearch_capabilities = websearch_tool.get_capabilities()
        logger.info(f"✅ EnhancedWebSearchTool capabilities: {websearch_capabilities['tool_name']}")
        
        # Test ResearchWorkflowTool capabilities
        from .research_workflow_tool import ResearchWorkflowTool
        workflow_tool = ResearchWorkflowTool()
        workflow_capabilities = workflow_tool.get_capabilities()
        logger.info(f"✅ ResearchWorkflowTool capabilities: {workflow_capabilities['tool_name']}")
        
        logger.info("🎉 All tools reported capabilities successfully!")
        return True
        
    except Exception as e:
        logger.error(f"❌ Tool capabilities test failed: {e}")
        return False


async def main():
    """Main test function."""
    logger.info("🚀 Starting TriAgent v2.0 Tools Integration Test")
    logger.info("=" * 60)
    
    # Run tests
    tests = [
        ("Tools Import", test_tools_import),
        ("Tools Initialization", test_tools_initialization),
        ("Tools Capabilities", test_tools_capabilities)
    ]
    
    results = []
    for test_name, test_func in tests:
        logger.info(f"\n🧪 Running test: {test_name}")
        try:
            result = await test_func()
            results.append((test_name, result))
        except Exception as e:
            logger.error(f"Test {test_name} failed with exception: {e}")
            results.append((test_name, False))
    
    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("📊 TEST RESULTS SUMMARY")
    logger.info("=" * 60)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASSED" if result else "❌ FAILED"
        logger.info(f"{test_name}: {status}")
        if result:
            passed += 1
    
    logger.info(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        logger.info("🎉 All tests passed! Tools integration successful.")
        return True
    else:
        logger.error(f"❌ {total - passed} tests failed. Please check the errors above.")
        return False


if __name__ == "__main__":
    # Run the test
    success = asyncio.run(main())
    exit(0 if success else 1) 