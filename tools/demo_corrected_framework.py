#!/usr/bin/env python3
"""
Demonstration of the Corrected TriAgent v2.0 Framework

This script demonstrates:
1. Brief-1 and Brief-2 combination (corrected flow)
2. Enhanced RAG Tool with literature scraping
3. Enhanced WebSearch Tool with vector storage
4. Research Workflow Tool orchestration
"""

import asyncio
import logging
from pathlib import Path
import json

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


async def demonstrate_corrected_framework():
    """Demonstrate the corrected framework flow."""
    logger.info("🚀 Demonstrating Corrected TriAgent v2.0 Framework")
    logger.info("=" * 70)
    
    # Step 1: Show the corrected information flow
    logger.info("\n📋 STEP 1: Corrected Information Flow")
    logger.info("❌ OLD (Incorrect): Brief-1 → Data Analysis Agent → Brief-2 → Research Supervisor")
    logger.info("✅ NEW (Correct): Brief-1 + Brief-2 → Research Supervisor Agent")
    
    # Step 2: Create sample briefs
    logger.info("\n📝 STEP 2: Creating Sample Briefs")
    
    brief_1 = {
        "research_objective": "Identify novel biomarkers for early-stage lung cancer detection",
        "target_features": ["protein_expression", "genetic_mutations", "metabolite_levels"],
        "constraints": ["non-invasive", "cost-effective", "high-specificity"],
        "success_criteria": ["AUC > 0.85", "sensitivity > 80%", "specificity > 90%"]
    }
    
    brief_2 = {
        "task_type": "binary_classification",
        "best_model": "XGBoost",
        "feature_importance": {
            "protein_123": 0.92,
            "mutation_456": 0.87,
            "metabolite_789": 0.78
        },
        "biomarkers": [
            {"name": "protein_123", "importance": 0.92, "effect": "positive"},
            {"name": "mutation_456", "importance": 0.87, "effect": "positive"},
            {"name": "metabolite_789", "importance": 0.78, "effect": "negative"}
        ],
        "data_insights": {
            "total_samples": 1250,
            "positive_cases": 312,
            "feature_correlation": 0.76
        }
    }
    
    logger.info(f"✅ Brief-1 (User Goals): {brief_1['research_objective']}")
    logger.info(f"✅ Brief-2 (AutoML Findings): {brief_2['task_type']} with {len(brief_2['biomarkers'])} biomarkers")
    
    # Step 3: Demonstrate tools initialization
    logger.info("\n🔧 STEP 3: Initializing Enhanced Tools")
    
    try:
        from rag.rag_tool import EnhancedRAGTool
        from websearch.websearch_tool import EnhancedWebSearchTool
        
        # Initialize RAG Tool
        rag_tool = EnhancedRAGTool()
        logger.info("✅ EnhancedRAGTool initialized")
        
        # Initialize WebSearch Tool
        websearch_tool = EnhancedWebSearchTool()
        logger.info("✅ EnhancedWebSearchTool initialized")
        
        # Show tool capabilities
        rag_capabilities = rag_tool.get_capabilities()
        websearch_capabilities = websearch_tool.get_capabilities()
        
        logger.info(f"   RAG Tool: {rag_capabilities['tool_name']}")
        logger.info(f"   WebSearch Tool: {websearch_capabilities['tool_name']}")
        
    except Exception as e:
        logger.error(f"❌ Tool initialization failed: {e}")
        return
    
    # Step 4: Demonstrate research workflow
    logger.info("\n🔄 STEP 4: Research Workflow Demonstration")
    
    try:
        # Simulate literature research with RAG tool
        logger.info("   📚 Performing literature research with RAG tool...")
        rag_result = await rag_tool.execute({
            "operation": "scrape_literature",
            "keywords": ["lung cancer", "biomarkers", "early detection"],
            "sources": ["biorxiv", "medrxiv"]
        })
        
        if rag_result["status"] == "success":
            logger.info(f"   ✅ Literature research completed: {rag_result['result']['total_articles']} articles found")
        else:
            logger.warning("   ⚠️ Literature research had issues")
        
        # Simulate web search with WebSearch tool
        logger.info("   🌐 Performing web search with WebSearch tool...")
        websearch_result = await websearch_tool.execute({
            "query": "latest lung cancer biomarker research 2024",
            "search_type": "academic",
            "max_results": 10,
            "store_in_vector_db": True
        })
        
        if websearch_result["status"] == "success":
            logger.info(f"   ✅ Web search completed: {websearch_result['total_results']} results found")
        else:
            logger.warning("   ⚠️ Web search had issues")
        
    except Exception as e:
        logger.error(f"❌ Research workflow demonstration failed: {e}")
    
    # Step 5: Show the complete corrected flow
    logger.info("\n🎯 STEP 5: Complete Corrected Framework Flow")
    logger.info("=" * 70)
    
    flow_diagram = """
    ┌─────────────────┐    ┌─────────────────┐
    │   Brief-1      │    │   Brief-2      │
    │ (User Goals)   │    │(AutoML Results)│
    └─────────┬───────┘    └─────────┬───────┘
              │                      │
              └──────────┬───────────┘
                         │
                         ▼
              ┌─────────────────────────┐
              │ Research Supervisor     │
              │ Agent                   │
              │ • Combines both briefs │
              │ • Creates research plan│
              │ • Assigns sub-agents   │
              └─────────┬───────────────┘
                        │
                        ▼
              ┌─────────────────────────┐
              │ Research Sub-Agents     │
              │ • Literature Agent      │
              │ • Clinical Agent        │
              │ • Biomarker Agent       │
              └─────────┬───────────────┘
                        │
                        ▼
              ┌─────────────────────────┐
              │ Tool Integration        │
              │ • RAG Tool (Literature)│
              │ • WebSearch Tool (Web) │
              │ • Vector DB Storage    │
              └─────────┬───────────────┘
                        │
                        ▼
              ┌─────────────────────────┐
              │ Quality Gates &         │
              │ Result Consolidation    │
              └─────────────────────────┘
    """
    
    logger.info(flow_diagram)
    
    # Step 6: Summary of corrections
    logger.info("\n📊 FRAMEWORK CORRECTIONS SUMMARY")
    logger.info("=" * 70)
    
    corrections = [
        "✅ Brief-1 and Brief-2 now flow directly to Research Supervisor Agent",
        "✅ Research Supervisor Agent combines both briefs for comprehensive planning",
        "✅ Sub-agents use both RAG and WebSearch tools for research",
        "✅ RAG tool handles literature scraping, indexing, and retrieval",
        "✅ WebSearch tool stores results in vector database through RAG integration",
        "✅ Three separate vector databases for organized data storage",
        "✅ Quality gates ensure research quality and validation"
    ]
    
    for correction in corrections:
        logger.info(f"   {correction}")
    
    logger.info("\n🎉 Framework demonstration completed successfully!")
    logger.info("The corrected TriAgent v2.0 framework now provides proper information flow")
    logger.info("and comprehensive research capabilities with quality assurance.")


async def main():
    """Main function."""
    try:
        await demonstrate_corrected_framework()
    except Exception as e:
        logger.error(f"Demonstration failed: {e}")
        return False
    
    return True


if __name__ == "__main__":
    # Run the demonstration
    success = asyncio.run(main())
    if success:
        logger.info("\n🚀 Framework demonstration completed successfully!")
    else:
        logger.error("\n❌ Framework demonstration failed!")
        exit(1) 