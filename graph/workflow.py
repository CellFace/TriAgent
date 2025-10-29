"""
Main Workflow Orchestrator for TriAgent Framework

This module provides the main workflow orchestrator that coordinates the entire
TriAgent research and analysis framework using the clean graph architecture.
"""

import asyncio
import uuid
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List
import json

from .graph import TriAgentGraph
from .state import TriAgentState

# Try to import utils with fallback
try:
    from ..utils import get_today_str, get_timestamp, save_json, ensure_directory
except ImportError:
    # Fallback to absolute import
    import sys
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
    from core import get_today_str, get_timestamp, save_json, ensure_directory


class TriAgentWorkflow:
    """
    Main workflow orchestrator for TriAgent v2.0.
    
    This class coordinates the entire research workflow using the clean graph architecture:
    1. Scoping and goal clarification
    2. Data analysis and AutoML
    3. Research planning and execution
    4. Report generation and quality assessment
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize the TriAgent workflow."""
        self.config = config or {}
        self.workflow_id = str(uuid.uuid4())
        self.start_time = datetime.now()
        
        # Setup output directory first
        self.output_dir = Path(self.config.get("output_dir", "data/output")) / self.workflow_id
        ensure_directory(self.output_dir)
        
        # Setup logging before other operations
        self.logger = self._setup_logging()
        self.logger.info(f"TriAgent workflow initializing: {self.workflow_id}")
        
        # Initialize tools
        self._initialize_tools()
        
        # Initialize agents
        self._initialize_agents()
        
        # Build workflow graph using clean architecture
        self.triagent_graph = TriAgentGraph(self.agents, self.tools, self.logger)
        self.workflow_graph = self.triagent_graph.get_workflow_graph()
        
        self.logger.info(f"TriAgent workflow initialized: {self.workflow_id}")
    
    def _setup_logging(self) -> logging.Logger:
        """Setup logging for the workflow."""
        # Create logs directory
        logs_dir = self.output_dir / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        
        # Create log file
        timestamp = get_timestamp()
        log_file = logs_dir / f"workflow_{timestamp}.log"
        
        # Configure logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        
        logger = logging.getLogger(f"triagent_workflow_{self.workflow_id}")
        logger.info(f"Workflow logging initialized: {log_file}")
        
        return logger
    
    def _initialize_tools(self):
        """Initialize all tools used by the workflow."""
        self.logger.info("Initializing tools...")
        
        try:
            # Import tools
            import sys
            import os
            sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
            from tools import (
                EDATool, AutoMLTool, EnhancedRAGTool, EnhancedWebSearchTool, 
                RetrievalGrader, HallucinationGrader
            )
            
            # Initialize tools
            self.tools = {
                "eda": EDATool(),
                "automl": AutoMLTool(),
                "rag": EnhancedRAGTool(),
                "websearch": EnhancedWebSearchTool(),
                "retrieval_grader": RetrievalGrader(),
                "hallucination_grader": HallucinationGrader()
            }
            
            self.logger.info(f"✅ {len(self.tools)} tools initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Tool initialization failed: {e}")
            # Initialize with empty tools if import fails
            self.tools = {}
    
    def _initialize_agents(self):
        """Initialize all agents used by the workflow."""
        self.logger.info("Initializing agents...")
        
        try:
            # Import agents
            from agents.scoping_agent import ScopingAgent
            from agents.data_analysis_agent import DataAnalysisAgent
            from agents.deep_research_agent_supervised import DeepResearchAgentSupervised
            from agents.report_generation_agent import ReportGenerationAgent
            
            # Initialize agents
            self.agents = {
                "scoping": ScopingAgent(),
                "data_analysis": DataAnalysisAgent(),
                "deep_research": DeepResearchAgentSupervised(),
                "report_generation": ReportGenerationAgent()
            }
            
            self.logger.info(f"✅ {len(self.agents)} agents initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Agent initialization failed: {e}")
            # Initialize with empty agents if import fails
            self.agents = {}
    
    def get_workflow_summary(self) -> Dict[str, Any]:
        """Get a summary of the workflow configuration."""
        return self.triagent_graph.get_graph_summary()
    
    def get_workflow_structure(self) -> Dict[str, Any]:
        """Get information about the workflow structure."""
        return self.triagent_graph.get_workflow_structure()
    
    def execute_workflow(self, 
                        user_research_goal: str,
                        raw_data_path: Optional[str] = None,
                        target_features: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Execute the complete TriAgent workflow.
        
        Args:
            user_research_goal: The user's research goal
            raw_data_path: Path to raw data file (optional)
            target_features: List of target features (optional)
            
        Returns:
            Final workflow state with all results
        """
        self.logger.info("🚀 Starting TriAgent workflow execution...")
        
        try:
            # Create initial state
            initial_state = self._create_initial_state(user_research_goal, raw_data_path, target_features)
            
            # Execute workflow using async API since all nodes are async
            import asyncio
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                final_state = loop.run_until_complete(
                    self.triagent_graph.execute_workflow_async(initial_state)
                )
            finally:
                loop.close()
            
            # Save results
            self._save_workflow_results(final_state)
            
            self.logger.info("✅ TriAgent workflow completed successfully")
            return final_state
            
        except Exception as e:
            self.logger.error(f"❌ TriAgent workflow failed: {e}")
            raise
    
    async def execute_workflow_async(self, 
                                   user_research_goal: str,
                                   raw_data_path: Optional[str] = None,
                                   target_features: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Execute the complete TriAgent workflow asynchronously.
        
        Args:
            user_research_goal: The user's research goal
            raw_data_path: Path to raw data file (optional)
            target_features: List of target features (optional)
            
        Returns:
            Final workflow state with all results
        """
        self.logger.info("🚀 Starting async TriAgent workflow execution...")
        
        try:
            # Create initial state
            initial_state = self._create_initial_state(user_research_goal, raw_data_path, target_features)
            
            # Execute workflow asynchronously
            final_state = await self.triagent_graph.execute_workflow_async(initial_state)
            
            # Save results
            self._save_workflow_results(final_state)
            
            self.logger.info("✅ Async TriAgent workflow completed successfully")
            return final_state
            
        except Exception as e:
            self.logger.error(f"❌ Async TriAgent workflow failed: {e}")
            raise
    
    def _create_initial_state(self, 
                            user_research_goal: str,
                            raw_data_path: Optional[str] = None,
                            target_features: Optional[List[str]] = None) -> Dict[str, Any]:
        """Create the initial state for workflow execution."""
        return {
            "user_research_goal": user_research_goal,
            "raw_data_path": raw_data_path,
            "target_features": target_features or [],
            "current_stage": "initialized",
            "stage_progress": 0.0,
            "pipeline_id": self.workflow_id,
            "start_time": self.start_time.isoformat(),
            "status": "running",
            "quality_gates": {},
            "validation_errors": [],
            "research_findings": [],
            "evidence_store": [],
            "report_artifacts": []
        }
    
    def _save_workflow_results(self, final_state: Dict[str, Any]) -> None:
        """Save workflow results to output directory."""
        try:
            # Save final state
            state_file = self.output_dir / "final_state.json"
            save_json(final_state, state_file)
            
            # Save workflow summary
            summary = {
                "workflow_id": self.workflow_id,
                "start_time": self.start_time.isoformat(),
                "end_time": datetime.now().isoformat(),
                "status": final_state.get("status", "unknown"),
                "stages_completed": [
                    "scoping" if "scoping" in final_state else None,
                    "data_analysis" if "data_analysis" in final_state else None,
                "deep_research" if "deep_research" in final_state else None,
                    "report_generation" if "report_generation" in final_state else None
                ],
            "evidence_collected": len(final_state.get("evidence_store", [])),
            "topics_researched": len(final_state.get("deep_research", {}).get("assigned_topics", []) if isinstance(final_state.get("deep_research"), dict) else []),
                "final_report_generated": "final_report" in final_state
            }
            
            summary_file = self.output_dir / "workflow_summary.json"
            save_json(summary, summary_file)
            
            self.logger.info(f"✅ Workflow results saved to: {self.output_dir}")
            
        except Exception as e:
            self.logger.error(f"Failed to save workflow results: {e}")
    
    def get_workflow_status(self) -> Dict[str, Any]:
        """Get current workflow status."""
        return {
            "workflow_id": self.workflow_id,
            "start_time": self.start_time.isoformat(),
            "status": "initialized",
            "tools_available": len(self.tools),
            "agents_available": len(self.agents),
            "output_directory": str(self.output_dir)
        }
    
    def cleanup(self) -> None:
        """Clean up workflow resources."""
        self.logger.info("🧹 Cleaning up workflow resources...")
        # Add any cleanup logic here
        self.logger.info("✅ Cleanup completed") 