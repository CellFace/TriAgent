"""
Main Graph Construction for TriAgent Framework

This module constructs the complete workflow graph by combining nodes and edges.
"""

import logging
from typing import Dict, Any, Optional
from pathlib import Path

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver

from .state import TriAgentState
from .nodes import WorkflowNodes
from .edges import WorkflowEdges


class TriAgentGraph:
    """
    Main graph constructor for the TriAgent framework.
    
    This class builds the complete workflow graph by combining:
    - Workflow nodes (stages)
    - Workflow edges (connections)
    - State management
    """
    
    def __init__(self, agents: Dict[str, Any], tools: Dict[str, Any], logger: logging.Logger):
        """Initialize the graph constructor."""
        self.agents = agents
        self.tools = tools
        self.logger = logger
        
        # Initialize workflow components
        self.workflow_nodes = WorkflowNodes(agents, tools, logger)
        self.workflow_edges = WorkflowEdges()
        
        # Build the workflow graph
        self.workflow_graph = self._build_workflow_graph()
        
        # Validate the graph
        self._validate_graph()
    
    def _build_workflow_graph(self) -> StateGraph:
        """
        Build the complete TriAgent workflow graph.
        
        Returns:
            StateGraph with all nodes and edges configured
        """
        self.logger.info("🔧 Building TriAgent workflow graph...")
        
        # Create the workflow graph
        workflow = StateGraph(TriAgentState)
        
        # Add all workflow nodes
        self._add_workflow_nodes(workflow)
        
        # Add all workflow edges
        self.workflow_edges.add_workflow_edges(workflow)
        
        # Compile the workflow with checkpointer for interrupts
        checkpointer = InMemorySaver()
        compiled_workflow = workflow.compile(checkpointer=checkpointer)
        
        self.logger.info("✅ Workflow graph built and compiled successfully with checkpointer")
        
        return compiled_workflow
    
    def _add_workflow_nodes(self, workflow: StateGraph) -> None:
        """
        Add all workflow nodes to the StateGraph.
        
        Args:
            workflow: The StateGraph to add nodes to
        """
        self.logger.info("📋 Adding workflow nodes...")
        
        # Add scoping node
        workflow.add_node("scoping", self.workflow_nodes.scoping_node)
        self.logger.info("   ✅ Added scoping node")
        
        # Add data analysis node
        workflow.add_node("data_analysis", self.workflow_nodes.data_analysis_node)
        self.logger.info("   ✅ Added data analysis node")
        
        # Add deep research node (replaces supervisor + execution)
        workflow.add_node("deep_research", self.workflow_nodes.deep_research_node)
        self.logger.info("   ✅ Added deep research node")
        
        # Add report generation node
        workflow.add_node("report_generation", self.workflow_nodes.report_generation_node)
        self.logger.info("   ✅ Added report generation node")
        
        self.logger.info(f"📋 All {len(workflow.nodes)} workflow nodes added successfully")
    
    def _validate_graph(self) -> None:
        """Validate the constructed workflow graph."""
        self.logger.info("🔍 Validating workflow graph...")
        
        # Get validation results
        validation_result = self.workflow_edges.validate_workflow_edges(self.workflow_graph)
        
        if validation_result["valid"]:
            self.logger.info("✅ Workflow graph validation passed")
            self.logger.info(f"   📊 Nodes: {validation_result['total_nodes']}")
            self.logger.info(f"   🔗 Edges: {validation_result['total_edges']}")
        else:
            self.logger.error("❌ Workflow graph validation failed")
            self.logger.error(f"   Missing edges: {validation_result['missing_edges']}")
            raise ValueError("Workflow graph validation failed")
    
    def get_workflow_graph(self) -> StateGraph:
        """
        Get the constructed workflow graph.
        
        Returns:
            Compiled StateGraph ready for execution
        """
        return self.workflow_graph
    
    def get_workflow_structure(self) -> Dict[str, Any]:
        """
        Get information about the workflow structure.
        
        Returns:
            Dictionary describing the workflow structure
        """
        return self.workflow_edges.get_workflow_structure()
    
    def get_graph_summary(self) -> Dict[str, Any]:
        """
        Get a summary of the constructed graph.
        
        Returns:
            Dictionary with graph summary information
        """
        validation_result = self.workflow_edges.validate_workflow_edges(self.workflow_graph)
        
        return {
            "graph_name": "TriAgent v2.0 Workflow Graph",
            "version": "2.0.0",
            "status": "constructed",
            "validation": validation_result,
            "structure": self.get_workflow_structure(),
            "agents_configured": list(self.agents.keys()),
            "tools_configured": list(self.tools.keys())
        }
    
    def execute_workflow(self, initial_state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute the workflow with the given initial state.
        
        Args:
            initial_state: Initial state for workflow execution
            
        Returns:
            Final state after workflow execution
        """
        self.logger.info("🚀 Executing TriAgent workflow...")
        
        try:
            # Execute the workflow
            final_state = self.workflow_graph.invoke(initial_state)
            
            self.logger.info("✅ Workflow execution completed successfully")
            return final_state
            
        except Exception as e:
            self.logger.error(f"❌ Workflow execution failed: {e}")
            raise
    
    async def execute_workflow_async(self, initial_state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute the workflow asynchronously with the given initial state.
        
        Args:
            initial_state: Initial state for workflow execution
            
        Returns:
            Final state after workflow execution
        """
        self.logger.info("🚀 Executing TriAgent workflow asynchronously...")
        
        try:
            # Execute the workflow asynchronously
            final_state = await self.workflow_graph.ainvoke(initial_state)
            
            self.logger.info("✅ Async workflow execution completed successfully")
            return final_state
            
        except Exception as e:
            self.logger.error(f"❌ Async workflow execution failed: {e}")
            raise 