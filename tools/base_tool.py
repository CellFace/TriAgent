"""
Base tool interface for TriAgent v2.0 Framework

All tools must implement this interface for consistent agent communication.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Union
from datetime import datetime
import uuid
import logging
from pathlib import Path


class BaseTool(ABC):
    """Base class for all tools in the TriAgent v2.0 framework."""
    
    def __init__(self, tool_name: str, tool_type: str, config: Optional[Dict[str, Any]] = None):
        """Initialize the base tool."""
        self.tool_id = str(uuid.uuid4())
        self.tool_name = tool_name
        self.tool_type = tool_type
        self.config = config or {}
        self.created_at = datetime.now()
        self.last_used = None
        self.usage_count = 0
        self.error_count = 0
        
        # Setup logging
        self._setup_logging()
        
        # Setup output directory
        self.output_dir = self._setup_output_directory()
        
        self.logger.info(f"Tool {tool_name} initialized with ID: {self.tool_id}")
    
    @abstractmethod
    async def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute the tool with input data and return results.
        
        Args:
            input_data: Dictionary containing tool-specific input parameters
            
        Returns:
            Dictionary containing tool execution results
        """
        pass
    
    def get_status(self) -> Dict[str, Any]:
        """Get current status of the tool."""
        return {
            "tool_id": self.tool_id,
            "tool_name": self.tool_name,
            "tool_type": self.tool_type,
            "created_at": self.created_at.isoformat(),
            "last_used": self.last_used.isoformat() if self.last_used else None,
            "usage_count": self.usage_count,
            "error_count": self.error_count,
            "success_rate": (self.usage_count - self.error_count) / max(self.usage_count, 1),
            "output_directory": str(self.output_dir)
        }
    
    def _record_usage(self, success: bool = True) -> None:
        """Record tool usage for metrics."""
        self.last_used = datetime.now()
        self.usage_count += 1
        if not success:
            self.error_count += 1
    
    def _setup_logging(self) -> None:
        """Setup logging for the tool."""
        # Create logs directory
        logs_dir = Path("data/output/logs")
        logs_dir.mkdir(parents=True, exist_ok=True)
        
        # Create log file for this tool
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = logs_dir / f"{self.tool_name}_{self.tool_id}_{timestamp}.log"
        
        # Configure logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        
        self.logger = logging.getLogger(f"{self.tool_name}_{self.tool_id}")
        self.logger.info(f"Logging initialized: {log_file}")
    
    def _setup_output_directory(self) -> Path:
        """Setup output directory for the tool."""
        output_dir = Path("data/output") / self.tool_name / self.tool_id
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir
    
    def cleanup(self) -> None:
        """Cleanup resources used by the tool."""
        self.logger.info(f"Cleaning up tool: {self.tool_name}")
        # Override in subclasses if needed


class DataProcessingTool(BaseTool):
    """Base class for data processing tools."""
    
    def __init__(self, tool_name: str, config: Optional[Dict[str, Any]] = None):
        super().__init__(tool_name, "data_processing", config)
        self.supported_formats = self.config.get("supported_formats", [])
        self.max_file_size = self.config.get("max_file_size")
    
    @abstractmethod
    async def validate_input(self, input_data: Dict[str, Any]) -> bool:
        """Validate input data before processing."""
        pass
    
    def get_capabilities(self) -> Dict[str, Any]:
        """Get tool capabilities and limitations."""
        return {
            "tool_name": self.tool_name,
            "tool_type": self.tool_type,
            "supported_formats": self.supported_formats,
            "max_file_size": self.max_file_size,
            "status": "active"
        }


class AnalysisTool(BaseTool):
    """Base class for analysis tools."""
    
    def __init__(self, tool_name: str, config: Optional[Dict[str, Any]] = None):
        super().__init__(tool_name, "analysis", config)
        self.analysis_types = self.config.get("analysis_types", [])
        self.output_formats = self.config.get("output_formats", [])
    
    def get_capabilities(self) -> Dict[str, Any]:
        """Get tool capabilities and limitations."""
        return {
            "tool_name": self.tool_name,
            "tool_type": self.tool_type,
            "analysis_types": self.analysis_types,
            "output_formats": self.output_formats,
            "status": "active"
        }


class RetrievalTool(BaseTool):
    """Base class for information retrieval tools."""
    
    def __init__(self, tool_name: str, config: Optional[Dict[str, Any]] = None):
        super().__init__(tool_name, "retrieval", config)
        self.sources = self.config.get("sources", [])
        self.max_results = self.config.get("max_results", 100)
    
    def get_capabilities(self) -> Dict[str, Any]:
        """Get tool capabilities and limitations."""
        return {
            "tool_name": self.tool_name,
            "tool_type": self.tool_type,
            "sources": self.sources,
            "max_results": self.max_results,
            "status": "active"
        }


class QualityAssessmentTool(BaseTool):
    """Base class for quality assessment tools."""
    
    def __init__(self, tool_name: str, config: Optional[Dict[str, Any]] = None):
        super().__init__(tool_name, "quality_assessment", config)
        self.assessment_types = self.config.get("assessment_types", [])
        self.thresholds = self.config.get("thresholds", {})
    
    def get_capabilities(self) -> Dict[str, Any]:
        """Get tool capabilities and limitations."""
        return {
            "tool_name": self.tool_name,
            "tool_type": self.tool_type,
            "assessment_types": self.assessment_types,
            "thresholds": self.thresholds,
            "status": "active"
        }


class MockTool(BaseTool):
    """Mock tool for testing purposes."""
    
    def __init__(self, tool_name: str, mock_results: Optional[Dict[str, Any]] = None):
        super().__init__(tool_name, "mock")
        self.mock_results = mock_results or {"status": "success", "message": "Mock tool executed"}
    
    async def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Execute mock tool and return predefined results."""
        self.logger.info(f"Mock tool {self.tool_name} executed with input: {input_data}")
        self._record_usage(success=True)
        return self.mock_results.copy() 