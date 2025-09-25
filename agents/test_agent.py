"""
Test Agent Implementation

A simple concrete agent implementation for testing the BaseAgent class.
"""

from .base_agent import BaseAgent
from typing import Dict, Any


class TestAgent(BaseAgent):
    """Simple test agent implementation."""
    
    async def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Process input data and return results."""
        return {
            "status": "success",
            "message": f"Test agent processed: {input_data}",
            "agent_id": self.agent_id,
            "agent_type": self.agent_type
        } 