"""
Base Agent Class for TriAgent Framework

This module provides the base class that all TriAgent agents inherit from,
ensuring consistent interfaces and common functionality across the system.
"""

import asyncio
import logging
import uuid
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List, Union
from typing_extensions import TypedDict

from langchain.chat_models import init_chat_model
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.tools import BaseTool

# Import monitoring utilities (prefer package-relative to ensure a single module instance)
try:
    from ..utils.monitoring import get_monitoring_manager, track_llm_call
    from ..utils.monitoring_integration import wrap_model_with_monitoring
    MONITORING_AVAILABLE = True
except ImportError:
    try:
        # Fallback for script-style execution
        from utils.monitoring import get_monitoring_manager, track_llm_call
        from utils.monitoring_integration import wrap_model_with_monitoring
        MONITORING_AVAILABLE = True
    except ImportError:
        MONITORING_AVAILABLE = False
        get_monitoring_manager = None
        track_llm_call = None
        wrap_model_with_monitoring = None


class AgentConfig(TypedDict):
    """Configuration for agent initialization."""
    
    model_name: str
    temperature: float
    max_tokens: Optional[int]
    system_prompt: str
    tools: List[BaseTool]
    memory_enabled: bool
    output_dir: str


class AgentState(TypedDict):
    """Base state for all agents."""
    
    agent_id: str
    agent_type: str
    status: str
    start_time: datetime
    messages: List[BaseMessage]
    outputs: Dict[str, Any]
    errors: List[str]


class BaseAgent(ABC):
    """
    Base class for all TriAgent agents.
    
    Provides common functionality including:
    - Model initialization and management
    - Tool handling
    - State management
    - Logging and error handling
    - Memory management
    """
    
    def __init__(
        self,
        agent_type: str,
        config: Optional[AgentConfig] = None,
        agent_id: Optional[str] = None
    ):
        """Initialize the base agent."""
        self.agent_type = agent_type
        self.agent_id = agent_id or str(uuid.uuid4())
        self.status = "initialized"
        self.start_time = datetime.now()
        
        # Set default configuration (values will be overridden by centralized Configuration where used)
        self.config = config or AgentConfig(
            model_name="anthropic:claude-sonnet-4-20250514",
            temperature=0.0,
            max_tokens=None,
            system_prompt=self._get_default_system_prompt(),
            tools=[],
            memory_enabled=True,
            output_dir="data/output"
        )
        
        # Initialize components
        self._setup_logging()
        self._setup_model()
        self._setup_tools()
        self._setup_memory()
        self._setup_output_directory()
        self._setup_monitoring()
        
        # State tracking
        self.state: AgentState = {
            "agent_id": self.agent_id,
            "agent_type": self.agent_type,
            "status": self.status,
            "start_time": self.start_time,
            "messages": [],
            "outputs": {},
            "errors": []
        }
        
        self.logger.info(f"Initialized {self.agent_type} agent with ID: {self.agent_id}")
    
    def _setup_logging(self):
        """Setup logging for the agent."""
        # Create logs directory
        logs_dir = Path(self.config["output_dir"]) / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        
        # Create a unique log file for this agent session
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = logs_dir / f"{self.agent_type}_{self.agent_id}_{timestamp}.log"
        
        # Configure logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        
        self.logger = logging.getLogger(f"{self.agent_type}_{self.agent_id}")
        self.logger.info(f"Logging initialized: {log_file}")
    
    def _setup_monitoring(self):
        """Setup monitoring for this agent."""
        if not MONITORING_AVAILABLE:
            self.logger.warning("Monitoring utilities not available - skipping monitoring setup")
            return
        
        try:
            # Wrap models with monitoring
            if hasattr(self, 'model') and self.model:
                try:
                    self.model = wrap_model_with_monitoring(
                        self.model,
                        agent_name=self.agent_type
                    )
                    self.logger.info(f"Monitoring enabled for {self.agent_type} model")
                except Exception as e:
                    self.logger.warning(f"Failed to wrap model with monitoring: {e}")
                    self.logger.debug(f"Model type: {type(self.model)}, has invoke: {hasattr(self.model, 'invoke')}")
            
            if hasattr(self, 'model_with_tools') and self.model_with_tools:
                try:
                    self.model_with_tools = wrap_model_with_monitoring(
                        self.model_with_tools,
                        agent_name=self.agent_type,
                        operation_name="tool_call"
                    )
                    self.logger.info(f"Monitoring enabled for {self.agent_type} model_with_tools")
                except Exception as e:
                    self.logger.warning(f"Failed to wrap model_with_tools with monitoring: {e}")
                    self.logger.debug(f"Model_with_tools type: {type(self.model_with_tools)}, has invoke: {hasattr(self.model_with_tools, 'invoke')}")
            
            # Initialize monitoring manager reference
            self.monitoring_manager = get_monitoring_manager()
            
        except Exception as e:
            self.logger.warning(f"Failed to setup monitoring: {e}")
    
    def _setup_model(self):
        """Initialize the language model."""
        try:
            # Prefer centralized LLM manager (routes Anthropic via Bedrock)
            try:
                from utils.llm_config import get_llm  # Lazy import to ensure .env is loaded there
            except Exception as e:
                get_llm = None
                self.logger.warning(f"LLM manager unavailable, will fallback to init_chat_model: {e}")
            
            configured_name: str = self.config["model_name"]
            temperature = self.config["temperature"]
            max_tokens = self.config.get("max_tokens")
            
            model = None
            # Map provider-prefixed names to registry names when using Bedrock
            def _map_to_registry(name: str) -> str:
                if name.startswith("anthropic:"):
                    base = name.split(":", 1)[1]
                    mapping = {
                        "claude-sonnet-4-20250514": "claude-4-sonnet",
                        "claude-opus-4-20250514": "claude-4-opus",
                        "claude-opus-4-1-20250805": "claude-opus-4-1",
                        "claude-3-7-sonnet-20250219": "claude-3-7-sonnet",
                        "claude-3-sonnet-20240229": "claude-3-sonnet",
                        "claude-3-5-sonnet-20241022": "claude-3-5-sonnet",
                    }
                    # Exact match first, then prefix match fallback
                    if base in mapping:
                        return mapping[base]
                    for k, v in mapping.items():
                        if base.startswith(k):
                            return v
                    return "claude-4-sonnet"
                if name.startswith("openai:"):
                    # Use OpenAI registry names
                    base = name.split(":", 1)[1]
                    # Common mappings
                    openai_map = {
                        "gpt-4o": "gpt-4o",
                        "gpt-5": "gpt-5",
                        "gpt-5-mini": "gpt-5-mini",
                        "o3": "o3",
                        "o3-deep-research": "o3-deep-research",
                    }
                    return openai_map.get(base, base)
                # Un-prefixed names pass through
                return name
            
            if get_llm is not None:
                registry_name = _map_to_registry(configured_name)
                kwargs: Dict[str, Any] = {}
                if max_tokens is not None:
                    kwargs["max_tokens"] = max_tokens
                if temperature is not None:
                    kwargs["temperature"] = temperature
                model = get_llm(registry_name, **kwargs)
            
            if model is None:
                # Fallback to generic init_chat_model
                model_params = {
                    "model": configured_name,
                    "temperature": temperature,
                }
                if max_tokens is not None:
                    model_params["max_tokens"] = max_tokens
                model = init_chat_model(**model_params)
            
            self.model = model
            # Bind tools if available
            if self.config["tools"]:
                self.model_with_tools = self.model.bind_tools(self.config["tools"])
            else:
                self.model_with_tools = self.model
            
            self.logger.info(f"Model initialized: {configured_name}")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize model: {e}")
            self.logger.error("Model is not available for this agent. Check AWS credentials or TRIAGENT_CONFIG_FILE.")
            self.model = None
            self.model_with_tools = None
    
    def _setup_tools(self):
        """Setup tools for the agent."""
        self.tools = self.config["tools"]
        self.logger.info(f"Tools initialized: {len(self.tools)} tools available")
    
    def _setup_memory(self):
        """Setup memory management if enabled."""
        self.memory_enabled = self.config["memory_enabled"]
        if self.memory_enabled:
            # TODO: Implement memory management
            self.logger.info("Memory management enabled")
        else:
            self.logger.info("Memory management disabled")
    
    def _setup_output_directory(self):
        """Setup output directory for the agent."""
        # Resolve output directory relative to framework root
        framework_root = Path(__file__).parent.parent
        output_dir_path = framework_root / self.config["output_dir"]
        
        # For report generation agent, use direct path without agent_type/agent_id subdirs
        if self.agent_type == "report_generation_agent":
            self.output_dir = output_dir_path
        else:
            self.output_dir = output_dir_path / self.agent_type / self.agent_id
            
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger.info(f"Output directory: {self.output_dir}")
    
    def _get_default_system_prompt(self) -> str:
        """Get default system prompt for the agent."""
        return f"""You are a {self.agent_type} agent in the TriAgent research framework.

Your role is to assist with research and analysis tasks by following these principles:
1. Be thorough and systematic in your approach
2. Always provide evidence for your claims
3. Use available tools effectively
4. Maintain high quality standards
5. Communicate clearly and concisely

Current time: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}"""
    
    @abstractmethod
    async def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process input data and return results.
        
        This method must be implemented by all subclasses.
        
        Args:
            input_data: Input data for processing
            
        Returns:
            Dictionary containing processing results
        """
        pass
    
    async def invoke(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Main entry point for agent invocation.
        
        Wraps the process method with error handling and state management.
        
        Args:
            input_data: Input data for processing
            
        Returns:
            Dictionary containing processing results
        """
        # Setup monitoring if available
        if MONITORING_AVAILABLE and hasattr(self, 'monitoring_manager'):
            with self.monitoring_manager.track_operation(self.agent_type, "invoke"):
                return await self._invoke_with_monitoring(input_data)
        else:
            return await self._invoke_without_monitoring(input_data)
    
    async def _invoke_with_monitoring(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Invoke with monitoring enabled."""
        try:
            self.status = "running"
            self.logger.info(f"Starting processing for {self.agent_type}")
            
            # Add input to state
            self.state["messages"].append(
                HumanMessage(content=str(input_data))
            )
            
            # Process the input
            result = await self.process(input_data)
            
            # Update state
            self.state["outputs"].update(result)
            self.state["status"] = "completed"
            
            # Add output to state
            self.state["messages"].append(
                AIMessage(content=str(result))
            )
            
            self.logger.info(f"Processing completed successfully")
            return result
            
        except Exception as e:
            self.status = "failed"
            self.state["status"] = "failed"
            self.state["errors"].append(str(e))
            
            self.logger.error(f"Processing failed: {e}")
            raise
    
    async def _invoke_without_monitoring(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Invoke without monitoring (fallback)."""
        try:
            self.status = "running"
            self.logger.info(f"Starting processing for {self.agent_type}")
            
            # Add input to state
            self.state["messages"].append(
                HumanMessage(content=str(input_data))
            )
            
            # Process the input
            result = await self.process(input_data)
            
            # Update state
            self.state["outputs"].update(result)
            self.state["status"] = "completed"
            
            # Add output to state
            self.state["messages"].append(
                AIMessage(content=str(result))
            )
            
            self.logger.info(f"Processing completed successfully")
            return result
            
        except Exception as e:
            self.status = "failed"
            self.state["status"] = "failed"
            self.state["errors"].append(str(e))
            
            self.logger.error(f"Processing failed: {e}")
            raise
    
    def add_message(self, message: BaseMessage):
        """Add a message to the agent's conversation history."""
        self.state["messages"].append(message)
    
    def get_state(self) -> AgentState:
        """Get the current agent state."""
        return self.state.copy()
    
    def save_state(self, filename: Optional[str] = None) -> str:
        """Save the current agent state to a file."""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"state_{self.agent_type}_{timestamp}.json"
        
        filepath = self.output_dir / filename
        
        import json
        with open(filepath, 'w') as f:
            json.dump(self.state, f, indent=2, default=str)
        
        self.logger.info(f"State saved to: {filepath}")
        return str(filepath)
    
    def load_state(self, filepath: str):
        """Load agent state from a file."""
        import json
        with open(filepath, 'r') as f:
            loaded_state = json.load(f)
        
        # Update current state
        self.state.update(loaded_state)
        self.logger.info(f"State loaded from: {filepath}")
    
    def get_tool_by_name(self, tool_name: str) -> Optional[BaseTool]:
        """Get a tool by name."""
        for tool in self.tools:
            if tool.name == tool_name:
                return tool
        return None
    
    def get_monitoring_manager(self):
        """Get the monitoring manager if available."""
        if MONITORING_AVAILABLE and hasattr(self, 'monitoring_manager'):
            return self.monitoring_manager
        return None
    
    def print_agent_metrics(self):
        """Print metrics for this agent."""
        if not MONITORING_AVAILABLE or not hasattr(self, 'monitoring_manager'):
            self.logger.warning("Monitoring not available")
            return
        
        summary = self.monitoring_manager.get_summary()
        agent_summary = summary['agent_summaries'].get(self.agent_type)
        
        if agent_summary:
            print(f"\n📊 Metrics for {self.agent_type}:")
            print(f"  Operations: {agent_summary['operation_count']}")
            print(f"  Duration: {agent_summary['total_duration']:.2f}s")
            print(f"  Tokens: {agent_summary['token_usage']['total_tokens']:,}")
            print(f"  Cost: ${agent_summary['cost_estimate']['total_cost']:.4f}")
        else:
            print(f"No metrics found for {self.agent_type}")
    
    def track_llm_call(self, operation_name: str, metadata: Optional[Dict] = None):
        """Create a monitoring context for LLM calls."""
        if MONITORING_AVAILABLE and hasattr(self, 'monitoring_manager'):
            return track_llm_call(self.agent_type, operation_name, metadata)
        else:
            # Return a no-op context manager
            from contextlib import nullcontext
            return nullcontext()
    
    def validate_input(self, input_data: Dict[str, Any]) -> bool:
        """
        Validate input data.
        
        Override this method in subclasses to add specific validation logic.
        
        Args:
            input_data: Input data to validate
            
        Returns:
            True if input is valid, False otherwise
        """
        # Basic validation - ensure input_data is a dictionary
        if not isinstance(input_data, dict):
            self.logger.error("Input data must be a dictionary")
            return False
        
        return True
    
    def cleanup(self):
        """Cleanup resources used by the agent."""
        self.status = "stopped"
        self.logger.info(f"Agent {self.agent_id} cleaned up")
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.cleanup()
    
    def __repr__(self):
        return f"{self.__class__.__name__}(agent_type='{self.agent_type}', id='{self.agent_id}')" 