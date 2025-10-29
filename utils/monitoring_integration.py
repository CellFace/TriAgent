"""
Integration utilities for adding monitoring to existing TriAgent agents.
"""

import logging
from typing import Optional, Dict, Any, List
from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableConfig

from .monitoring import (
    get_monitoring_manager,
    track_llm_call,
    MonitoringCallback
)

logger = logging.getLogger(__name__)


def add_monitoring_to_config(
    config: Optional[RunnableConfig],
    agent_name: str,
    operation_name: str,
    metadata: Optional[Dict] = None
) -> RunnableConfig:
    """
    Add monitoring callback to a LangChain config.
    
    Args:
        config: Existing config or None
        agent_name: Name of the agent
        operation_name: Name of the operation
        metadata: Optional metadata to track
    
    Returns:
        Updated config with monitoring callback
    """
    manager = get_monitoring_manager()
    callback = manager.create_callback(agent_name, operation_name, metadata)
    
    callbacks = []
    
    # Add the usage metadata callback for accurate token tracking
    try:
        from langchain_core.callbacks import UsageMetadataCallbackHandler
        usage_callback = UsageMetadataCallbackHandler()
        callbacks.append(usage_callback)
        # Also add it to our monitoring callback for access
        callback.usage_callback = usage_callback
    except ImportError:
        logger.warning("UsageMetadataCallbackHandler not available")
    
    # Add our monitoring callback
    callbacks.append(callback)
    
    if config is None:
        config = RunnableConfig(callbacks=callbacks)
    else:
        if "callbacks" not in config:
            config["callbacks"] = []
        config["callbacks"].extend(callbacks)
    
    return config


class MonitoredModelWrapper:
    """
    Wrapper class for LangChain models that adds monitoring capabilities.
    This approach works with Pydantic models like ChatBedrock.
    """
    
    def __init__(self, model, agent_name: str, operation_name: str = "llm_call"):
        self._model = model
        self._agent_name = agent_name
        self._operation_name = operation_name
        
        # Copy all attributes from the original model
        for attr in dir(model):
            if not attr.startswith('_') and not callable(getattr(model, attr)):
                try:
                    setattr(self, attr, getattr(model, attr))
                except:
                    pass  # Skip attributes that can't be copied
    
    def invoke(self, input, config=None, **kwargs):
        """Synchronous invoke with monitoring."""
        config = add_monitoring_to_config(config, self._agent_name, self._operation_name)
        return self._model.invoke(input, config=config, **kwargs)
    
    async def ainvoke(self, input, config=None, **kwargs):
        """Asynchronous invoke with monitoring."""
        config = add_monitoring_to_config(config, self._agent_name, self._operation_name)
        return await self._model.ainvoke(input, config=config, **kwargs)
    
    def __getattr__(self, name):
        """Delegate all other attributes to the wrapped model."""
        return getattr(self._model, name)


def wrap_model_with_monitoring(model, agent_name: str, operation_name: str = "llm_call"):
    """
    Wrap a LangChain model with automatic monitoring.
    
    Args:
        model: LangChain model instance
        agent_name: Name of the agent using the model
        operation_name: Name of the operation (default: "llm_call")
    
    Returns:
        Wrapped model that automatically tracks metrics
    """
    try:
        # Check if model has invoke method
        if not hasattr(model, 'invoke'):
            logger.warning(f"Model {type(model)} does not have invoke method, skipping monitoring wrapper")
            return model
        
        # Check if invoke is callable
        if not callable(getattr(model, 'invoke', None)):
            logger.warning(f"Model {type(model)} invoke method is not callable, skipping monitoring wrapper")
            return model
        
        # Use wrapper class for Pydantic models
        wrapped_model = MonitoredModelWrapper(model, agent_name, operation_name)
        logger.debug(f"Successfully wrapped {type(model)} with monitoring for {agent_name}")
        return wrapped_model
        
    except Exception as e:
        logger.warning(f"Failed to wrap model {type(model)} with monitoring: {e}")
        logger.debug(f"Model attributes: {[attr for attr in dir(model) if not attr.startswith('_')]}")
        return model


class MonitoredAgent:
    """
    Mixin class to add monitoring capabilities to agents.
    
    Usage:
        class MyAgent(MonitoredAgent, BaseAgent):
            def __init__(self):
                super().__init__("my_agent")
                self.setup_monitoring()
    """
    
    def setup_monitoring(self):
        """Setup monitoring for this agent."""
        if hasattr(self, 'model') and self.model:
            self.model = wrap_model_with_monitoring(
                self.model,
                agent_name=getattr(self, 'agent_type', 'unknown_agent')
            )
        
        if hasattr(self, 'model_with_tools') and self.model_with_tools:
            self.model_with_tools = wrap_model_with_monitoring(
                self.model_with_tools,
                agent_name=getattr(self, 'agent_type', 'unknown_agent'),
                operation_name="tool_call"
            )
        
        logger.info(f"Monitoring enabled for {getattr(self, 'agent_type', 'unknown_agent')}")
    
    def get_monitoring_manager(self):
        """Get the monitoring manager."""
        return get_monitoring_manager()
    
    def print_agent_metrics(self):
        """Print metrics for this agent."""
        manager = get_monitoring_manager()
        agent_name = getattr(self, 'agent_type', 'unknown_agent')
        
        summary = manager.get_summary()
        agent_summary = summary['agent_summaries'].get(agent_name)
        
        if agent_summary:
            print(f"\n📊 Metrics for {agent_name}:")
            print(f"  Operations: {agent_summary['operation_count']}")
            print(f"  Duration: {agent_summary['total_duration']:.2f}s")
            print(f"  Tokens: {agent_summary['token_usage']['total_tokens']:,}")
            print(f"  Cost: ${agent_summary['cost_estimate']['total_cost']:.4f}")
        else:
            print(f"No metrics found for {agent_name}")


def create_monitored_model(model_name: str, agent_name: str, **kwargs):
    """
    Create a model with monitoring already enabled.
    
    Args:
        model_name: Name of the model to create
        agent_name: Name of the agent using the model
        **kwargs: Additional model parameters
    
    Returns:
        Model with monitoring enabled
    """
    from .llm_config import get_llm
    
    model = get_llm(model_name, **kwargs)
    return wrap_model_with_monitoring(model, agent_name)


def track_agent_method(agent_name: str, operation_name: Optional[str] = None):
    """
    Decorator specifically for agent methods.
    
    Args:
        agent_name: Name of the agent
        operation_name: Name of the operation (defaults to method name)
    
    Returns:
        Decorator function
    """
    from .monitoring import monitor_agent_operation
    return monitor_agent_operation(agent_name, operation_name)
