"""
Comprehensive Monitoring System for TriAgent Framework

Tracks token usage and execution time across all LLM calls and agent stages.
Supports both AWS Bedrock and OpenAI models through LangChain.
"""

import os
import json
import time
import logging
from pathlib import Path
from typing import Dict, Any, Optional, List, Callable
from dataclasses import dataclass, field, asdict
from datetime import datetime
from contextlib import contextmanager
from functools import wraps
import threading

# LangChain imports for callbacks
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_core.outputs import LLMResult


# Configure logging
logger = logging.getLogger(__name__)


@dataclass
class TokenUsage:
    """Token usage statistics for a single LLM call."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    
    def __add__(self, other: 'TokenUsage') -> 'TokenUsage':
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens
        )


@dataclass
class CostEstimate:
    """Cost estimation for LLM usage."""
    input_cost: float = 0.0  # Cost in USD
    output_cost: float = 0.0
    total_cost: float = 0.0
    
    def __add__(self, other: 'CostEstimate') -> 'CostEstimate':
        return CostEstimate(
            input_cost=self.input_cost + other.input_cost,
            output_cost=self.output_cost + other.output_cost,
            total_cost=self.total_cost + other.total_cost
        )


@dataclass
class ExecutionMetrics:
    """Execution metrics for a single operation."""
    start_time: float
    end_time: Optional[float] = None
    duration: float = 0.0  # in seconds
    token_usage: TokenUsage = field(default_factory=TokenUsage)
    cost_estimate: CostEstimate = field(default_factory=CostEstimate)
    model_name: str = ""
    operation_name: str = ""
    agent_name: str = ""
    sub_agent_name: Optional[str] = None
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def finish(self, end_time: Optional[float] = None):
        """Mark the operation as finished."""
        self.end_time = end_time or time.time()
        self.duration = self.end_time - self.start_time
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "start_time": datetime.fromtimestamp(self.start_time).isoformat(),
            "end_time": datetime.fromtimestamp(self.end_time).isoformat() if self.end_time else None,
            "duration": self.duration,
            "token_usage": asdict(self.token_usage),
            "cost_estimate": asdict(self.cost_estimate),
            "model_name": self.model_name,
            "operation_name": self.operation_name,
            "agent_name": self.agent_name,
            "sub_agent_name": self.sub_agent_name,
            "error": self.error,
            "metadata": self.metadata
        }


class MonitoringCallback(BaseCallbackHandler):
    """
    LangChain callback handler for monitoring token usage and execution time.
    Works with both AWS Bedrock and OpenAI models.
    Uses UsageMetadataCallbackHandler for accurate token tracking.
    """
    
    def __init__(self, agent_name: str = "", operation_name: str = "", metadata: Optional[Dict] = None):
        super().__init__()
        self.agent_name = agent_name
        self.operation_name = operation_name
        self.metadata = metadata or {}
        self.start_time = time.time()
        self.metrics = ExecutionMetrics(
            start_time=self.start_time,
            agent_name=agent_name,
            operation_name=operation_name,
            metadata=self.metadata
        )
        self.llm_starts = {}
        
        # Initialize usage metadata callback for accurate token tracking
        try:
            from langchain_core.callbacks import UsageMetadataCallbackHandler
            self.usage_callback = UsageMetadataCallbackHandler()
        except ImportError:
            logger.warning("UsageMetadataCallbackHandler not available, falling back to basic tracking")
            self.usage_callback = None
        
    def on_llm_start(self, serialized: Dict[str, Any], prompts: List[str], **kwargs) -> None:
        """Called when LLM starts running."""
        run_id = kwargs.get("run_id", "unknown")
        self.llm_starts[run_id] = time.time()
        model_name = serialized.get("id", ["unknown"])[-1] if isinstance(serialized.get("id"), list) else serialized.get("name", "unknown")
        
        # Extract actual model ID from kwargs if available
        if "kwargs" in serialized and "model_id" in serialized["kwargs"]:
            model_name = serialized["kwargs"]["model_id"]
        
        self.metrics.model_name = model_name
        logger.debug(f"LLM started: {model_name} for {self.agent_name}/{self.operation_name}")
        logger.debug(f"Serialized model info: {serialized}")
    
    def on_llm_end(self, response: LLMResult, **kwargs) -> None:
        """Called when LLM ends running."""
        run_id = kwargs.get("run_id", "unknown")
        
        # Calculate duration
        if run_id in self.llm_starts:
            duration = time.time() - self.llm_starts[run_id]
            del self.llm_starts[run_id]
        
        # Extract token usage using multiple methods for better accuracy
        token_usage = None
        
        # Method 1: Try UsageMetadataCallbackHandler first (most accurate)
        if self.usage_callback and hasattr(self.usage_callback, 'usage_metadata'):
            try:
                usage_metadata = self.usage_callback.usage_metadata
                if usage_metadata:
                    # UsageMetadataCallbackHandler returns a dict with model names as keys
                    # We need to extract the first (and usually only) model's usage
                    for model_key, usage_data in usage_metadata.items():
                        token_usage = TokenUsage(
                            prompt_tokens=usage_data.get("input_tokens", 0),
                            completion_tokens=usage_data.get("output_tokens", 0),
                            total_tokens=usage_data.get("total_tokens", 0)
                        )
                        break  # Use the first model's data
            except Exception as e:
                logger.debug(f"Failed to get usage metadata from callback: {e}")
        
        # Method 2: Fallback to response.llm_output
        if not token_usage or token_usage.total_tokens == 0:
            if response.llm_output and "token_usage" in response.llm_output:
                usage = response.llm_output["token_usage"]
                token_usage = TokenUsage(
                    prompt_tokens=usage.get("prompt_tokens", 0),
                    completion_tokens=usage.get("completion_tokens", 0),
                    total_tokens=usage.get("total_tokens", 0)
                )
        
        # Method 3: Try to extract from usage_metadata in response
        if not token_usage or token_usage.total_tokens == 0:
            if hasattr(response, 'usage_metadata') and response.usage_metadata:
                usage_metadata = response.usage_metadata
                token_usage = TokenUsage(
                    prompt_tokens=usage_metadata.get("input_tokens", 0),
                    completion_tokens=usage_metadata.get("output_tokens", 0),
                    total_tokens=usage_metadata.get("total_tokens", 0)
                )
        
        # Method 4: Try response_metadata for OpenAI models
        if not token_usage or token_usage.total_tokens == 0:
            if hasattr(response, 'response_metadata') and response.response_metadata:
                response_metadata = response.response_metadata
                if 'token_usage' in response_metadata:
                    token_data = response_metadata['token_usage']
                    token_usage = TokenUsage(
                        prompt_tokens=token_data.get("prompt_tokens", 0),
                        completion_tokens=token_data.get("completion_tokens", 0),
                        total_tokens=token_data.get("total_tokens", 0)
                    )
        
        # Set token usage
        if token_usage:
            self.metrics.token_usage = token_usage
            
            # Estimate costs based on model type
            self.metrics.cost_estimate = self._estimate_cost(
                self.metrics.model_name,
                self.metrics.token_usage
            )
        
        # Update duration
        self.metrics.duration = duration
        
        # Add completed metrics to the global monitoring manager
        manager = get_monitoring_manager()
        if manager:
            manager.add_metrics(self.metrics)
        
        logger.debug(f"LLM ended: {self.metrics.model_name} - Tokens: {self.metrics.token_usage.total_tokens if self.metrics.token_usage else 0}")
    
    def on_llm_error(self, error: Exception, **kwargs) -> None:
        """Called when LLM errors."""
        self.metrics.error = str(error)
        logger.error(f"LLM error in {self.agent_name}/{self.operation_name}: {error}")
    
    def _estimate_cost(self, model_name: str, usage: TokenUsage) -> CostEstimate:
        """
        Estimate cost based on model pricing.
        Prices are approximate and as of October 2024.
        """
        # Pricing per 1M tokens (input, output)
        pricing = {
            # AWS Bedrock Claude models
            "claude-4-sonnet": (3.00, 15.00),
            "claude-4-opus": (15.00, 75.00),
            "claude-opus-4-1": (15.00, 75.00),
            "claude-3-7-sonnet": (3.00, 15.00),
            "claude-3-5-sonnet": (3.00, 15.00),
            "claude-3-sonnet": (3.00, 15.00),
            "claude-3-haiku": (0.25, 1.25),
            
            # OpenAI models
            "gpt-4o": (2.50, 10.00),
            "gpt-4o-mini": (0.15, 0.60),
            "gpt-5": (5.00, 15.00),
            "gpt-5-mini": (1.00, 3.00),
            "o3": (10.00, 40.00),
            "o3-mini": (1.00, 4.00),
            "o3-deep-research": (20.00, 80.00),
        }
        
        # Find matching pricing
        input_price, output_price = (0.0, 0.0)
        
        # Normalize model name for matching
        normalized_name = model_name.lower()
        
        # Handle specific model name patterns
        if "claude-sonnet-4" in normalized_name or "claude-4-sonnet" in normalized_name:
            input_price, output_price = pricing["claude-4-sonnet"]
        elif "claude-3-5-sonnet" in normalized_name:
            input_price, output_price = pricing["claude-3-5-sonnet"]
        elif "claude-3-sonnet" in normalized_name:
            input_price, output_price = pricing["claude-3-sonnet"]
        elif "claude-3-haiku" in normalized_name:
            input_price, output_price = pricing["claude-3-haiku"]
        elif "gpt-4o-mini" in normalized_name:
            input_price, output_price = pricing["gpt-4o-mini"]
        elif "gpt-4o" in normalized_name:
            input_price, output_price = pricing["gpt-4o"]
        elif "gpt-5" in normalized_name:
            input_price, output_price = pricing["gpt-5"]
        else:
            # Fallback to partial matching
            for key, (inp, out) in pricing.items():
                if key.lower() in normalized_name:
                    input_price, output_price = inp, out
                    break
        
        # Calculate costs
        input_cost = (usage.prompt_tokens / 1_000_000) * input_price
        output_cost = (usage.completion_tokens / 1_000_000) * output_price
        
        # Debug logging
        logger.debug(f"Cost calculation for {model_name}: input_price={input_price}, output_price={output_price}, tokens={usage.total_tokens}")
        
        return CostEstimate(
            input_cost=input_cost,
            output_cost=output_cost,
            total_cost=input_cost + output_cost
        )
    
    def get_metrics(self) -> ExecutionMetrics:
        """Get the current metrics."""
        if not self.metrics.end_time:
            self.metrics.finish()
        return self.metrics


class MonitoringManager:
    """
    Central monitoring manager for the TriAgent framework.
    Aggregates metrics across all agents and stages.
    """
    
    def __init__(self, output_dir: Optional[Path] = None):
        self.output_dir = output_dir or Path("data/output/monitoring")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.metrics_history: List[ExecutionMetrics] = []
        self.agent_metrics: Dict[str, List[ExecutionMetrics]] = {}
        self.lock = threading.Lock()
        
        # Session tracking
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_start = time.time()
        
        logger.info(f"MonitoringManager initialized. Session ID: {self.session_id}")
    
    def add_metrics(self, metrics: ExecutionMetrics):
        """Add execution metrics to the monitoring manager."""
        with self.lock:
            self.metrics_history.append(metrics)
            
            # Group by agent
            agent_name = metrics.agent_name
            if agent_name not in self.agent_metrics:
                self.agent_metrics[agent_name] = []
            self.agent_metrics[agent_name].append(metrics)
            
            logger.debug(f"Added metrics for {agent_name}: {metrics.token_usage.total_tokens if metrics.token_usage else 0} tokens")
    
    def record_metrics(self, metrics: ExecutionMetrics):
        """Record metrics from an operation."""
        with self.lock:
            self.metrics_history.append(metrics)
            
            # Organize by agent
            agent_key = metrics.agent_name or "unknown"
            if agent_key not in self.agent_metrics:
                self.agent_metrics[agent_key] = []
            self.agent_metrics[agent_key].append(metrics)
    
    def create_callback(self, agent_name: str, operation_name: str, metadata: Optional[Dict] = None) -> MonitoringCallback:
        """Create a monitoring callback for an LLM operation."""
        return MonitoringCallback(agent_name=agent_name, operation_name=operation_name, metadata=metadata)
    
    @contextmanager
    def track_operation(self, agent_name: str, operation_name: str, metadata: Optional[Dict] = None):
        """
        Context manager for tracking an operation.
        
        Usage:
            with monitoring_manager.track_operation("scoping_agent", "analyze_data"):
                # Your code here
                pass
        """
        metrics = ExecutionMetrics(
            start_time=time.time(),
            agent_name=agent_name,
            operation_name=operation_name,
            metadata=metadata or {}
        )
        
        try:
            yield metrics
        except Exception as e:
            metrics.error = str(e)
            raise
        finally:
            metrics.finish()
            self.record_metrics(metrics)
    
    def get_summary(self) -> Dict[str, Any]:
        """Get a summary of all metrics."""
        with self.lock:
            total_tokens = TokenUsage()
            total_cost = CostEstimate()
            total_duration = 0.0
            
            for metrics in self.metrics_history:
                total_tokens += metrics.token_usage
                total_cost += metrics.cost_estimate
                total_duration += metrics.duration
            
            # Per-agent summaries
            agent_summaries = {}
            for agent_name, metrics_list in self.agent_metrics.items():
                agent_tokens = TokenUsage()
                agent_cost = CostEstimate()
                agent_duration = 0.0
                operation_count = len(metrics_list)
                
                for m in metrics_list:
                    agent_tokens += m.token_usage
                    agent_cost += m.cost_estimate
                    agent_duration += m.duration
                
                agent_summaries[agent_name] = {
                    "operation_count": operation_count,
                    "total_duration": agent_duration,
                    "avg_duration": agent_duration / operation_count if operation_count > 0 else 0,
                    "token_usage": asdict(agent_tokens),
                    "cost_estimate": asdict(agent_cost)
                }
            
            return {
                "session_id": self.session_id,
                "session_duration": time.time() - self.session_start,
                "total_operations": len(self.metrics_history),
                "total_duration": total_duration,
                "total_token_usage": asdict(total_tokens),
                "total_cost_estimate": asdict(total_cost),
                "agent_summaries": agent_summaries,
                "detailed_metrics": [m.to_dict() for m in self.metrics_history]
            }
    
    def print_summary(self):
        """Print a formatted summary to console."""
        summary = self.get_summary()
        
        print("\n" + "=" * 80)
        print(f"TriAgent Monitoring Report - Session: {summary['session_id']}")
        print("=" * 80)
        
        print(f"\n📊 Overall Statistics:")
        print(f"  Total Operations: {summary['total_operations']}")
        print(f"  Session Duration: {summary['session_duration']:.2f}s")
        print(f"  Total Processing Time: {summary['total_duration']:.2f}s")
        
        print(f"\n🔤 Token Usage:")
        tokens = summary['total_token_usage']
        print(f"  Prompt Tokens: {tokens['prompt_tokens']:,}")
        print(f"  Completion Tokens: {tokens['completion_tokens']:,}")
        print(f"  Total Tokens: {tokens['total_tokens']:,}")
        
        print(f"\n💰 Cost Estimate:")
        cost = summary['total_cost_estimate']
        print(f"  Input Cost: ${cost['input_cost']:.4f}")
        print(f"  Output Cost: ${cost['output_cost']:.4f}")
        print(f"  Total Cost: ${cost['total_cost']:.4f}")
        
        print(f"\n🤖 Per-Agent Breakdown:")
        for agent_name, agent_summary in summary['agent_summaries'].items():
            print(f"\n  {agent_name}:")
            print(f"    Operations: {agent_summary['operation_count']}")
            print(f"    Duration: {agent_summary['total_duration']:.2f}s (avg: {agent_summary['avg_duration']:.2f}s)")
            print(f"    Tokens: {agent_summary['token_usage']['total_tokens']:,}")
            print(f"    Cost: ${agent_summary['cost_estimate']['total_cost']:.4f}")
        
        print("\n" + "=" * 80)
    
    def save_report(self, filename: Optional[str] = None):
        """Save the monitoring report to JSON file in monitoring directory."""
        if filename is None:
            filename = f"monitoring_report_{self.session_id}.json"
        
        summary = self.get_summary()
        
        # Save to monitoring directory
        monitoring_filepath = self.output_dir / filename
        with open(monitoring_filepath, 'w') as f:
            json.dump(summary, f, indent=2)
        
        logger.info(f"Monitoring report saved to: {monitoring_filepath}")
        return monitoring_filepath
    
    def get_summary_for_integration(self) -> Dict[str, Any]:
        """Get monitoring summary formatted for integration into main reports."""
        summary = self.get_summary()
        
        # Format for integration into main report
        return {
            "monitoring_session": {
                "session_id": summary["session_id"],
                "session_duration_seconds": summary["session_duration"],
                "total_operations": summary["total_operations"],
                "total_processing_time_seconds": summary["total_duration"]
            },
            "token_usage": summary["total_token_usage"],
            "cost_estimate": summary["total_cost_estimate"],
            "agent_performance": {
                agent_name: {
                    "operations_count": agent_data["operation_count"],
                    "total_duration_seconds": agent_data["total_duration"],
                    "average_duration_seconds": agent_data["avg_duration"],
                    "token_usage": agent_data["token_usage"],
                    "cost_estimate": agent_data["cost_estimate"]
                }
                for agent_name, agent_data in summary["agent_summaries"].items()
            },
            "detailed_operations": summary["detailed_metrics"]
        }


# Global monitoring manager instance
_global_monitoring_manager: Optional[MonitoringManager] = None


def get_monitoring_manager() -> MonitoringManager:
    """Get or create the global monitoring manager instance."""
    global _global_monitoring_manager
    if _global_monitoring_manager is None:
        _global_monitoring_manager = MonitoringManager()
    return _global_monitoring_manager


def reset_monitoring_manager():
    """Reset the global monitoring manager (useful for tests)."""
    global _global_monitoring_manager
    _global_monitoring_manager = None


# Convenience decorators
def monitor_agent_operation(agent_name: str, operation_name: Optional[str] = None):
    """
    Decorator to monitor an agent operation.
    
    Usage:
        @monitor_agent_operation("scoping_agent", "process")
        async def process(self, input_data):
            # Your code here
            pass
    """
    def decorator(func: Callable) -> Callable:
        op_name = operation_name or func.__name__
        
        @wraps(func)
        async def async_wrapper(*args, **kwargs):
            manager = get_monitoring_manager()
            with manager.track_operation(agent_name, op_name):
                return await func(*args, **kwargs)
        
        @wraps(func)
        def sync_wrapper(*args, **kwargs):
            manager = get_monitoring_manager()
            with manager.track_operation(agent_name, op_name):
                return func(*args, **kwargs)
        
        # Return appropriate wrapper based on function type
        import asyncio
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        else:
            return sync_wrapper
    
    return decorator


# Context manager for manual tracking
@contextmanager
def track_llm_call(agent_name: str, operation_name: str, metadata: Optional[Dict] = None):
    """
    Context manager for tracking LLM calls with automatic callback attachment.
    
    Usage:
        with track_llm_call("scoping_agent", "analyze") as callback:
            response = model.invoke(messages, config={"callbacks": [callback]})
    """
    manager = get_monitoring_manager()
    callback = manager.create_callback(agent_name, operation_name, metadata)
    
    # Create a list of callbacks including UsageMetadataCallbackHandler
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
    
    try:
        yield callbacks
    finally:
        metrics = callback.get_metrics()
        manager.record_metrics(metrics)
