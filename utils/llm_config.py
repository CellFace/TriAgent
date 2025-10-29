"""
LLM Configuration and Management System

This module provides a unified interface for working with different LLM providers
including AWS Bedrock and OpenAI. It handles model initialization, configuration,
and provides simple functions for LLM invocation across the framework.
"""

import os
import json
import logging
from typing import Dict, Any, Optional, Union, List
from dataclasses import dataclass, field
from pathlib import Path

import boto3
from openai import OpenAI
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_aws import ChatBedrock
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage, BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Load environment variables from .env file
try:
    from dotenv import load_dotenv
    # Try to load from the framework's .env file
    env_path = Path(__file__).parent.parent / ".env"
    if env_path.exists():
        load_dotenv(env_path)
        logging.info(f"Loaded environment variables from {env_path}")
    else:
        # Fallback to current directory
        load_dotenv()
        logging.info("Loaded environment variables from current directory")
except ImportError:
    logging.warning("python-dotenv not available, using system environment variables")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Central reproducibility seed
try:
    from core.configuration import load_configuration  # type: ignore
    _CFG = load_configuration()
    _LLM_SEED = int(getattr(_CFG, "llm_seed", 42))
except Exception:
    _LLM_SEED = 42


@dataclass
class LLMConfig:
    """Configuration for an LLM model."""
    name: str
    provider: str  # "bedrock" or "openai"
    model_id: str
    max_tokens: int = 4096
    temperature: float = 0.1
    top_p: float = 1.0
    top_k: int = 250
    stop_sequences: List[str] = field(default_factory=list)
    anthropic_version: str = "bedrock-2023-05-31"
    max_retries: int = 3
    timeout: int = 60
    # Optional Bedrock Inference Profile routing
    inference_profile_id: Optional[str] = None
    inference_profile_arn: Optional[str] = None


@dataclass
class LLMRegistry:
    """Registry of available LLM configurations."""
    models: Dict[str, LLMConfig] = field(default_factory=dict)
    
    def add_model(self, config: LLMConfig):
        """Add a model configuration to the registry."""
        self.models[config.name] = config
    
    def get_model(self, name: str) -> Optional[LLMConfig]:
        """Get a model configuration by name."""
        return self.models.get(name)
    
    def list_models(self) -> List[str]:
        """List all available model names."""
        return list(self.models.keys())


class LLMManager:
    """Manages LLM initialization and invocation across different providers."""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize the LLM Manager.
        
        Args:
            config_path: Path to custom configuration file (optional)
        """
        self.registry = LLMRegistry()
        self.clients = {}
        # Region-specific Bedrock clients (to support OSS models available in specific regions)
        self.bedrock_clients_by_region: Dict[str, Any] = {}
        self._load_default_configs()
        
        if config_path:
            self._load_custom_configs(config_path)
        
        self._initialize_clients()
    
    def _load_default_configs(self):
        """Load default LLM configurations with accurate token limits."""
        # AWS Bedrock Models with accurate token limits
        bedrock_models = [
            LLMConfig(
                name="claude-3-7-sonnet",
                provider="bedrock",
                model_id="us.anthropic.claude-3-7-sonnet-20250219-v1:0",
                max_tokens=4096,  # Actual on-demand throughput limit
                temperature=0.1,
                inference_profile_arn="arn:aws:bedrock:us-east-1:163323655172:inference-profile/us.anthropic.claude-3-7-sonnet-20250219-v1:0"
            ),
            LLMConfig(
                name="claude-4-opus",
                provider="bedrock",
                model_id="us.anthropic.claude-opus-4-20250514-v1:0",
                max_tokens=4096,  # Actual on-demand throughput limit
                temperature=0.1,
                inference_profile_arn="arn:aws:bedrock:us-east-1:163323655172:inference-profile/us.anthropic.claude-opus-4-20250514-v1:0"
            ),
            LLMConfig(
                name="claude-4-sonnet",
                provider="bedrock",
                model_id="us.anthropic.claude-sonnet-4-20250514-v1:0",
                max_tokens=30000,  # Reduced from 65536 to avoid token limit errors
                temperature=0.1,
                inference_profile_arn="arn:aws:bedrock:us-east-1:163323655172:inference-profile/us.anthropic.claude-sonnet-4-20250514-v1:0"
            ),
            LLMConfig(
                name="claude-opus-4-1",
                provider="bedrock",
                model_id="us.anthropic.claude-opus-4-1-20250805-v1:0",  # Updated with us. prefix for inference profile
                max_tokens=4096,  # Actual on-demand throughput limit
                temperature=0.1,
                inference_profile_arn="arn:aws:bedrock:us-east-1:163323655172:inference-profile/us.anthropic.claude-opus-4-1-20250805-v1:0"
            ),
            LLMConfig(
                name="deepseek-r1",
                provider="bedrock",
                model_id="us.deepseek.r1-v1:0",
                max_tokens=32000,  # Actual working limit from API test
                temperature=0.1,
                inference_profile_arn="arn:aws:bedrock:us-east-1:163323655172:inference-profile/us.deepseek.r1-v1:0"
            ),
            # OpenAI OSS via Bedrock
            LLMConfig(
                name="gpt-oss-120b-1",
                provider="bedrock",
                model_id="openai.gpt-oss-120b-1:0",
                max_tokens=128000,
                temperature=0.1
            )
        ,
            # Added mappings for requested Bedrock models
            LLMConfig(
                name="meta.llama3-1-70b-instruct-v1:0",
                provider="bedrock",
                model_id="meta.llama3-1-70b-instruct-v1:0",
                max_tokens=32000,
                temperature=0.1,
            ),
            LLMConfig(
                name="deepseek.r1-v1:0",
                provider="bedrock",
                model_id="us.deepseek.r1-v1:0",
                max_tokens=32000,
                temperature=0.1,
            ),
            LLMConfig(
                name="openai.gpt-oss-20b-1:0",
                provider="bedrock",
                model_id="openai.gpt-oss-20b-1:0",
                max_tokens=128000,
                temperature=0.1,
            )
        ]
        # Direct Anthropic (via langchain-anthropic)
        anthropic_models = [
            LLMConfig(
                name="claude-3-5-sonnet-20241022",
                provider="anthropic",
                model_id="claude-3-5-sonnet-20241022",
                max_tokens=4096,
                temperature=0.1,
            ),
            LLMConfig(
                name="claude-3-7-sonnet-20250219",
                provider="anthropic",
                model_id="claude-3-7-sonnet-20250219",
                max_tokens=4096,
                temperature=0.1,
            ),
            LLMConfig(
                name="claude-sonnet-4-20250514",
                provider="anthropic",
                model_id="claude-sonnet-4-20250514",
                max_tokens=30000,
                temperature=0.1,
            ),
        ]
        # OpenAI Models
        openai_models = [
            LLMConfig(
                name="gpt-4o",
                provider="openai",
                model_id="gpt-4o",
                max_tokens=128000,
                temperature=0.1,
            ),
            LLMConfig(
                name="gpt-5",
                provider="openai",
                model_id="gpt-5",
                max_tokens=400000,
                temperature=0.1,
            ),
            LLMConfig(
                name="gpt-5-mini",
                provider="openai",
                model_id="gpt-5-mini",
                max_tokens=400000,
                temperature=0.1,
            ),
            LLMConfig(
                name="o3",
                provider="openai",
                model_id="o3",
                max_tokens=200000,
                temperature=0.1,
            ),
            LLMConfig(
                name="o3-deep-research",
                provider="openai",
                model_id="o3-deep-research",
                max_tokens=200000,
                temperature=0.1,
            ),
        ]
        
        # Add all models to registry
        for model in bedrock_models + anthropic_models + openai_models:
            self.registry.add_model(model)

    def _compute_effective_max_tokens(self, model_id: str, provider: str, requested: Optional[int]) -> Optional[int]:
        """Clamp max tokens to provider/model limits to avoid API errors."""
        if requested is None:
            return None
        # Known model output caps (completion tokens)
        bedrock_caps = {
            # Anthropic (actual working limits from API testing)
            "us.anthropic.claude-3-7-sonnet": 32000,  # Conservative fallback (timeout at 64k)
            "us.anthropic.claude-opus-4": 4000,       # Conservative fallback (timeout at 8k)
            "us.anthropic.claude-sonnet-4": 128000,   # Actual working limit from API test
            "us.anthropic.claude-opus-4-1": 8000,     # Conservative fallback (timeout at 16k)
            # DeepSeek R1 (actual working limit from API test)
            "us.deepseek.r1": 32000,  # Actual working limit from API test
            # Bedrock OpenAI OSS
            "openai.gpt-oss-120b-1": 128000,
        }
        openai_caps = {
            "gpt-4o": 4096,
            "gpt-5": 128000,
            "gpt-5-mini": 128000,
            "o3": 100000,
            "o3-deep-research": 100000,
        }
        cap = None
        if provider == "bedrock":
            for key, limit in bedrock_caps.items():
                if model_id.startswith(key):
                    cap = limit
                    break
            # If no exact match, try more specific patterns
            if cap is None:
                if "claude-sonnet-4" in model_id:
                    cap = 65536   # Claude 4 Sonnet actual Bedrock API limit
                elif "claude-opus-4" in model_id and "opus-4-1" not in model_id:
                    cap = 4000    # Claude 4 Opus conservative limit
                elif "claude-opus-4-1" in model_id:
                    cap = 8000    # Claude Opus 4.1 conservative limit
                elif "claude-3-7-sonnet" in model_id:
                    cap = 32000   # Claude 3.7 Sonnet conservative limit
                elif "deepseek.r1" in model_id:
                    cap = 32000   # DeepSeek R1 actual working limit
        elif provider == "openai":
            cap = openai_caps.get(model_id)
        return min(requested, cap) if cap is not None else requested
    
    def _load_custom_configs(self, config_path: str):
        """Load custom LLM configurations from a JSON file."""
        try:
            with open(config_path, 'r') as f:
                configs = json.load(f)
            
            for config_data in configs:
                config = LLMConfig(**config_data)
                self.registry.add_model(config)
                logger.info(f"Loaded custom config for {config.name}")
        except Exception as e:
            logger.warning(f"Failed to load custom configs: {e}")
    
    def _initialize_clients(self):
        """Initialize client connections for different providers."""
        try:
            # Force primary Bedrock client to us-east-1 for all models by default
            self.clients['bedrock'] = boto3.client("bedrock-runtime", region_name="us-east-1")
            self.bedrock_clients_by_region["us-east-1"] = self.clients['bedrock']
            # Also prepare a us-west-2 client for the OSS model routed there
            try:
                self.bedrock_clients_by_region["us-west-2"] = boto3.client("bedrock-runtime", region_name="us-west-2")
            except Exception:
                pass
            logger.info("AWS Bedrock clients initialized for us-east-1 (default) and us-west-2 (OSS)")
        except Exception as e:
            logger.warning(f"Failed to initialize Bedrock client: {e}")
        
        try:
            # Initialize OpenAI client
            openai_api_key = os.getenv("OPENAI_API_KEY")
            if openai_api_key:
                self.clients['openai'] = OpenAI(api_key=openai_api_key)
                logger.info("OpenAI client initialized")
            else:
                logger.warning("OpenAI API key not found in environment variables")
        except Exception as e:
            logger.warning(f"Failed to initialize OpenAI client: {e}")
    
    def get_llm(self, model_name: str, **kwargs) -> BaseChatModel:
        """
        Get a LangChain LLM instance by model name.
        
        Args:
            model_name: Name of the model to use
            **kwargs: Additional parameters to override default config
                     (max_tokens, temperature, top_p, top_k, etc.)
            
        Returns:
            LangChain chat model instance
        """
        config = self.registry.get_model(model_name)
        if not config:
            raise ValueError(f"Model '{model_name}' not found in registry")
        
        # Create a copy of config to avoid modifying the original
        config_copy = LLMConfig(
            name=config.name,
            provider=config.provider,
            model_id=config.model_id,
            max_tokens=config.max_tokens,
            temperature=config.temperature,
            top_p=config.top_p,
            top_k=config.top_k,
            stop_sequences=config.stop_sequences.copy(),
            anthropic_version=config.anthropic_version,
            max_retries=config.max_retries,
            timeout=config.timeout
        )
        
        # Override config with provided kwargs
        for key, value in kwargs.items():
            if hasattr(config_copy, key):
                setattr(config_copy, key, value)
        
        if config_copy.provider == "bedrock":
            # Choose region-specific client
            # Default all Bedrock models to us-east-1, except the OSS model which must use us-west-2
            region = os.getenv("AWS_REGION", "us-east-1")
            # Some OSS OpenAI models on Bedrock are only in us-west-2
            if config_copy.model_id == "openai.gpt-oss-120b-1:0" or config_copy.model_id.startswith("openai."):
                region = "us-west-2"
            bedrock_client = self.bedrock_clients_by_region.get(region)
            if bedrock_client is None:
                bedrock_client = boto3.client("bedrock-runtime", region_name=region)
                self.bedrock_clients_by_region[region] = bedrock_client
            
            # Build model kwargs with provider-specific filtering
            model_kwargs: Dict[str, Any] = {}
            # OpenAI via Bedrock uses max_completion_tokens and does not accept top_k or stop_sequences; use 'stop'
            if config_copy.model_id.startswith("openai."):
                eff = self._compute_effective_max_tokens(config_copy.model_id, "bedrock", config_copy.max_tokens)
                if eff is not None:
                    model_kwargs["max_completion_tokens"] = eff
                if config_copy.temperature is not None:
                    model_kwargs["temperature"] = config_copy.temperature
                if config_copy.top_p is not None:
                    model_kwargs["top_p"] = config_copy.top_p
                if config_copy.stop_sequences:
                    model_kwargs["stop"] = config_copy.stop_sequences
            else:
                # Anthropic models accept anthropic_version, top_k, stop_sequences
                is_anthropic = (
                    config_copy.model_id.startswith("us.anthropic") or
                    config_copy.model_id.startswith("anthropic.")
                )
                eff = self._compute_effective_max_tokens(config_copy.model_id, "bedrock", config_copy.max_tokens)
                base_kwargs = {
                    "max_tokens": eff,
                    "temperature": config_copy.temperature,
                    "top_p": config_copy.top_p,
                }
                if is_anthropic:
                    base_kwargs.update({
                        "top_k": config_copy.top_k,
                        "stop_sequences": config_copy.stop_sequences,
                        "anthropic_version": config_copy.anthropic_version,
                    })
                model_kwargs.update(base_kwargs)

            # Support inference profile routing behind an explicit env flag
            # Default: do NOT use inference profiles to avoid cross-account permission issues
            use_profile_flag = os.getenv("TRIAGENT_USE_BEDROCK_PROFILE", "").lower() in ("1", "true", "yes")
            inference_profile_arn = None
            inference_profile_id = None
            if use_profile_flag:
                inference_profile_arn = kwargs.pop("inference_profile_arn", None) or config_copy.inference_profile_arn
                inference_profile_id = kwargs.pop("inference_profile_id", None) or config_copy.inference_profile_id

            # Instantiate ChatBedrock
            if use_profile_flag and (inference_profile_arn or inference_profile_id):
                return ChatBedrock(
                    client=bedrock_client,
                    model_id=None,
                    inference_profile_arn=inference_profile_arn,
                    inference_profile_id=inference_profile_id,
                    model_kwargs=model_kwargs,
                )
            # Default: route by concrete model_id
            # Bedrock ChatBedrock does not support a 'seed' parameter today; reproducibility
            # is governed by temperature and prompts. We still centralize seed for OpenAI.
            return ChatBedrock(
                client=bedrock_client,
                model_id=config_copy.model_id,
                model_kwargs=model_kwargs,
            )
        elif config_copy.provider == "openai":
            # Some OpenAI models (e.g., gpt-5, o3) only accept default temperature; omit if not supported
            temperature = config_copy.temperature
            if config_copy.model_id in {"gpt-5", "gpt-5-mini", "o3"}:
                temperature = None
            eff = self._compute_effective_max_tokens(config_copy.model_id, "openai", config_copy.max_tokens)
            return ChatOpenAI(
                model=config_copy.model_id,
                max_tokens=eff,
                temperature=temperature,
                max_retries=config_copy.max_retries,
                timeout=config_copy.timeout,
                seed=_LLM_SEED,
                stream_usage=True,  # Enable stream_usage for accurate token tracking
            )
        elif config_copy.provider == "anthropic":
            # Direct Anthropic via langchain-anthropic. Requires ANTHROPIC_API_KEY in environment.
            eff = self._compute_effective_max_tokens(config_copy.model_id, "bedrock", config_copy.max_tokens)
            return ChatAnthropic(
                model=config_copy.model_id,
                max_tokens=eff,
                temperature=config_copy.temperature,
                timeout=config_copy.timeout,
                max_retries=config_copy.max_retries,
            )
        else:
            raise ValueError(f"Unsupported provider: {config_copy.provider}")
    
    def invoke(self, model_name: str, prompt: str, system_prompt: Optional[str] = None, **kwargs) -> str:
        """
        Simple function to invoke an LLM with a prompt.
        
        Args:
            model_name: Name of the model to use
            prompt: The user prompt
            system_prompt: Optional system prompt
            **kwargs: Additional parameters for the LLM
                       (max_tokens, temperature, top_p, top_k, etc.)
            
        Returns:
            LLM response as string
        """
        try:
            llm = self.get_llm(model_name, **kwargs)
            
            messages = []
            if system_prompt:
                messages.append(SystemMessage(content=system_prompt))
            messages.append(HumanMessage(content=prompt))
            
            # Note: LangChain Chat models may not universally support seed; where supported (e.g., OpenAI beta),
            # pass it via model kwargs or request options. We include it in model instantiation when possible.
            response = llm.invoke(messages)
            return response.content
            
        except Exception as e:
            logger.error(f"Error invoking LLM {model_name}: {e}")
            raise
    
    def invoke_with_chain(self, model_name: str, system_prompt: str, **kwargs):
        """
        Create a simple chain with system prompt and user input.
        
        Args:
            model_name: Name of the model to use
            system_prompt: System prompt to use
            **kwargs: Additional parameters for the LLM
                       (max_tokens, temperature, top_p, top_k, etc.)
            
        Returns:
            LangChain chain
        """
        llm = self.get_llm(model_name, **kwargs)
        
        chain = (
            {"system": lambda x: system_prompt, "user": RunnablePassthrough()}
            | llm
            | StrOutputParser()
        )
        
        return chain
    
    def list_available_models(self) -> Dict[str, List[str]]:
        """List all available models grouped by provider."""
        models_by_provider = {}
        for config in self.registry.models.values():
            if config.provider not in models_by_provider:
                models_by_provider[config.provider] = []
            models_by_provider[config.provider].append(config.name)
        return models_by_provider
    
    def get_model_token_limits(self) -> Dict[str, Dict[str, Any]]:
        """
        Get detailed token limit information for all models.
        
        Returns:
            Dictionary with model names as keys and token limit info as values
        """
        token_info = {}
        for config in self.registry.models.values():
            token_info[config.name] = {
                "provider": config.provider,
                "model_id": config.model_id,
                "max_tokens": config.max_tokens,
                "temperature": config.temperature,
                "top_p": config.top_p,
                "top_k": config.top_k
            }
        return token_info
    
    def get_model_info(self, model_name: str) -> Optional[Dict[str, Any]]:
        """
        Get detailed information about a specific model.
        
        Args:
            model_name: Name of the model
            
        Returns:
            Dictionary with model information or None if not found
        """
        config = self.registry.get_model(model_name)
        if not config:
            return None
        
        return {
            "name": config.name,
            "provider": config.provider,
            "model_id": config.model_id,
            "max_tokens": config.max_tokens,
            "temperature": config.temperature,
            "top_p": config.top_p,
            "top_k": config.top_k,
            "stop_sequences": config.stop_sequences,
            "anthropic_version": config.anthropic_version,
            "max_retries": config.max_retries,
            "timeout": config.timeout
        }


# Global instance for easy access
llm_manager = LLMManager()


# Convenience functions for easy usage across the framework
def get_llm(model_name: str, **kwargs) -> BaseChatModel:
    """Get an LLM instance by name."""
    # Handle provider:model format ONLY for known providers to avoid breaking Bedrock IDs with ':'
    if ":" in model_name:
        prefix = model_name.split(":", 1)[0]
        if prefix in {"openai", "anthropic"}:
            model_name = model_name.split(":", 1)[1]
    return llm_manager.get_llm(model_name, **kwargs)


def invoke_llm(model_name: str, prompt: str, system_prompt: Optional[str] = None, **kwargs) -> str:
    """Simple function to invoke an LLM with a prompt."""
    return llm_manager.invoke(model_name, prompt, system_prompt, **kwargs)


def create_llm_chain(model_name: str, system_prompt: str, **kwargs):
    """Create a simple LLM chain."""
    return llm_manager.invoke_with_chain(model_name, system_prompt, **kwargs)


def list_models() -> Dict[str, List[str]]:
    """List all available models grouped by provider."""
    return llm_manager.list_available_models()


def get_model_config(model_name: str) -> Optional[LLMConfig]:
    """Get configuration for a specific model."""
    return llm_manager.registry.get_model(model_name)


def get_model_token_limits() -> Dict[str, Dict[str, Any]]:
    """Get detailed token limit information for all models."""
    return llm_manager.get_model_token_limits()


def get_model_info(model_name: str) -> Optional[Dict[str, Any]]:
    """Get detailed information about a specific model."""
    return llm_manager.get_model_info(model_name)


def print_model_info(model_name: str = None):
    """
    Print information about models.
    
    Args:
        model_name: Specific model name to print info for, or None for all models
    """
    if model_name:
        info = get_model_info(model_name)
        if info:
            print(f"\nModel: {info['name']}")
            print(f"Provider: {info['provider']}")
            print(f"Model ID: {info['model_id']}")
            print(f"Max Tokens: {info['max_tokens']}")
            print(f"Temperature: {info['temperature']}")
            print(f"Top P: {info['top_p']}")
            print(f"Top K: {info['top_k']}")
        else:
            print(f"Model '{model_name}' not found")
    else:
        print("\nAvailable Models and Token Limits:")
        print("=" * 50)
        token_limits = get_model_token_limits()
        for model_name, info in token_limits.items():
            print(f"\n{model_name}:")
            print(f"  Provider: {info['provider']}")
            print(f"  Max Tokens: {info['max_tokens']}")
            print(f"  Temperature: {info['temperature']}") 