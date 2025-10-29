"""
Centralized configuration for TriAgent research workflow.

Inspired by LangGraph Open Deep Research Configuration, this module provides
model names, token limits, and iteration/concurrency caps in one place.
"""

from typing import Optional
import os
from pathlib import Path
from pydantic import BaseModel, Field

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover
    yaml = None


class Configuration(BaseModel):
    # Models
    research_model: str = Field(default="anthropic:claude-sonnet-4-20250514")
    compression_model: Optional[str] = Field(default=None)  # if None, reuse research_model
    final_report_model: Optional[str] = Field(default=None)  # if None, reuse research_model

    # Token limits (advisory; passed to init_chat_model if used)
    research_model_max_tokens: Optional[int] = Field(default=None)
    compression_model_max_tokens: Optional[int] = Field(default=None)
    final_report_model_max_tokens: Optional[int] = Field(default=None)

    # Temperatures
    research_temperature: float = Field(default=0.1)
    compression_temperature: float = Field(default=0.1)
    final_report_temperature: float = Field(default=0.1)

    # Reproducibility seeds
    automl_seed: int = Field(default=42)
    llm_seed: int = Field(default=42)

    # Iteration and concurrency controls
    max_researcher_iterations: int = Field(default=6)
    max_concurrent_research_units: int = Field(default=5)

    # Behavior flags
    allow_clarification: bool = Field(default=True)

    @property
    def resolved_compression_model(self) -> str:
        return self.compression_model or self.research_model

    @property
    def resolved_final_report_model(self) -> str:
        return self.final_report_model or self.research_model


def _env_override(cfg: Configuration) -> Configuration:
    """Apply environment variable overrides to the configuration."""
    mapping = {
        "TRIAGENT_RESEARCH_MODEL": ("research_model", str),
        "TRIAGENT_COMPRESSION_MODEL": ("compression_model", str),
        "TRIAGENT_FINAL_REPORT_MODEL": ("final_report_model", str),
        "TRIAGENT_RESEARCH_MAX_TOKENS": ("research_model_max_tokens", int),
        "TRIAGENT_COMPRESSION_MAX_TOKENS": ("compression_model_max_tokens", int),
        "TRIAGENT_FINAL_REPORT_MAX_TOKENS": ("final_report_model_max_tokens", int),
        "TRIAGENT_RESEARCH_TEMPERATURE": ("research_temperature", float),
        "TRIAGENT_COMPRESSION_TEMPERATURE": ("compression_temperature", float),
        "TRIAGENT_FINAL_REPORT_TEMPERATURE": ("final_report_temperature", float),
        "TRIAGENT_MAX_RESEARCHER_ITERATIONS": ("max_researcher_iterations", int),
        "TRIAGENT_MAX_CONCURRENT_UNITS": ("max_concurrent_research_units", int),
        # removed max_react_tool_calls
        "TRIAGENT_ALLOW_CLARIFICATION": ("allow_clarification", lambda v: str(v).lower() in {"1","true","yes"}),
        # Reproducibility
        "TRIAGENT_AUTOML_SEED": ("automl_seed", int),
        "TRIAGENT_LLM_SEED": ("llm_seed", int),
    }
    data = cfg.dict()
    for env_key, (field, caster) in mapping.items():
        if env_key in os.environ and os.environ[env_key] != "":
            try:
                data[field] = caster(os.environ[env_key])
            except Exception:
                # Ignore invalid env values
                pass
    return Configuration(**data)


def load_configuration() -> Configuration:
    """Load configuration from YAML file and environment variables.

    Precedence: defaults < YAML (if provided) < ENV overrides
    Use env var TRIAGENT_CONFIG_FILE to point to a YAML file path.
    """
    cfg = Configuration()
    cfg_path = os.getenv("TRIAGENT_CONFIG_FILE")
    if cfg_path and yaml is not None:
        path = Path(cfg_path)
        if path.exists():
            try:
                with path.open("r", encoding="utf-8") as f:
                    loaded = yaml.safe_load(f) or {}
                cfg = Configuration(**{**cfg.dict(), **loaded})
            except Exception:
                # Fall back to defaults if YAML invalid
                pass
    # Apply env overrides last
    cfg = _env_override(cfg)
    return cfg

