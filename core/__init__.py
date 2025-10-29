"""
Core Module for TriAgent Framework

This module contains fundamental utilities and components used across the framework:
- utils: Common utility functions
- prompts: System prompts and templates
"""

from .utils import *
from .prompts import *

__all__ = [
    # Utils
    'get_today_str',
    'get_timestamp',
    'get_timestamp_filename',
    'ensure_directory',
    'save_json',
    'load_json',
    'get_unique_filename',
    'flatten_dict',
    'safe_get',
    'validate_required_fields',
    'setup_logger',
    'think_tool',
    'validate_evidence_item',
    'validate_research_finding',
    'calculate_quality_score',
    'assess_evidence_quality',
    'load_config',
    'merge_configs',
    
    # Prompts (only those used by triagent_final)
    'clarify_with_user_instructions',
    'transform_messages_into_research_topic_prompt',
    'scoping_agent_system_prompt',
    'data_analysis_summarization_system_prompt',
    'brief_2_generation_prompt',
    'brief_2_generation_prompt_strict',
    'research_supervisor_system_prompt',
    'topic_planning_prompt',
    'research_sub_agent_system_prompt',
    'research_execution_prompt',
    'report_generation_system_prompt',
    'report_composition_prompt',
    'compress_research_system_prompt',
    'compress_research_simple_human_message',
]

__version__ = "2.0.0" 