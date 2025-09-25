"""
Utility Functions for TriAgent Framework

This module provides common utility functions used across the TriAgent system,
including date handling, file operations, and common data processing functions.
"""

import json
import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
from typing_extensions import TypedDict

from langchain_core.tools import tool


# ===== DATE AND TIME UTILITIES =====

def get_today_str() -> str:
    """Get current date in a human-readable format."""
    return datetime.now().strftime("%a %b %-d, %Y")


def get_timestamp() -> str:
    """Get current timestamp in ISO format."""
    return datetime.now().isoformat()


def get_timestamp_filename(prefix: str = "", suffix: str = "") -> str:
    """Generate a filename with timestamp."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}{timestamp}{suffix}"


# ===== FILE AND DIRECTORY UTILITIES =====

def ensure_directory(path: Union[str, Path]) -> Path:
    """Ensure a directory exists, creating it if necessary."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(data: Dict[str, Any], filepath: Union[str, Path], indent: int = 2) -> str:
    """Save data to a JSON file."""
    filepath = Path(filepath)
    ensure_directory(filepath.parent)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=indent, ensure_ascii=False, default=str)
    
    return str(filepath)


def load_json(filepath: Union[str, Path]) -> Dict[str, Any]:
    """Load data from a JSON file."""
    filepath = Path(filepath)
    
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")
    
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def get_unique_filename(base_path: Union[str, Path], extension: str = "") -> Path:
    """Generate a unique filename to avoid conflicts."""
    base_path = Path(base_path)
    counter = 1
    
    while True:
        if counter == 1:
            filename = base_path
        else:
            filename = base_path.parent / f"{base_path.stem}_{counter}{base_path.suffix}"
        
        if not filename.exists():
            return filename
        
        counter += 1


# ===== DATA PROCESSING UTILITIES =====

def flatten_dict(data: Dict[str, Any], parent_key: str = '', sep: str = '_') -> Dict[str, Any]:
    """Flatten a nested dictionary."""
    items = []
    for k, v in data.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def safe_get(data: Dict[str, Any], key_path: str, default: Any = None) -> Any:
    """Safely get a value from a nested dictionary using dot notation."""
    keys = key_path.split('.')
    current = data
    
    for key in keys:
        if isinstance(current, dict) and key in current:
            current = current[key]
        else:
            return default
    
    return current


def validate_required_fields(data: Dict[str, Any], required_fields: List[str]) -> List[str]:
    """Validate that required fields are present in data."""
    missing_fields = []
    for field in required_fields:
        if field not in data or data[field] is None:
            missing_fields.append(field)
    return missing_fields


# ===== LOGGING UTILITIES =====

def setup_logger(
    name: str,
    log_file: Optional[Union[str, Path]] = None,
    level: int = logging.INFO,
    format_string: Optional[str] = None
) -> logging.Logger:
    """Setup a logger with file and console handlers."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Clear existing handlers
    logger.handlers.clear()
    
    # Set format
    if format_string is None:
        format_string = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    formatter = logging.Formatter(format_string)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (if specified)
    if log_file:
        log_file = Path(log_file)
        ensure_directory(log_file.parent)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


# ===== TOOL UTILITIES =====

@tool(description="Strategic reflection tool for research planning")
def think_tool(reflection: str) -> str:
    """Tool for strategic reflection on research progress and decision-making.

    Use this tool after each search to analyze results and plan next steps systematically.
    This creates a deliberate pause in the research workflow for quality decision-making.

    When to use:
    - After receiving search results: What key information did I find?
    - Before deciding next steps: Do I have enough to answer comprehensively?
    - When assessing research gaps: What specific information am I still missing?
    - Before concluding research: Can I provide a complete answer now?

    Reflection should address:
    1. Analysis of current findings - What concrete information have I gathered?
    2. Gap assessment - What crucial information is still missing?
    3. Quality evaluation - Do I have sufficient evidence/examples for a good answer?
    4. Strategic decision - Should I continue searching or provide my answer?

    Args:
        reflection: Your detailed reflection on research progress, findings, gaps, and next steps

    Returns:
        Confirmation that reflection was recorded for decision-making
    """
    return f"Reflection recorded: {reflection}"


# ===== VALIDATION UTILITIES =====

def validate_evidence_item(evidence: Dict[str, Any]) -> List[str]:
    """Validate an evidence item against required schema."""
    required_fields = [
        'evidence_id', 'title', 'source_type', 'source_citation',
        'content', 'relevance_score', 'grounding_score'
    ]
    
    errors = []
    
    # Check required fields
    missing_fields = validate_required_fields(evidence, required_fields)
    if missing_fields:
        errors.append(f"Missing required fields: {missing_fields}")
    
    # Validate score ranges
    if 'relevance_score' in evidence:
        score = evidence['relevance_score']
        if not isinstance(score, (int, float)) or score < 0 or score > 1:
            errors.append("relevance_score must be a number between 0 and 1")
    
    if 'grounding_score' in evidence:
        score = evidence['grounding_score']
        if not isinstance(score, (int, float)) or score < 0 or score > 1:
            errors.append("grounding_score must be a number between 0 and 1")
    
    # Validate evidence_id format
    if 'evidence_id' in evidence:
        evidence_id = evidence['evidence_id']
        if not isinstance(evidence_id, str) or len(evidence_id) == 0:
            errors.append("evidence_id must be a non-empty string")
    
    return errors


def validate_research_finding(finding: Dict[str, Any]) -> List[str]:
    """Validate a research finding against required schema."""
    required_fields = [
        'finding_id', 'topic_id', 'claim_statement', 'evidence_ids',
        'grounded_flag', 'grounding_score', 'grounding_rationale'
    ]
    
    errors = []
    
    # Check required fields
    missing_fields = validate_required_fields(finding, required_fields)
    if missing_fields:
        errors.append(f"Missing required fields: {missing_fields}")
    
    # Validate grounded_flag consistency
    if 'grounded_flag' in finding and 'grounding_score' in finding:
        grounded = finding['grounded_flag']
        score = finding['grounding_score']
        
        if grounded and score < 0.7:
            errors.append("Grounded findings should have grounding_score >= 0.7")
        
        if not grounded and score >= 0.7:
            errors.append("Ungrounded findings should have grounding_score < 0.7")
    
    # Validate evidence_ids
    if 'evidence_ids' in finding:
        evidence_ids = finding['evidence_ids']
        if not isinstance(evidence_ids, list):
            errors.append("evidence_ids must be a list")
        elif len(evidence_ids) == 0 and finding.get('grounded_flag', False):
            errors.append("Grounded findings must have at least one evidence_id")
    
    return errors


# ===== QUALITY ASSESSMENT UTILITIES =====

def calculate_quality_score(
    relevance_score: float,
    grounding_score: float,
    source_credibility: float = 1.0,
    timeliness_factor: float = 1.0
) -> float:
    """
    Calculate overall quality score for evidence or findings.
    
    Args:
        relevance_score: How relevant the evidence is (0-1)
        grounding_score: How well grounded the evidence is (0-1)
        source_credibility: Credibility of the source (0-1)
        timeliness_factor: How current the information is (0-1)
        
    Returns:
        Overall quality score (0-1)
    """
    # Weighted average with emphasis on relevance and grounding
    weights = {
        'relevance': 0.4,
        'grounding': 0.4,
        'credibility': 0.15,
        'timeliness': 0.05
    }
    
    quality_score = (
        relevance_score * weights['relevance'] +
        grounding_score * weights['grounding'] +
        source_credibility * weights['credibility'] +
        timeliness_factor * weights['timeliness']
    )
    
    return min(max(quality_score, 0.0), 1.0)


def assess_evidence_quality(evidence: Dict[str, Any]) -> Dict[str, Any]:
    """Assess the quality of evidence based on multiple factors."""
    relevance_score = evidence.get('relevance_score', 0.0)
    grounding_score = evidence.get('grounding_score', 0.0)
    source_credibility = evidence.get('source_credibility', 1.0)
    timeliness_factor = evidence.get('timeliness_factor', 1.0)
    
    quality_score = calculate_quality_score(
        relevance_score, grounding_score, source_credibility, timeliness_factor
    )
    
    # Quality classification
    if quality_score >= 0.8:
        quality_level = "High"
    elif quality_score >= 0.6:
        quality_level = "Medium"
    elif quality_score >= 0.4:
        quality_level = "Low"
    else:
        quality_level = "Poor"
    
    return {
        'quality_score': quality_score,
        'quality_level': quality_level,
        'relevance_score': relevance_score,
        'grounding_score': grounding_score,
        'source_credibility': source_credibility,
        'timeliness_factor': timeliness_factor,
        'assessment_timestamp': get_timestamp()
    }


# ===== CONFIGURATION UTILITIES =====

def load_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """Load configuration from a JSON file."""
    return load_json(config_path)


def merge_configs(default_config: Dict[str, Any], user_config: Dict[str, Any]) -> Dict[str, Any]:
    """Merge user configuration with default configuration."""
    merged = default_config.copy()
    
    def deep_merge(base: Dict[str, Any], override: Dict[str, Any]):
        for key, value in override.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                deep_merge(base[key], value)
            else:
                base[key] = value
    
    deep_merge(merged, user_config)
    return merged


# ===== EXPORT =====

__all__ = [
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
    'merge_configs'
] 