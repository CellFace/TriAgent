#!/usr/bin/env python3
"""
Main Tracking Module for Enhanced AutoML

This module provides a unified interface for all tracking functionality:
- Experiment tracking and metadata management
- Model artifact management and versioning  
- Performance logging and trend analysis
- Comprehensive tracking orchestration

Usage:
    from tracking import TrackingOrchestrator
    
    tracker = TrackingOrchestrator(config)
    tracker.start_tracking("my_experiment")
    # ... training steps ...
    tracker.complete_tracking()
    tracker.save_tracking_results(output_dir)
"""

from .tracking.orchestrator import TrackingOrchestrator
from .tracking.experiment_tracker import ExperimentTracker
from .tracking.model_artifact_manager import ModelArtifactManager
from .tracking.performance_logger import PerformanceLogger

# Main tracking interface
__all__ = [
    "TrackingOrchestrator",
    "ExperimentTracker",
    "ModelArtifactManager", 
    "PerformanceLogger"
]

# Convenience function for quick tracking setup
def create_tracker(config, run_name: str = None, tags: list = None):
    """
    Create and start a tracking orchestrator
    
    Args:
        config: Configuration object
        run_name: Optional name for the experiment run
        tags: Optional list of tags for the experiment
        
    Returns:
        TrackingOrchestrator: Configured and started tracker
    """
    tracker = TrackingOrchestrator(config)
    if run_name:
        tracker.start_tracking(run_name, tags)
    return tracker

# Convenience function for loading existing tracking results
def load_tracker(config, output_dir: str):
    """
    Load existing tracking results into a new tracker
    
    Args:
        config: Configuration object
        output_dir: Directory containing tracking results
        
    Returns:
        TrackingOrchestrator: Tracker with loaded results
    """
    tracker = TrackingOrchestrator(config)
    tracker.load_tracking_results(output_dir)
    return tracker 