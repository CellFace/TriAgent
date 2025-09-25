#!/usr/bin/env python3
"""
Simple test to check available methods in AutoMLPipeline
"""

import sys
import os

# Add the current directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from main import AutoMLPipeline
from config import EnhancedAutoMLConfig

def check_methods():
    """Check what methods are available in AutoMLPipeline"""
    print("🔍 Checking AutoMLPipeline methods...")
    
    # Create a config
    config = EnhancedAutoMLConfig(
        base_output_dir="/tmp/test",
        time_budget=60,
        max_models=5
    )
    
    # Create pipeline
    pipeline = AutoMLPipeline(config)
    
    # Get all methods
    methods = [method for method in dir(pipeline) if not method.startswith('_')]
    
    print(f"✅ Available methods in AutoMLPipeline:")
    for method in sorted(methods):
        print(f"   - {method}")
    
    # Check specific methods
    print(f"\n🔍 Checking specific methods:")
    print(f"   - run_complete_pipeline: {'run_complete_pipeline' in methods}")
    print(f"   - execute_pipeline: {'execute_pipeline' in methods}")
    
    return methods

if __name__ == "__main__":
    methods = check_methods()