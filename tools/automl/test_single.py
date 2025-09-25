#!/usr/bin/env python3
"""
Simple test script for model artifact manager
"""

import sys
import os
sys.path.append('/Users/keremdelikoyun/Desktop/TriAgent')

from framework.triagent_framework.tools.automl.tracking.model_artifact_manager import ModelArtifactManager
from framework.triagent_framework.tools.automl.config import EnhancedAutoMLConfig

def test_model_artifact_manager():
    """Test model artifact saving functionality"""
    print("💾 TESTING MODEL ARTIFACT MANAGER")
    print("=" * 60)
    
    try:
        # Create configuration
        config = EnhancedAutoMLConfig(
            output_dir='/Users/keremdelikoyun/Desktop/TriAgent/framework/triagent_framework/data/automl'
        )
        
        # Initialize manager
        manager = ModelArtifactManager(config)
        
        # Test component availability
        test_results = {
            'save_model': hasattr(manager, 'save_model'),
            'save_all_models': hasattr(manager, 'save_all_models'),
            'save_model_performance': hasattr(manager, 'save_model_performance'),
            'load_model': hasattr(manager, 'load_model'),
            'get_model_metadata': hasattr(manager, 'get_model_metadata')
        }
        
        for component, available in test_results.items():
            status = "✅" if available else "❌"
            print(f"  {status} {component}: {'Available' if available else 'Missing'}")
        
        success_rate = sum(test_results.values()) / len(test_results)
        print(f"✅ Model artifact manager test completed: {success_rate:.1%} success rate")
        
        return success_rate > 0.8
        
    except Exception as e:
        print(f"❌ Model artifact manager test failed: {e}")
        import traceback
        print(traceback.format_exc())
        return False

if __name__ == "__main__":
    result = test_model_artifact_manager()
    print(f"\nTest result: {'PASSED' if result else 'FAILED'}")
