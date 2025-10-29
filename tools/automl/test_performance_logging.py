#!/usr/bin/env python3
"""
Test script for performance logging functionality
"""

from pathlib import Path
import sys
import os
sys.path.append('str(Path(__file__).parent.parent.parent.parent)/framework/triagent_framework/tools/automl')

from tracking.performance_logger import PerformanceLogger
from config import EnhancedAutoMLConfig

def test_performance_logging():
    """Test performance logging functionality"""
    print("🧪 TESTING PERFORMANCE LOGGING")
    print("=" * 60)
    
    try:
        # Create configuration
        config = EnhancedAutoMLConfig(
            output_dir='str(Path(__file__).parent.parent.parent / "data" / "automl")'
        )
        
        # Initialize performance logger
        logger = PerformanceLogger(config)
        
        # Start a run
        logger.start_run_logging("test_run_123", "Test Run")
        
        # Log some model performance
        test_metrics = {
            'rank': 1,
            'rmse': 0.95,
            'mae': 0.79,
            'training_time': 5.2
        }
        
        logger.log_model_performance(
            "test_model_1", 
            "GBM", 
            test_metrics,
            dataset_size=100,
            training_time=5.2
        )
        
        # Log another model
        test_metrics2 = {
            'rank': 2,
            'rmse': 0.98,
            'mae': 0.82,
            'training_time': 4.8
        }
        
        logger.log_model_performance(
            "test_model_2", 
            "DRF", 
            test_metrics2,
            dataset_size=100,
            training_time=4.8
        )
        
        # Check current run metrics
        print(f"Current run metrics: {logger.current_run_metrics}")
        print(f"Model performance count: {len(logger.current_run_metrics.get('model_performance', {}))}")
        
        # Try to export to CSV
        csv_path = logger.export_model_performance_to_csv()
        if csv_path:
            print(f"✅ CSV exported successfully: {csv_path}")
        else:
            print("❌ CSV export failed")
        
        return True
        
    except Exception as e:
        print(f"❌ Performance logging test failed: {e}")
        import traceback
        print(traceback.format_exc())
        return False

if __name__ == "__main__":
    result = test_performance_logging()
    print(f"\nTest result: {'PASSED' if result else 'FAILED'}")
