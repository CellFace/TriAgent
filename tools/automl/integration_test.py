#!/usr/bin/env python3
"""
Integration Test for AutoML Framework

This script tests the complete integration of all components working together
in a production-like scenario.
"""

import sys
import os
import logging
from pathlib import Path

# Add the current directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from main import AutoMLPipeline

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(levelname)s:%(name)s:%(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('integration_test.log')
    ]
)

logger = logging.getLogger(__name__)

def run_integration_test():
    """Run complete integration test"""
    logger.info("🚀 Starting AutoML Framework Integration Test")
    logger.info("="*80)
    
    try:
        # Test configuration
        config = {
            'base_output_dir': '/Users/keremdelikoyun/Desktop/TriAgent/framework/triagent_framework/data/automl',
            'data_path': '/Users/keremdelikoyun/Desktop/TriAgent/framework/triagent_framework/data/raw/data.csv',
            'target_column': 'infection_type',
            'task_type': 'auto',
            'time_budget_secs': 600,  # 10 minutes
            'max_models': 15,
            'nfolds': 3,
            'seed': 42,
            'enable_hyperparameter_tuning': True,
            'enable_explainability': True,
            'enable_tracking': True,
            'hp_search_iterations': 10
        }
        
        # Initialize and run pipeline
        logger.info("🔧 Initializing AutoML Pipeline...")
        pipeline = AutoMLPipeline(config)
        
        logger.info("🚀 Running complete pipeline...")
        results = pipeline.run_complete_pipeline(
            data_path=config['data_path'],
            target_column=config['target_column'],
            task_type=config['task_type'],
            run_name='integration_test_run'
        )
        
        # Validate results
        if 'error' in results:
            logger.error(f"❌ Pipeline failed: {results['error']}")
            return False
        
        # Check artifacts
        logger.info("🔍 Validating generated artifacts...")
        
        run_dir = Path(pipeline.config.output_dir)
        
        # Check for required directories
        required_dirs = [
            'models', 'plots', 'explanations', 'individual_model_metrics',
            'artifacts', 'results', 'logs'
        ]
        
        for dir_name in required_dirs:
            dir_path = run_dir / dir_name
            if dir_path.exists() and any(dir_path.iterdir()):
                logger.info(f"✅ {dir_name} directory populated")
            else:
                logger.warning(f"⚠️ {dir_name} directory empty or missing")
        
        # Check for specific files
        expected_files = [
            'performance_report.json',
            'experiment_tracking.json',
            'data_quality_report.json',
            'preprocessing_summary.json'
        ]
        
        for file_name in expected_files:
            file_path = run_dir / file_name
            if file_path.exists():
                logger.info(f"✅ {file_name} generated")
            else:
                logger.warning(f"⚠️ {file_name} missing")
        
        # Check CSV export
        csv_path = run_dir / 'individual_model_metrics' / 'individual_model_performance.csv'
        if csv_path.exists():
            import pandas as pd
            df = pd.read_csv(csv_path)
            logger.info(f"✅ Performance CSV generated with {len(df)} models")
            
            # Check for key metrics
            required_metrics = ['metric_logloss', 'metric_accuracy', 'metric_mean_per_class_error']
            for metric in required_metrics:
                if metric in df.columns:
                    non_unknown = df[df[metric] != 'Unknown']
                    logger.info(f"✅ {metric}: {len(non_unknown)} valid values")
                else:
                    logger.warning(f"⚠️ {metric} missing from CSV")
        else:
            logger.warning("⚠️ Performance CSV not generated")
        
        # Summary
        logger.info("="*80)
        logger.info("🎉 INTEGRATION TEST SUMMARY")
        logger.info("="*80)
        logger.info(f"✅ Pipeline Status: {'SUCCESS' if 'error' not in results else 'FAILED'}")
        logger.info(f"📊 Models Trained: {results.get('total_models', 0)}")
        logger.info(f"🎯 Best Model: {results.get('best_model_id', 'Unknown')}")
        logger.info(f"📁 Output Directory: {pipeline.config.output_dir}")
        logger.info(f"⏱️ Execution Time: {results.get('execution_time', 0):.2f} seconds")
        
        return True
        
    except Exception as e:
        logger.exception(f"❌ Integration test failed: {e}")
        return False

if __name__ == "__main__":
    success = run_integration_test()
    if success:
        logger.info("✅ Integration test PASSED!")
        sys.exit(0)
    else:
        logger.error("❌ Integration test FAILED!")
        sys.exit(1)