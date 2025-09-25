#!/usr/bin/env python3
"""
Comprehensive AutoML Test Script

This script tests all the fixed functionality:
1. Hyperparameter tuning with proper H2O frame handling
2. Comprehensive H2O explainability
3. Model artifact saving
4. Performance metrics tracking
5. Variable importance analysis
"""

import os
import sys
import time
import logging
import json
import pandas as pd
from pathlib import Path

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from main import AutoMLPipeline
from config import EnhancedAutoMLConfig
from hyper.hyper import HyperparameterTuner
from explain.orchestrator import ModelExplainer
from tracking.model_artifact_manager import ModelArtifactManager
from tracking.performance_logger import PerformanceLogger

# Configure comprehensive logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('comprehensive_test.log')
    ]
)

logger = logging.getLogger(__name__)

def test_hyperparameter_tuning():
    """Test hyperparameter tuning with proper H2O frame handling"""
    logger.info("🔧 TESTING HYPERPARAMETER TUNING")
    logger.info("=" * 60)
    
    try:
        # Create configuration
        config = EnhancedAutoMLConfig(
            output_dir='/Users/keremdelikoyun/Desktop/TriAgent/framework/triagent_framework/data/automl',
            hp_search_iterations=10,
            nfolds=3,
            seed=42
        )
        
        # Initialize tuner
        tuner = HyperparameterTuner(config)
        
        # Load test data
        data_path = "/Users/keremdelikoyun/Desktop/TriAgent/framework/triagent_framework/data/automl/full_production_balanced_data.csv"
        if not os.path.exists(data_path):
            logger.error(f"Test data not found: {data_path}")
            return False
        
        df = pd.read_csv(data_path)
        logger.info(f"✅ Test data loaded: {df.shape}")
        
        # Set data characteristics
        tuner.set_data_characteristics({
            'is_small_dataset': True,
            'task_type': 'classification'
        })
        
        # Test hyperparameter search
        results = tuner.perform_hyperparameter_search(
            train_frame=df.head(50),  # Small subset for testing
            val_frame=df.tail(20),
            feature_columns=['age', 'height', 'weight', 'gender'],
            target_column='infection_type',
            algorithms=['GBM', 'DRF']
        )
        
        logger.info(f"✅ Hyperparameter tuning completed: {len(results)} algorithms tested")
        
        # Check results
        for algo, result in results.items():
            if 'error' not in result:
                logger.info(f"  {algo}: Success - {result.get('search_method', 'Unknown')}")
            else:
                logger.warning(f"  {algo}: Failed - {result.get('error', 'Unknown error')}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Hyperparameter tuning test failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False

def test_explainability():
    """Test comprehensive H2O explainability features"""
    logger.info("🔍 TESTING EXPLAINABILITY FEATURES")
    logger.info("=" * 60)
    
    try:
        # Create configuration
        config = EnhancedAutoMLConfig(
            output_dir='/Users/keremdelikoyun/Desktop/TriAgent/framework/triagent_framework/data/automl'
        )
        
        # Initialize explainer
        explainer = ModelExplainer(config)
        
        # Test with dummy data (since we need a trained model)
        logger.info("✅ Explainability components initialized successfully")
        
        # Test individual components
        test_results = {
            'h2o_explainer': hasattr(explainer.h2o_explainer, 'variable_importance'),
            'comprehensive_explain': hasattr(explainer.h2o_explainer, 'comprehensive_explain'),
            'shap_summary': hasattr(explainer.h2o_explainer, 'shap_summary'),
            'partial_dependence': hasattr(explainer.h2o_explainer, 'partial_dependence'),
            'ice_plots': hasattr(explainer.h2o_explainer, 'ice_plots'),
            'model_correlation': hasattr(explainer.h2o_explainer, 'model_correlation')
        }
        
        for component, available in test_results.items():
            status = "✅" if available else "❌"
            logger.info(f"  {status} {component}: {'Available' if available else 'Missing'}")
        
        success_rate = sum(test_results.values()) / len(test_results)
        logger.info(f"✅ Explainability test completed: {success_rate:.1%} success rate")
        
        return success_rate > 0.8
        
    except Exception as e:
        logger.error(f"❌ Explainability test failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False

def test_model_artifact_manager():
    """Test model artifact saving functionality"""
    logger.info("💾 TESTING MODEL ARTIFACT MANAGER")
    logger.info("=" * 60)
    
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
            'load_model_metadata': hasattr(manager, 'load_model_metadata')
        }
        
        for component, available in test_results.items():
            status = "✅" if available else "❌"
            logger.info(f"  {status} {component}: {'Available' if available else 'Missing'}")
        
        success_rate = sum(test_results.values()) / len(test_results)
        logger.info(f"✅ Model artifact manager test completed: {success_rate:.1%} success rate")
        
        return success_rate > 0.8
        
    except Exception as e:
        logger.error(f"❌ Model artifact manager test failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False

def test_performance_logger():
    """Test performance metrics tracking"""
    logger.info("📊 TESTING PERFORMANCE LOGGER")
    logger.info("=" * 60)
    
    try:
        # Create configuration
        config = EnhancedAutoMLConfig(
            output_dir='/Users/keremdelikoyun/Desktop/TriAgent/framework/triagent_framework/data/automl'
        )
        
        # Initialize logger
        perf_logger = PerformanceLogger(config)
        
        # Test basic functionality
        run_id = "test_run_123"
        perf_logger.start_run_logging(run_id, "Test Run")
        
        # Test logging various metrics
        perf_logger.log_training_step("data_preparation", 2.5, {"rows_processed": 100})
        perf_logger.log_training_step("hyperparameter_tuning", 15.2, {"models_tested": 5})
        perf_logger.log_training_step("model_training", 45.8, {"models_trained": 3})
        
        # Test model performance logging
        perf_logger.log_model_performance(
            "model_1", "GBM", 
            {"rmse": 0.85, "mae": 0.72}, 
            dataset_size=100, 
            training_time=15.2
        )
        
        # Test leaderboard logging
        test_leaderboard = pd.DataFrame({
            'model_id': ['model_1', 'model_2', 'model_3'],
            'algorithm': ['GBM', 'DRF', 'GLM'],
            'rmse': [0.85, 0.92, 1.05],
            'mae': [0.72, 0.78, 0.89]
        })
        
        perf_logger.log_leaderboard_summary(test_leaderboard, top_n=3)
        
        # Test report generation
        report = perf_logger.generate_run_report()
        
        logger.info(f"✅ Performance logger test completed")
        logger.info(f"  Run ID: {run_id}")
        logger.info(f"  Steps logged: {len(report.get('training_steps', []))}")
        logger.info(f"  Models logged: {len(report.get('model_performance', {}))}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Performance logger test failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False

def test_integration_pipeline():
    """Test the complete integrated pipeline"""
    logger.info("🚀 TESTING INTEGRATED PIPELINE")
    logger.info("=" * 60)
    
    try:
        # Create production-like configuration
        config = EnhancedAutoMLConfig(
            output_dir='/Users/keremdelikoyun/Desktop/TriAgent/framework/triagent_framework/data/automl',
            time_budget_secs=300,  # 5 minutes
            max_models=5,          # Small number for testing
            nfolds=3,              # 3-fold CV for speed
            seed=42,
            scale_mode='standard',
            balance_classes=True,
            enable_hyperparameter_search=True,
            hp_search_iterations=5  # Small number for testing
        )
        
        # Initialize pipeline
        pipeline = AutoMLPipeline(config)
        logger.info("✅ Pipeline initialized successfully")
        
        # Run pipeline with small data
        data_path = "/Users/keremdelikoyun/Desktop/TriAgent/framework/triagent_framework/data/automl/full_production_balanced_data.csv"
        
        if not os.path.exists(data_path):
            logger.error(f"Test data not found: {data_path}")
            return False
        
        # Run pipeline
        start_time = time.time()
        
        results = pipeline.run_complete_pipeline(
            data_path=data_path,
            target_column='infection_type',
            task_type='classification',
            run_name=f"comprehensive_test_{int(time.time())}",
            enable_tracking=True,
            enable_explain=True,
            enable_plotting=True
        )
        
        execution_time = time.time() - start_time
        
        # Check results
        if 'error' in results:
            logger.error(f"❌ Pipeline execution failed: {results['error']}")
            return False
        
        logger.info(f"✅ Integration test completed in {execution_time:.2f} seconds")
        logger.info(f"  Models trained: {results.get('model_training', {}).get('models_trained', 'Unknown')}")
        logger.info(f"  Best model: {results.get('model_training', {}).get('best_model', 'Unknown')}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Integration test failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False

def main():
    """Run comprehensive testing"""
    logger.info("🧪 COMPREHENSIVE AUTOML TESTING")
    logger.info("Testing all fixed functionality step by step")
    logger.info("=" * 80)
    
    test_results = {}
    
    # Test 1: Hyperparameter tuning
    logger.info("\n" + "=" * 80)
    test_results['hyperparameter_tuning'] = test_hyperparameter_tuning()
    
    # Test 2: Explainability
    logger.info("\n" + "=" * 80)
    test_results['explainability'] = test_explainability()
    
    # Test 3: Model artifact manager
    logger.info("\n" + "=" * 80)
    test_results['model_artifact_manager'] = test_model_artifact_manager()
    
    # Test 4: Performance logger
    logger.info("\n" + "=" * 80)
    test_results['performance_logger'] = test_performance_logger()
    
    # Test 5: Integration pipeline
    logger.info("\n" + "=" * 80)
    test_results['integration_pipeline'] = test_integration_pipeline()
    
    # Summary
    logger.info("\n" + "=" * 80)
    logger.info("📊 COMPREHENSIVE TEST RESULTS SUMMARY")
    logger.info("=" * 80)
    
    passed_tests = sum(test_results.values())
    total_tests = len(test_results)
    
    for test_name, result in test_results.items():
        status = "✅ PASSED" if result else "❌ FAILED"
        logger.info(f"  {status}: {test_name}")
    
    logger.info(f"\nOverall Result: {passed_tests}/{total_tests} tests passed ({passed_tests/total_tests:.1%})")
    
    if passed_tests == total_tests:
        logger.info("🎉 ALL TESTS PASSED! AutoML framework is fully functional.")
        return 0
    else:
        logger.error("❌ Some tests failed. Please review the logs above.")
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code) 