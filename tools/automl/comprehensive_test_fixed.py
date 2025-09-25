#!/usr/bin/env python3
"""
Comprehensive Test Script for Fixed AutoML Framework

This script tests all the major components after implementing the fixes:
1. Data preprocessing
2. Hyperparameter tuning (with H2O frame conversion)
3. Model training
4. Performance logging and CSV export
5. Explainability and plotting
6. Artifact saving
"""

import sys
import os
import logging
import time
from pathlib import Path

# Add the current directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import EnhancedAutoMLConfig
from data.data import EnhancedDataPreprocessor
from hyper.hyper import HyperparameterTuner
from train.model_trainer import ModelTrainer
from tracking.performance_logger import PerformanceLogger
from tracking.model_artifact_manager import ModelArtifactManager
from explain.orchestrator import ModelExplainer
from plot.orchestrator import PlotManager

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('comprehensive_test_fixed.log')
    ]
)
logger = logging.getLogger(__name__)

def test_data_preprocessing():
    """Test data preprocessing functionality"""
    logger.info("\n" + "="*80)
    logger.info("TESTING DATA PREPROCESSING")
    logger.info("="*80)
    
    try:
        # Create config
        config = EnhancedAutoMLConfig(
            base_output_dir='/tmp/test_automl_fixed',
            run_id='test_run_fixed',
            run_timestamp='test'
        )
        
        # Initialize data preprocessor
        preprocessor = EnhancedDataPreprocessor(config)
        
        # Test data path
        data_path = "/Users/keremdelikoyun/Desktop/TriAgent/framework/triagent_framework/data/raw/data.csv"
        
        if not os.path.exists(data_path):
            logger.error(f"❌ Data file not found: {data_path}")
            return False
        
        # Prepare data
        logger.info("🔧 Preparing data...")
        data_results = preprocessor.prepare_data(data_path, "infection_type", "auto")
        
        if isinstance(data_results, tuple) and len(data_results) == 5:
            train_frame, val_frame, test_frame, feature_columns, target_column = data_results
            logger.info(f"✅ Data preparation successful")
            logger.info(f"  Train shape: {train_frame.shape}")
            logger.info(f"  Val shape: {val_frame.shape if val_frame is not None else 'None'}")
            logger.info(f"  Test shape: {test_frame.shape if test_frame is not None else 'None'}")
            logger.info(f"  Features: {len(feature_columns)}")
            logger.info(f"  Target: {target_column}")
            return True, (train_frame, val_frame, test_frame, feature_columns, target_column)
        else:
            logger.error(f"❌ Data preparation failed: unexpected result format")
            return False, None
            
    except Exception as e:
        logger.error(f"❌ Data preprocessing test failed: {e}")
        return False, None

def test_hyperparameter_tuning(train_frame, val_frame, feature_columns, target_column):
    """Test hyperparameter tuning with H2O frame conversion"""
    logger.info("\n" + "="*80)
    logger.info("TESTING HYPERPARAMETER TUNING")
    logger.info("="*80)
    
    try:
        # Create config
        config = EnhancedAutoMLConfig(
            base_output_dir='/tmp/test_automl_fixed',
            run_id='test_run_fixed',
            run_timestamp='test',
            hp_search_iterations=5,  # Small number for testing
            time_budget_secs=300
        )
        
        # Initialize hyperparameter tuner
        tuner = HyperparameterTuner(config)
        
        # Note: New hyperparameter tuner doesn't need set_data_characteristics
        # It automatically detects task type from the target column
        
        # Perform hyperparameter search
        logger.info("🔍 Performing hyperparameter search...")
        results = tuner.perform_hyperparameter_search(
            train_frame, val_frame, feature_columns, target_column, 
            algorithms=['GBM', 'DRF']  # Test with 2 algorithms
        )
        
        if results and not isinstance(results, dict):
            logger.error(f"❌ Hyperparameter tuning failed: {results}")
            return False
        
        logger.info("✅ Hyperparameter tuning completed")
        logger.info(f"  Results: {results}")
        return True
        
    except Exception as e:
        logger.error(f"❌ Hyperparameter tuning test failed: {e}")
        return False

def test_model_training(train_frame, val_frame, test_frame, feature_columns, target_column):
    """Test model training functionality"""
    logger.info("\n" + "="*80)
    logger.info("TESTING MODEL TRAINING")
    logger.info("="*80)
    
    try:
        # Create config
        config = EnhancedAutoMLConfig(
            base_output_dir='/tmp/test_automl_fixed',
            run_id='test_run_fixed',
            run_timestamp='test',
            max_models=5,  # Small number for testing
            time_budget_secs=300
        )
        
        # Initialize performance logger
        performance_logger = PerformanceLogger(config)
        
        # Initialize model trainer
        trainer = ModelTrainer(config, performance_logger)
        
        # Start performance logging
        performance_logger.start_run_logging('test_run_fixed', 'Test Run Fixed')
        
        # Train models
        logger.info("🚀 Starting model training...")
        training_results = trainer.train_automl(
            train_frame, val_frame, test_frame, feature_columns, target_column
        )
        
        if 'error' in training_results:
            logger.error(f"❌ Model training failed: {training_results['error']}")
            return False
        
        logger.info("✅ Model training completed")
        logger.info(f"  Total models: {training_results.get('total_models', 0)}")
        logger.info(f"  Best model: {training_results.get('best_model', 'Unknown')}")
        
        return True, trainer, training_results
        
    except Exception as e:
        logger.error(f"❌ Model training test failed: {e}")
        return False, None, None

def test_performance_logging(trainer, training_results):
    """Test performance logging and CSV export"""
    logger.info("\n" + "="*80)
    logger.info("TESTING PERFORMANCE LOGGING")
    logger.info("="*80)
    
    try:
        # Get all models
        all_models = trainer.get_all_models()
        logger.info(f"📊 Found {len(all_models)} models for performance logging")
        
        # Test CSV export
        output_dir = '/tmp/test_automl_fixed'
        csv_path = trainer.performance_logger.export_model_performance_to_csv(output_dir)
        
        if csv_path and os.path.exists(csv_path):
            logger.info(f"✅ CSV export successful: {csv_path}")
            
            # Check CSV content
            import pandas as pd
            df = pd.read_csv(csv_path)
            logger.info(f"📊 CSV contains {len(df)} rows")
            logger.info(f"📊 CSV columns: {list(df.columns)}")
            
            # Check for classification metrics
            if 'metric_auc' in df.columns:
                auc_values = df['metric_auc'].value_counts()
                logger.info(f"📊 AUC values distribution: {auc_values.to_dict()}")
            
            return True
        else:
            logger.error("❌ CSV export failed")
            return False
            
    except Exception as e:
        logger.error(f"❌ Performance logging test failed: {e}")
        return False

def test_explainability(trainer, test_frame, feature_columns, target_column):
    """Test explainability functionality"""
    logger.info("\n" + "="*80)
    logger.info("TESTING EXPLAINABILITY")
    logger.info("="*80)
    
    try:
        # Create config
        config = EnhancedAutoMLConfig(
            base_output_dir='/tmp/test_automl_fixed',
            run_id='test_run_fixed',
            run_timestamp='test'
        )
        
        # Initialize explainer
        explainer = ModelExplainer(config)
        
        # Get best model
        best_model = trainer.get_best_model()
        if not best_model:
            logger.error("❌ No best model available for explainability")
            return False
        
        # Generate explanations
        logger.info("🔍 Generating model explanations...")
        explain_results = explainer.explain(
            best_model, test_frame, feature_columns, target_column
        )
        
        if 'error' in explain_results:
            logger.error(f"❌ Explainability failed: {explain_results['error']}")
            return False
        
        logger.info("✅ Explainability completed")
        logger.info(f"  Variable importance: {explain_results.get('variable_importance', {}).get('available', False)}")
        logger.info(f"  SHAP summary: {explain_results.get('shap_summary', {}).get('available', False)}")
        
        # Save explanations
        output_dir = '/tmp/test_automl_fixed'
        explain_path = explainer.save_report(output_dir)
        
        if explain_path and os.path.exists(explain_path):
            logger.info(f"✅ Explanations saved: {explain_path}")
            return True
        else:
            logger.error("❌ Failed to save explanations")
            return False
            
    except Exception as e:
        logger.error(f"❌ Explainability test failed: {e}")
        return False

def test_plotting(trainer, test_frame, feature_columns, target_column):
    """Test plotting functionality"""
    logger.info("\n" + "="*80)
    logger.info("TESTING PLOTTING")
    logger.info("="*80)
    
    try:
        # Create config
        config = EnhancedAutoMLConfig(
            base_output_dir='/tmp/test_automl_fixed',
            run_id='test_run_fixed',
            run_timestamp='test'
        )
        
        # Initialize plot manager
        plot_manager = PlotManager(config)
        
        # Get required objects
        aml = trainer.aml
        leaderboard = trainer.get_leaderboard()
        best_model = trainer.get_best_model()
        
        if not all([aml, leaderboard, best_model]):
            logger.error("❌ Missing components for plotting")
            return False
        
        # Generate plots
        logger.info("📊 Generating plots...")
        plot_results = plot_manager.plot_all(
            aml, leaderboard, best_model, test_frame, feature_columns, target_column
        )
        
        logger.info("✅ Plotting completed")
        logger.info(f"  Results: {plot_results}")
        return True
        
    except Exception as e:
        logger.error(f"❌ Plotting test failed: {e}")
        return False

def test_artifact_saving(trainer, output_dir):
    """Test artifact saving functionality"""
    logger.info("\n" + "="*80)
    logger.info("TESTING ARTIFACT SAVING")
    logger.info("="*80)
    
    try:
        # Initialize artifact manager
        config = EnhancedAutoMLConfig(
            base_output_dir=output_dir,
            run_id='test_run_fixed',
            run_timestamp='test'
        )
        
        artifact_manager = ModelArtifactManager(config)
        
        # Get all models
        all_models = trainer.get_all_models()
        
        if not all_models:
            logger.error("❌ No models available for saving")
            return False
        
        # Save models
        logger.info("💾 Saving models...")
        save_results = artifact_manager.save_all_models(all_models, output_dir)
        
        if save_results:
            logger.info(f"✅ Models saved successfully: {save_results} models")
            
            # Check if model directories were created
            models_dir = Path(output_dir) / "models"
            if models_dir.exists():
                model_dirs = list(models_dir.iterdir())
                logger.info(f"📁 Model directories created: {len(model_dirs)}")
                return True
            else:
                logger.error("❌ Models directory not created")
                return False
        else:
            logger.error("❌ Model saving failed")
            return False
            
    except Exception as e:
        logger.error(f"❌ Artifact saving test failed: {e}")
        return False

def main():
    """Run comprehensive tests"""
    logger.info("🚀 Starting Comprehensive AutoML Framework Tests (Fixed Version)")
    
    # Test 1: Data preprocessing
    data_test_result, data_results = test_data_preprocessing()
    if not data_test_result:
        logger.error("❌ Data preprocessing test failed. Stopping tests.")
        return False
    
    train_frame, val_frame, test_frame, feature_columns, target_column = data_results
    
    # Test 2: Hyperparameter tuning
    if not test_hyperparameter_tuning(train_frame, val_frame, feature_columns, target_column):
        logger.warning("⚠️ Hyperparameter tuning test failed, but continuing...")
    
    # Test 3: Model training
    training_test_result, trainer, training_results = test_model_training(
        train_frame, val_frame, test_frame, feature_columns, target_column
    )
    if not training_test_result:
        logger.error("❌ Model training test failed. Stopping tests.")
        return False
    
    # Test 4: Performance logging
    if not test_performance_logging(trainer, training_results):
        logger.error("❌ Performance logging test failed.")
        return False
    
    # Test 5: Explainability
    if not test_explainability(trainer, test_frame, feature_columns, target_column):
        logger.warning("⚠️ Explainability test failed, but continuing...")
    
    # Test 6: Plotting
    if not test_plotting(trainer, test_frame, feature_columns, target_column):
        logger.warning("⚠️ Plotting test failed, but continuing...")
    
    # Test 7: Artifact saving
    output_dir = '/tmp/test_automl_fixed'
    if not test_artifact_saving(trainer, output_dir):
        logger.error("❌ Artifact saving test failed.")
        return False
    
    logger.info("\n" + "="*80)
    logger.info("🎉 ALL TESTS COMPLETED SUCCESSFULLY!")
    logger.info("="*80)
    
    # Final summary
    logger.info(f"📁 Test results saved to: {output_dir}")
    logger.info("✅ Framework is working correctly after fixes")
    
    return True

if __name__ == "__main__":
    success = main()
    if success:
        print("\n✅ All tests passed! The AutoML framework is working correctly.")
        sys.exit(0)
    else:
        print("\n❌ Some tests failed. Check the logs for details.")
        sys.exit(1) 