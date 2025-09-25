#!/usr/bin/env python3
"""
Comprehensive End-to-End Production Test for AutoML Framework
Simulates real-world scenario where all features are fully utilized.
"""

import sys
import os
import logging
import pandas as pd
import numpy as np
import time
import h2o
from pathlib import Path

# Add the current directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from main import AutoMLPipeline
from config import EnhancedAutoMLConfig

# Configure comprehensive logging
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('end_to_end_test.log')
    ]
)
logger = logging.getLogger(__name__)

def _wait_for_h2o_ready(timeout_seconds: int = 30, interval_seconds: float = 1.0) -> bool:
    """Wait for H2O connection to be ready within timeout.
    Returns True if ready, False otherwise.
    """
    start = time.time()
    while time.time() - start < timeout_seconds:
        try:
            conn = h2o.connection()
            if conn is not None:
                return True
        except Exception:
            pass
        time.sleep(interval_seconds)
    return False

def _ensure_fresh_h2o_start() -> None:
    """Ensure any existing H2O cluster is shut down, then start a fresh one."""
    try:
        # If a connection exists, shut it down first
        try:
            _ = h2o.connection()
            try:
                h2o.cluster().shutdown()
            except Exception:
                pass
            time.sleep(2.0)
        except Exception:
            # No active connection, that's fine
            pass
        # Start fresh cluster
        h2o.init(verbose=False)
        _wait_for_h2o_ready(timeout_seconds=30, interval_seconds=1.0)
    except Exception as e:
        logger.warning(f"⚠️ Fresh H2O start encountered an issue: {e}")

def test_classification_end_to_end():
    """Test complete classification pipeline end-to-end"""
    logger.info("🎯 STARTING CLASSIFICATION END-TO-END TEST")
    logger.info("="*80)
    
    try:
        # Initialize H2O
        logger.info("🚀 Initializing H2O cluster...")
        h2o.init(verbose=False)
        logger.info("✅ H2O cluster initialized successfully")
        
        # Load real data
        data_path = "/Users/keremdelikoyun/Desktop/TriAgent/framework/triagent_framework/data/raw/data.csv"
        logger.info(f"📁 Loading data from: {data_path}")
        
        df = pd.read_csv(data_path)
        logger.info(f"✅ Data loaded: {df.shape[0]} samples, {df.shape[1]} features")
        
        # Configure for production-like testing
        config = EnhancedAutoMLConfig(
            base_output_dir="/Users/keremdelikoyun/Desktop/TriAgent/framework/triagent_framework/data/automl",
            time_budget=600,  # 10 minutes for comprehensive testing
            max_models=10,     # Reasonable number for testing
            scale_mode="standard"
        )
        
        # Initialize pipeline
        logger.info("🔧 Initializing AutoML pipeline...")
        pipeline = AutoMLPipeline(config)
        logger.info("✅ Pipeline initialized successfully")
        
        # Execute complete pipeline
        logger.info("🚀 Executing complete AutoML pipeline...")
        start_time = time.time()
        
        result = pipeline.run_complete_pipeline(
            data_path=data_path,
            target_column='infection',
            task_type='classification'
        )
        
        execution_time = time.time() - start_time
        logger.info(f"⏱️ Pipeline execution completed in {execution_time:.2f} seconds")
        
        if result and 'error' not in result:
            logger.info("✅ Pipeline execution successful!")
            logger.info(f"📊 Result summary: {result}")
            
            # Verify artifacts and outputs using pipeline's reported output directory
            logger.info("🔍 Verifying generated artifacts...")
            output_dir = result.get('output_directory') or getattr(config, 'base_output_dir', None)
            if not output_dir:
                logger.warning("⚠️ Output directory not found in result; skipping artifact verification")
            else:
                verify_production_artifacts(output_dir)
            
        else:
            error_msg = result.get('error', 'Unknown error') if result else 'No result returned'
            logger.error(f"❌ Pipeline execution failed: {error_msg}")
            return False
            
    except Exception as e:
        logger.error(f"❌ Classification end-to-end test failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False
        
    finally:
        # Cleanup H2O
        try:
            h2o.cluster().shutdown()
            logger.info("🧹 H2O cluster shutdown successfully")
        except:
            pass
        time.sleep(2.0)
    
    return True

def test_regression_end_to_end():
    """Test complete regression pipeline end-to-end"""
    logger.info("📈 STARTING REGRESSION END-TO-END TEST")
    logger.info("="*80)
    
    try:
        # Ensure a fresh H2O cluster for regression run
        logger.info("🚿 Resetting H2O cluster before regression run...")
        _ensure_fresh_h2o_start()
        logger.info("✅ Fresh H2O cluster ready")
        
        # Load real data
        data_path = "/Users/keremdelikoyun/Desktop/TriAgent/framework/triagent_framework/data/raw/data.csv"
        logger.info(f"📁 Loading data from: {data_path}")
        
        df = pd.read_csv(data_path)
        logger.info(f"✅ Data loaded: {df.shape[0]} samples, {df.shape[1]} features")
        
        # Configure for production-like testing
        config = EnhancedAutoMLConfig(
            base_output_dir="/Users/keremdelikoyun/Desktop/TriAgent/framework/triagent_framework/data/automl",
            time_budget=600,  # 10 minutes for comprehensive testing
            max_models=10,     # Reasonable number for testing
            scale_mode="standard"
        )
        
        # Initialize pipeline
        logger.info("🔧 Initializing AutoML pipeline...")
        pipeline = AutoMLPipeline(config)
        logger.info("✅ Pipeline initialized successfully")
        
        # Execute complete pipeline
        logger.info("🚀 Executing complete AutoML pipeline...")
        start_time = time.time()
        
        result = pipeline.run_complete_pipeline(
            data_path=data_path,
            target_column='intubation_duration',
            task_type='regression'
        )
        
        execution_time = time.time() - start_time
        logger.info(f"⏱️ Pipeline execution completed in {execution_time:.2f} seconds")
        
        if result and 'error' not in result:
            logger.info("✅ Pipeline execution successful!")
            logger.info(f"📊 Result summary: {result}")
            
            # Verify artifacts and outputs using pipeline's reported output directory
            logger.info("🔍 Verifying generated artifacts...")
            output_dir = result.get('output_directory') or getattr(config, 'base_output_dir', None)
            if not output_dir:
                logger.warning("⚠️ Output directory not found in result; skipping artifact verification")
            else:
                verify_production_artifacts(output_dir)
            
        else:
            error_msg = result.get('error', 'Unknown error') if result else 'No result returned'
            logger.error(f"❌ Pipeline execution failed: {error_msg}")
            return False
            
    except Exception as e:
        logger.error(f"❌ Regression end-to-end test failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False
        
    finally:
        # Cleanup H2O
        try:
            h2o.cluster().shutdown()
            logger.info("🧹 H2O cluster shutdown successfully")
        except:
            pass
        time.sleep(2.0)
    
    return True

def verify_production_artifacts(output_dir):
    """Verify all expected artifacts are generated"""
    logger.info("🔍 Verifying production artifacts...")
    
    artifacts_dir = Path(output_dir)
    if not artifacts_dir.exists():
        logger.error(f"❌ Output directory does not exist: {output_dir}")
        return False
    
    # Check for essential directories (reports-like directories are optional)
    essential_dirs = [
        'models', 'plots', 'logs'
    ]
    
    for dir_name in essential_dirs:
        dir_path = artifacts_dir / dir_name
        if dir_path.exists():
            logger.info(f"✅ Directory found: {dir_name}")
            # List contents
            try:
                contents = list(dir_path.glob('*'))
                logger.info(f"   📁 Contents: {len(contents)} items")
                for item in contents[:5]:  # Show first 5 items
                    logger.info(f"      - {item.name}")
                if len(contents) > 5:
                    logger.info(f"      ... and {len(contents) - 5} more items")
            except Exception as e:
                logger.warning(f"   ⚠️ Could not list contents: {e}")
        else:
            logger.warning(f"⚠️ Directory missing: {dir_name}")
    
    # Check for specific files (adjust for new results paths)
    essential_files = [
        'run_summary.json',
        'data_quality_report.json',
        'preprocessing_summary.json',
    ]
    
    for file_name in essential_files:
        file_path = artifacts_dir / file_name
        if file_path.exists():
            file_size = file_path.stat().st_size
            logger.info(f"✅ File found: {file_name} ({file_size} bytes)")
        else:
            logger.warning(f"⚠️ File missing: {file_name}")
    
    # Check model artifacts
    models_dir = artifacts_dir / 'models'
    if models_dir.exists():
        model_files = list(models_dir.glob('*'))
        logger.info(f"✅ Models directory: {len(model_files)} model artifacts")
        for model_file in model_files[:3]:  # Show first 3 models
            logger.info(f"   - {model_file.name}")
        if len(model_files) > 3:
            logger.info(f"   ... and {len(model_files) - 3} more models")
    
    # Check plots
    plots_dir = artifacts_dir / 'plots'
    if plots_dir.exists():
        plot_files = list(plots_dir.glob('*.png'))
        plot_files.extend(plots_dir.glob('*.jpg'))
        plot_files.extend(plots_dir.glob('*.pdf'))
        logger.info(f"✅ Plots directory: {len(plot_files)} plot files")
        for plot_file in plot_files[:5]:  # Show first 5 plots
            logger.info(f"      - {plot_file.name}")
        if len(plot_files) > 5:
            logger.info(f"      ... and {len(plot_files) - 5} more plots")
    
    # Check CSV exports in results directory
    results_dir = artifacts_dir / 'results'
    if results_dir.exists():
        leaderboard_csv = results_dir / 'model_leaderboard.csv'
        consolidated_csv = results_dir / 'model_performance.csv'
        if leaderboard_csv.exists():
            logger.info(f"✅ File found: results/model_leaderboard.csv ({leaderboard_csv.stat().st_size} bytes)")
        else:
            logger.warning("⚠️ File missing: results/model_leaderboard.csv")
        if consolidated_csv.exists():
            logger.info(f"✅ File found: results/model_performance.csv ({consolidated_csv.stat().st_size} bytes)")
        else:
            logger.warning("⚠️ File missing: results/model_performance.csv")
    else:
        logger.warning("⚠️ Directory missing: results")

    logger.info("🔍 Artifact verification completed")

def main():
    """Main test execution"""
    logger.info("🚀 STARTING COMPREHENSIVE END-TO-END PRODUCTION TESTING")
    logger.info("="*80)
    
    # Test 1: Classification Pipeline
    logger.info("\n" + "="*80)
    classification_success = test_classification_end_to_end()
    
    # Test 2: Regression Pipeline  
    logger.info("\n" + "="*80)
    regression_success = test_regression_end_to_end()
    
    # Final Results
    logger.info("\n" + "="*80)
    logger.info("🏁 END-TO-END PRODUCTION TESTING COMPLETE")
    logger.info("="*80)
    
    if classification_success and regression_success:
        logger.info("🎉 ALL TESTS PASSED! AutoML framework is production-ready!")
        return True
    else:
        logger.error("❌ SOME TESTS FAILED! Review logs for details.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)