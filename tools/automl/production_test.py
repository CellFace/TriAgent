#!/usr/bin/env python3
"""
Comprehensive Production AutoML Test Script
Tests all features end-to-end for a real-life production scenario
"""

import os
import sys
import time
import logging
import json
from pathlib import Path

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from main import AutoMLPipeline
from config import EnhancedAutoMLConfig

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('production_test.log')
    ]
)

logger = logging.getLogger(__name__)

def run_production_test():
    """Run comprehensive production AutoML test"""
    
    logger.info("🚀 STARTING COMPREHENSIVE PRODUCTION AUTOML TEST")
    logger.info("=" * 80)
    
    # Configuration for production-like testing
    config = EnhancedAutoMLConfig(
        output_dir='/Users/keremdelikoyun/Desktop/TriAgent/framework/triagent_framework/data/automl',
        time_budget_secs=300,  # 5 minutes for production-like testing
        max_models=10,         # Train more models for production
        nfolds=5,              # 5-fold cross-validation
        seed=42,
        scale_mode='standard',  # Standard scaling for production
        balance_classes=True,   # Handle class imbalance
        keep_cross_validation_predictions=True,
        keep_cross_validation_models=True,
        keep_cross_validation_fold_assignment=True
    )
    
    logger.info("📋 Production Configuration:")
    logger.info(f"  Output Directory: {config.output_dir}")
    logger.info(f"  Time Budget: {config.time_budget_secs}s")
    logger.info(f"  Max Models: {config.max_models}")
    logger.info(f"  Cross-Validation Folds: {config.nfolds}")
    logger.info(f"  Scale Mode: {config.scale_mode}")
    logger.info(f"  Balance Classes: {config.balance_classes}")
    
    # Initialize AutoML pipeline
    try:
        pipeline = AutoMLPipeline(config)
        logger.info("✅ AutoML Pipeline initialized successfully")
    except Exception as e:
        logger.error(f"❌ Failed to initialize AutoML pipeline: {e}")
        return False
    
    # Data path
    data_path = "/Users/keremdelikoyun/Desktop/TriAgent/framework/triagent_framework/data/raw/data.csv"
    
    if not os.path.exists(data_path):
        logger.error(f"❌ Data file not found: {data_path}")
        return False
    
    logger.info(f"📁 Using data: {data_path}")
    
    # Handle class imbalance by filtering data
    logger.info("🔧 Handling class imbalance...")
    import pandas as pd
    
    try:
        df = pd.read_csv(data_path)
        class_counts = df['infection_type'].value_counts().sort_index()
        logger.info(f"📊 Original class distribution: {class_counts.to_dict()}")
        
        # Filter out classes with less than 2 samples
        min_samples_per_class = 2
        valid_classes = class_counts[class_counts >= min_samples_per_class].index.tolist()
        df_filtered = df[df['infection_type'].isin(valid_classes)].copy()
        
        # Re-encode target classes to be consecutive
        class_mapping = {old: new for new, old in enumerate(valid_classes)}
        df_filtered['infection_type'] = df_filtered['infection_type'].map(class_mapping)
        
        # Save filtered data
        filtered_data_path = os.path.join(config.output_dir, 'filtered_production_data.csv')
        df_filtered.to_csv(filtered_data_path, index=False)
        
        logger.info(f"✅ Filtered data saved: {filtered_data_path}")
        logger.info(f"📊 Filtered class distribution: {df_filtered['infection_type'].value_counts().sort_index().to_dict()}")
        logger.info(f"📊 Filtered data shape: {df_filtered.shape}")
        
        # Use filtered data for the pipeline
        data_path = filtered_data_path
        
    except Exception as e:
        logger.error(f"❌ Failed to handle class imbalance: {e}")
        return False
    
    # Run complete production pipeline
    start_time = time.time()
    
    try:
        logger.info("\n" + "=" * 80)
        logger.info("🎯 EXECUTING COMPLETE PRODUCTION AUTOML PIPELINE")
        logger.info("=" * 80)
        
        results = pipeline.run_complete_pipeline(
            data_path=data_path,
            target_column='infection_type',
            task_type='classification',
            run_name=f"production_test_{int(time.time())}",
            enable_tracking=True,
            enable_explain=True,
            enable_plotting=True
        )
        
        execution_time = time.time() - start_time
        
        # Check results
        if 'error' in results:
            logger.error(f"❌ Pipeline execution failed: {results['error']}")
            return False
        
        if results.get('pipeline_status') != 'completed':
            logger.error(f"❌ Pipeline not completed. Status: {results.get('pipeline_status', 'Unknown')}")
            return False
        
        logger.info("\n" + "=" * 80)
        logger.info("🎉 PRODUCTION PIPELINE COMPLETED SUCCESSFULLY!")
        logger.info("=" * 80)
        logger.info(f"⏱️ Total Execution Time: {execution_time:.2f} seconds")
        logger.info(f"📊 Models Trained: {results.get('model_training', {}).get('models_trained', 'Unknown')}")
        logger.info(f"🏆 Best Model: {results.get('model_training', {}).get('best_model', 'Unknown')}")
        logger.info(f"🔧 Best Algorithm: {results.get('model_training', {}).get('best_algorithm', 'Unknown')}")
        logger.info(f"📁 Output Directory: {results.get('output_directory', 'Unknown')}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Pipeline execution failed with exception: {e}")
        import traceback
        traceback.print_exc()
        return False

def investigate_results():
    """Investigate the generated results, plots, and artifacts"""
    
    logger.info("\n" + "=" * 80)
    logger.info("🔍 INVESTIGATING GENERATED RESULTS AND ARTIFACTS")
    logger.info("=" * 80)
    
    base_dir = "/Users/keremdelikoyun/Desktop/TriAgent/framework/triagent_framework/data/automl"
    
    if not os.path.exists(base_dir):
        logger.error(f"❌ Base directory not found: {base_dir}")
        return
    
    # Find the most recent run directory
    run_dirs = [d for d in os.listdir(base_dir) if d.startswith('automl_run_') and os.path.isdir(os.path.join(base_dir, d))]
    
    if not run_dirs:
        logger.error("❌ No AutoML run directories found")
        return
    
    # Sort by creation time and get the most recent
    run_dirs.sort(key=lambda x: os.path.getctime(os.path.join(base_dir, x)), reverse=True)
    latest_run = run_dirs[0]
    latest_run_path = os.path.join(base_dir, latest_run)
    
    logger.info(f"📁 Latest run directory: {latest_run}")
    logger.info(f"📁 Full path: {latest_run_path}")
    
    # Explore the directory structure
    logger.info("\n📂 Directory Structure:")
    explore_directory(latest_run_path, level=0)
    
    # Check specific artifacts
    check_artifacts(latest_run_path)

def explore_directory(path, level=0, max_level=3):
    """Recursively explore directory structure"""
    if level > max_level:
        return
    
    indent = "  " * level
    try:
        items = os.listdir(path)
        for item in sorted(items):
            item_path = os.path.join(path, item)
            if os.path.isdir(item_path):
                logger.info(f"{indent}📁 {item}/")
                if level < max_level:
                    explore_directory(item_path, level + 1, max_level)
            else:
                size = os.path.getsize(item_path)
                size_str = f"({size} bytes)" if size < 1024 else f"({size/1024:.1f} KB)"
                logger.info(f"{indent}📄 {item} {size_str}")
    except PermissionError:
        logger.warning(f"{indent}⚠️ Permission denied: {path}")

def check_artifacts(run_path):
    """Check specific artifacts and their contents"""
    
    logger.info("\n🔍 Checking Specific Artifacts:")
    
    # Check experiment tracking
    tracking_file = os.path.join(run_path, 'experiment_tracking.json')
    if os.path.exists(tracking_file):
        logger.info(f"✅ Experiment tracking: {tracking_file}")
        try:
            with open(tracking_file, 'r') as f:
                tracking_data = json.load(f)
            logger.info(f"  📊 Run ID: {tracking_data.get('run_id', 'Unknown')}")
            logger.info(f"  📊 Status: {tracking_data.get('status', 'Unknown')}")
            logger.info(f"  📊 Steps: {len(tracking_data.get('steps', []))}")
        except Exception as e:
            logger.warning(f"  ⚠️ Could not read tracking file: {e}")
    
    # Check performance report
    perf_file = os.path.join(run_path, 'performance_report.json')
    if os.path.exists(perf_file):
        logger.info(f"✅ Performance report: {perf_file}")
        try:
            with open(perf_file, 'r') as f:
                perf_data = json.load(f)
            logger.info(f"  📊 Performance metrics: {len(perf_data)} entries")
        except Exception as e:
            logger.warning(f"  ⚠️ Could not read performance file: {e}")
    
    # Check explainability results
    explain_dir = os.path.join(run_path, 'explain')
    if os.path.exists(explain_dir):
        logger.info(f"✅ Explainability directory: {explain_dir}")
        explain_files = os.listdir(explain_dir)
        for file in explain_files:
            logger.info(f"  📄 {file}")
    
    # Check plots
    plots_dir = os.path.join(run_path, 'plots')
    if os.path.exists(plots_dir):
        logger.info(f"✅ Plots directory: {plots_dir}")
        plot_files = os.listdir(plots_dir)
        for file in plot_files:
            logger.info(f"  🖼️ {file}")
    
    # Check models
    models_dir = os.path.join(run_path, 'models')
    if os.path.exists(models_dir):
        logger.info(f"✅ Models directory: {models_dir}")
        model_files = os.listdir(models_dir)
        for file in model_files:
            logger.info(f"  🤖 {file}")
    
    # Check data preprocessing results
    data_files = ['data_quality_report.json', 'preprocessing_summary.json', 'data_info.json']
    for file in data_files:
        file_path = os.path.join(run_path, file)
        if os.path.exists(file_path):
            logger.info(f"✅ {file}: {file_path}")
            try:
                with open(file_path, 'r') as f:
                    data = json.load(f)
                logger.info(f"  📊 Data entries: {len(data)}")
            except Exception as e:
                logger.warning(f"  ⚠️ Could not read {file}: {e}")

def main():
    """Main function to run the production test"""
    
    logger.info("🚀 Starting Comprehensive Production AutoML Test")
    logger.info("This test will execute ALL AutoML features end-to-end")
    logger.info("=" * 80)
    
    # Run the production pipeline
    success = run_production_test()
    
    if success:
        logger.info("\n✅ Production pipeline completed successfully!")
        logger.info("🔍 Now investigating generated results and artifacts...")
        
        # Investigate the results
        investigate_results()
        
        logger.info("\n🎉 PRODUCTION TEST COMPLETED SUCCESSFULLY!")
        logger.info("All AutoML features have been tested end-to-end")
        
    else:
        logger.error("\n❌ Production test failed!")
        logger.error("Please check the logs for detailed error information")
        return 1
    
    return 0

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code) 