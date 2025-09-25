#!/usr/bin/env python3
"""
Full Production AutoML Test Script
Real-world end-to-end test without constraints for comprehensive validation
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

# Configure comprehensive logging
logging.basicConfig(
    level=logging.DEBUG,  # Maximum verbosity
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('full_production_test.log')
    ]
)

logger = logging.getLogger(__name__)

def create_full_production_config():
    """Create production-grade configuration without constraints"""
    
    logger.info("🔧 Creating full production configuration...")
    
    config = EnhancedAutoMLConfig(
        output_dir='/Users/keremdelikoyun/Desktop/TriAgent/framework/triagent_framework/data/automl',
        
        # Extended time and model limits for thorough testing
        time_budget_secs=3600,  # 1 hour for comprehensive training
        max_models=50,          # Allow up to 50 models
        
        # Comprehensive cross-validation
        nfolds=10,              # 10-fold CV for robust validation
        seed=42,
        
        # Advanced preprocessing and scaling
        scale_mode='comprehensive',  # Most thorough preprocessing
        balance_classes=True,        # Handle class imbalance
        
        # Enhanced hyperparameter search
        enable_hyperparameter_search=True,
        hp_search_iterations=100,    # Extensive hyperparameter search
        
        # Comprehensive cross-validation settings
        cv_strategy='stratified',
        keep_cross_validation_predictions=True,
        keep_cross_validation_models=True,
        keep_cross_validation_fold_assignment=True,
        
        # Enhanced data splitting for robust evaluation
        train_size=0.7,
        val_size=0.15,
        test_size=0.15,
        
        # Include all available algorithms
        include_algos=[],  # Empty = include all
        exclude_algos=[],  # No exclusions
        
        # Enhanced H2O cluster settings for maximum performance
        max_mem_size='8G',  # Increased memory
        nthreads=-1,        # Use all available threads
        
        # Comprehensive output settings
        save_all_models=True,
        generate_plots=True,
        save_training_logs=True,
        save_model_artifacts=True,
    )
    
    logger.info("✅ Full production configuration created:")
    logger.info(f"  🕐 Time Budget: {config.time_budget_secs} seconds ({config.time_budget_secs/3600:.1f} hours)")
    logger.info(f"  🤖 Max Models: {config.max_models}")
    logger.info(f"  🔄 Cross-Validation: {config.nfolds}-fold {config.cv_strategy}")
    logger.info(f"  🔧 Scale Mode: {config.scale_mode}")
    logger.info(f"  🔍 Hyperparameter Search: {config.hp_search_iterations} iterations")
    logger.info(f"  💾 Memory: {config.max_mem_size}, Threads: {config.nthreads}")
    
    return config

def analyze_original_data():
    """Analyze the original data to understand the problem"""
    
    logger.info("📊 Analyzing original data...")
    
    data_path = "/Users/keremdelikoyun/Desktop/TriAgent/framework/triagent_framework/data/raw/data.csv"
    
    try:
        df = pd.read_csv(data_path)
        
        logger.info("=" * 80)
        logger.info("📋 ORIGINAL DATA ANALYSIS")
        logger.info("=" * 80)
        
        # Basic statistics
        logger.info(f"📊 Dataset Shape: {df.shape}")
        logger.info(f"📊 Total Features: {df.shape[1] - 1}")  # Excluding target
        logger.info(f"📊 Total Samples: {df.shape[0]}")
        
        # Target analysis
        target_col = 'infection_type'
        if target_col in df.columns:
            logger.info(f"🎯 Target Column: {target_col}")
            class_counts = df[target_col].value_counts().sort_index()
            logger.info(f"📊 Class Distribution:")
            for class_val, count in class_counts.items():
                percentage = (count / len(df)) * 100
                logger.info(f"    Class {class_val}: {count} samples ({percentage:.1f}%)")
            
            # Check for class imbalance
            min_class_size = class_counts.min()
            max_class_size = class_counts.max()
            imbalance_ratio = max_class_size / min_class_size
            logger.info(f"📊 Class Imbalance Ratio: {imbalance_ratio:.2f}")
            
            if min_class_size < 2:
                logger.warning(f"⚠️ Class with only {min_class_size} sample(s) detected!")
                classes_to_remove = class_counts[class_counts < 2].index.tolist()
                logger.info(f"🔧 Will remove classes: {classes_to_remove}")
                return prepare_balanced_data(df, target_col, classes_to_remove)
        
        # Feature types
        numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        
        if target_col in numeric_cols:
            numeric_cols.remove(target_col)
        if target_col in categorical_cols:
            categorical_cols.remove(target_col)
            
        logger.info(f"📊 Numeric Features: {len(numeric_cols)}")
        logger.info(f"📊 Categorical Features: {len(categorical_cols)}")
        
        # Missing values
        missing_counts = df.isnull().sum()
        missing_features = missing_counts[missing_counts > 0]
        if len(missing_features) > 0:
            logger.info(f"❗ Missing Values Found in {len(missing_features)} features:")
            for feature, count in missing_features.items():
                percentage = (count / len(df)) * 100
                logger.info(f"    {feature}: {count} ({percentage:.1f}%)")
        else:
            logger.info("✅ No missing values detected")
        
        logger.info("=" * 80)
        
        return data_path
        
    except Exception as e:
        logger.error(f"❌ Failed to analyze data: {e}")
        raise

def prepare_balanced_data(df, target_col, classes_to_remove):
    """Prepare balanced dataset by removing problematic classes"""
    
    logger.info("🔧 Preparing balanced dataset...")
    
    original_shape = df.shape
    
    # Remove classes with insufficient samples
    df_filtered = df[~df[target_col].isin(classes_to_remove)].copy()
    
    # Re-encode target classes to be consecutive
    valid_classes = sorted(df_filtered[target_col].unique())
    class_mapping = {old: new for new, old in enumerate(valid_classes)}
    df_filtered[target_col] = df_filtered[target_col].map(class_mapping)
    
    # Save filtered data
    output_dir = '/Users/keremdelikoyun/Desktop/TriAgent/framework/triagent_framework/data/automl'
    os.makedirs(output_dir, exist_ok=True)
    filtered_data_path = os.path.join(output_dir, 'full_production_balanced_data.csv')
    df_filtered.to_csv(filtered_data_path, index=False)
    
    # Log changes
    new_shape = df_filtered.shape
    samples_removed = original_shape[0] - new_shape[0]
    
    logger.info(f"✅ Balanced dataset prepared:")
    logger.info(f"    Original: {original_shape}")
    logger.info(f"    Filtered: {new_shape}")
    logger.info(f"    Removed: {samples_removed} samples")
    logger.info(f"    Saved to: {filtered_data_path}")
    
    # New class distribution
    new_class_counts = df_filtered[target_col].value_counts().sort_index()
    logger.info(f"📊 New Class Distribution:")
    for class_val, count in new_class_counts.items():
        percentage = (count / len(df_filtered)) * 100
        logger.info(f"    Class {class_val}: {count} samples ({percentage:.1f}%)")
    
    return filtered_data_path

def run_full_production_pipeline():
    """Run the complete AutoML pipeline with full production settings"""
    
    logger.info("🚀 STARTING FULL PRODUCTION AUTOML PIPELINE")
    logger.info("=" * 100)
    
    # Create production configuration
    config = create_full_production_config()
    
    # Analyze and prepare data
    data_path = analyze_original_data()
    
    # Initialize AutoML pipeline
    try:
        logger.info("🔧 Initializing AutoML Pipeline...")
        pipeline = AutoMLPipeline(config)
        logger.info("✅ AutoML Pipeline initialized successfully")
    except Exception as e:
        logger.error(f"❌ Failed to initialize AutoML pipeline: {e}")
        raise
    
    # Run complete pipeline
    start_time = time.time()
    
    try:
        logger.info("\n" + "=" * 100)
        logger.info("🎯 EXECUTING FULL PRODUCTION AUTOML PIPELINE")
        logger.info("=" * 100)
        logger.info("⚠️  This is a comprehensive test that may take up to 1 hour")
        logger.info("📊 All constraints removed for maximum model performance")
        logger.info("=" * 100)
        
        results = pipeline.run_complete_pipeline(
            data_path=data_path,
            target_column='infection_type',
            task_type='classification',
            run_name=f"full_production_test_{int(time.time())}",
            enable_tracking=True,
            enable_explain=True,
            enable_plotting=True
        )
        
        execution_time = time.time() - start_time
        
        # Analyze results
        if 'error' in results:
            logger.error(f"❌ Pipeline execution failed: {results['error']}")
            return False
        
        if results.get('pipeline_status') != 'completed':
            logger.error(f"❌ Pipeline not completed. Status: {results.get('pipeline_status', 'Unknown')}")
            return False
        
        logger.info("\n" + "=" * 100)
        logger.info("🎉 FULL PRODUCTION PIPELINE COMPLETED SUCCESSFULLY!")
        logger.info("=" * 100)
        logger.info(f"⏱️ Total Execution Time: {execution_time:.2f} seconds ({execution_time/3600:.2f} hours)")
        logger.info(f"📊 Models Trained: {results.get('model_training', {}).get('models_trained', 'Unknown')}")
        logger.info(f"🏆 Best Model: {results.get('model_training', {}).get('best_model', 'Unknown')}")
        logger.info(f"🔧 Best Algorithm: {results.get('model_training', {}).get('best_algorithm', 'Unknown')}")
        logger.info(f"📁 Output Directory: {results.get('output_directory', 'Unknown')}")
        
        # Detailed results analysis
        analyze_pipeline_results(results)
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Pipeline execution failed with exception: {e}")
        import traceback
        logger.error("📋 Full traceback:")
        logger.error(traceback.format_exc())
        return False

def analyze_pipeline_results(results):
    """Analyze and log detailed pipeline results"""
    
    logger.info("\n" + "=" * 80)
    logger.info("📊 DETAILED PIPELINE RESULTS ANALYSIS")
    logger.info("=" * 80)
    
    # Data preparation results
    data_prep = results.get('data_preparation', {})
    logger.info("📋 Data Preparation:")
    logger.info(f"    Duration: {data_prep.get('duration', 'N/A')} seconds")
    logger.info(f"    Final Shape: {data_prep.get('final_shape', 'N/A')}")
    logger.info(f"    Features: {data_prep.get('features', 'N/A')}")
    logger.info(f"    Target: {data_prep.get('target_column', 'N/A')}")
    
    # Hyperparameter tuning results
    hp_tuning = results.get('hyperparameter_tuning', {})
    logger.info("🔍 Hyperparameter Tuning:")
    logger.info(f"    Duration: {hp_tuning.get('duration', 'N/A')} seconds")
    logger.info(f"    Algorithms Tested: {hp_tuning.get('algorithms_tested', 'N/A')}")
    
    # Model training results
    model_training = results.get('model_training', {})
    logger.info("🤖 Model Training:")
    logger.info(f"    Duration: {model_training.get('duration', 'N/A')} seconds")
    logger.info(f"    Models Trained: {model_training.get('models_trained', 'N/A')}")
    logger.info(f"    Best Model: {model_training.get('best_model', 'N/A')}")
    logger.info(f"    Best Algorithm: {model_training.get('best_algorithm', 'N/A')}")
    
    # Output information
    logger.info("📁 Output Information:")
    logger.info(f"    Directory: {results.get('output_directory', 'N/A')}")
    logger.info(f"    Run ID: {results.get('run_id', 'N/A')}")
    logger.info(f"    Timestamp: {results.get('timestamp', 'N/A')}")

def investigate_comprehensive_results():
    """Investigate all generated results with detailed analysis"""
    
    logger.info("\n" + "=" * 80)
    logger.info("🔍 COMPREHENSIVE RESULTS INVESTIGATION")
    logger.info("=" * 80)
    
    base_dir = "/Users/keremdelikoyun/Desktop/TriAgent/framework/triagent_framework/data/automl"
    
    if not os.path.exists(base_dir):
        logger.error(f"❌ Base directory not found: {base_dir}")
        return
    
    # Find the most recent run
    run_dirs = [d for d in os.listdir(base_dir) if d.startswith('automl_run_') and os.path.isdir(os.path.join(base_dir, d))]
    
    if not run_dirs:
        logger.error("❌ No AutoML run directories found")
        return
    
    # Get the latest run
    run_dirs.sort(key=lambda x: os.path.getctime(os.path.join(base_dir, x)), reverse=True)
    latest_run = run_dirs[0]
    latest_run_path = os.path.join(base_dir, latest_run)
    
    logger.info(f"📁 Latest Run: {latest_run}")
    logger.info(f"📁 Full Path: {latest_run_path}")
    
    # Detailed file analysis
    analyze_generated_artifacts(latest_run_path)
    
    # Performance analysis
    analyze_model_performance(latest_run_path)
    
    # Visualization analysis
    analyze_visualizations(latest_run_path)

def analyze_generated_artifacts(run_path):
    """Analyze all generated artifacts in detail"""
    
    logger.info("\n📋 ARTIFACT ANALYSIS:")
    
    artifact_files = [
        'experiment_tracking.json',
        'performance_report.json', 
        'data_quality_report.json',
        'preprocessing_summary.json',
        'data_info.json'
    ]
    
    for file_name in artifact_files:
        file_path = os.path.join(run_path, file_name)
        if os.path.exists(file_path):
            try:
                with open(file_path, 'r') as f:
                    data = json.load(f)
                
                logger.info(f"✅ {file_name}:")
                logger.info(f"    Size: {os.path.getsize(file_path)} bytes")
                logger.info(f"    Entries: {len(data) if isinstance(data, (dict, list)) else 'N/A'}")
                
                # Specific analysis for each file type
                if file_name == 'data_quality_report.json':
                    quality_score = data.get('overall_quality_score', 'N/A')
                    issues_found = data.get('total_issues', 'N/A')
                    logger.info(f"    Quality Score: {quality_score}")
                    logger.info(f"    Issues Found: {issues_found}")
                    
                elif file_name == 'performance_report.json':
                    for key, value in data.items():
                        logger.info(f"    {key}: {value}")
                        
            except Exception as e:
                logger.warning(f"⚠️ Could not analyze {file_name}: {e}")
        else:
            logger.warning(f"⚠️ Missing: {file_name}")

def analyze_model_performance(run_path):
    """Analyze model performance in detail"""
    
    logger.info("\n🤖 MODEL PERFORMANCE ANALYSIS:")
    
    # Check for model-related files
    models_dir = os.path.join(run_path, 'models')
    if os.path.exists(models_dir):
        model_files = os.listdir(models_dir)
        logger.info(f"📊 Models Directory: {len(model_files)} files")
        for file in model_files[:10]:  # Show first 10
            logger.info(f"    📄 {file}")
        if len(model_files) > 10:
            logger.info(f"    ... and {len(model_files) - 10} more files")
    
    # Check performance metrics
    perf_file = os.path.join(run_path, 'performance_report.json')
    if os.path.exists(perf_file):
        try:
            with open(perf_file, 'r') as f:
                perf_data = json.load(f)
            logger.info("📊 Performance Metrics:")
            for metric, value in perf_data.items():
                logger.info(f"    {metric}: {value}")
        except Exception as e:
            logger.warning(f"⚠️ Could not read performance report: {e}")

def analyze_visualizations(run_path):
    """Analyze generated visualizations"""
    
    logger.info("\n📊 VISUALIZATION ANALYSIS:")
    
    plots_dir = os.path.join(run_path, 'plots')
    if os.path.exists(plots_dir):
        plot_files = os.listdir(plots_dir)
        logger.info(f"🖼️ Generated Plots: {len(plot_files)}")
        for plot_file in plot_files:
            plot_path = os.path.join(plots_dir, plot_file)
            size_kb = os.path.getsize(plot_path) / 1024
            logger.info(f"    📊 {plot_file} ({size_kb:.1f} KB)")
    else:
        logger.warning("⚠️ No plots directory found")
    
    # Check explainability results
    explain_dir = os.path.join(run_path, 'explain')
    if os.path.exists(explain_dir):
        explain_files = os.listdir(explain_dir)
        logger.info(f"🔬 Explainability Files: {len(explain_files)}")
        for explain_file in explain_files:
            logger.info(f"    📄 {explain_file}")

def main():
    """Main function for full production testing"""
    
    logger.info("🚀 FULL PRODUCTION AUTOML TESTING")
    logger.info("This comprehensive test will run without any constraints")
    logger.info("Expected duration: Up to 1 hour for thorough validation")
    logger.info("=" * 100)
    
    # Record start time
    overall_start = time.time()
    
    # Run the full pipeline
    success = run_full_production_pipeline()
    
    if success:
        logger.info("\n✅ FULL PRODUCTION PIPELINE SUCCESSFUL!")
        
        # Comprehensive results investigation
        investigate_comprehensive_results()
        
        overall_duration = time.time() - overall_start
        logger.info(f"\n🎉 COMPLETE TEST FINISHED SUCCESSFULLY!")
        logger.info(f"⏱️ Total Test Duration: {overall_duration:.2f} seconds ({overall_duration/3600:.2f} hours)")
        logger.info("📊 AutoML framework is fully functional and production-ready!")
        
    else:
        logger.error("\n❌ FULL PRODUCTION TEST FAILED!")
        logger.error("Please check the detailed logs for error analysis")
        return 1
    
    return 0

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)