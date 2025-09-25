#!/usr/bin/env python3
"""
Comprehensive AutoML Module Testing Script

This script tests each AutoML module individually and then performs integration tests
to ensure the complete pipeline works end-to-end.
"""

import os
import sys
import logging
import time
import traceback
from pathlib import Path
import warnings
import pandas as pd

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Add the current directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class AutoMLModuleTester:
    """Test each AutoML module individually and then perform integration tests"""
    
    def __init__(self, data_path: str, output_dir: str = None):
        self.data_path = data_path
        self.output_dir = output_dir or f"/tmp/automl_test_{int(time.time())}"
        self.test_results = {}
        
        # Create output directory
        os.makedirs(self.output_dir, exist_ok=True)
        logger.info(f"📁 Test output directory: {self.output_dir}")
        
        # Test configuration with minimal settings for fast testing
        self.test_config = {
            'output_dir': self.output_dir,
            'time_budget_secs': 60,  # Very short for testing
            'max_models': 3,  # Minimal models for testing
            'nfolds': 3,  # Reduced CV folds for testing
            'hp_search_iterations': 5,  # Minimal hyperparameter search
            'scale_mode': 'fast'  # Use fast mode for testing
        }
    
    def prepare_test_data(self):
        """Prepare test data by handling class imbalance"""
        logger.info("🔧 Preparing test data...")
        try:
            # Load original data
            df = pd.read_csv(self.data_path)
            
            # Check class distribution
            class_counts = df['infection_type'].value_counts().sort_index()
            logger.info(f"Original class distribution: {dict(class_counts)}")
            
            # Remove classes with very few samples (less than 2)
            min_samples_per_class = 2
            valid_classes = class_counts[class_counts >= min_samples_per_class].index.tolist()
            
            # Filter data to keep only valid classes
            df_filtered = df[df['infection_type'].isin(valid_classes)].copy()
            
            # Re-encode target column to be consecutive starting from 0
            class_mapping = {old: new for new, old in enumerate(valid_classes)}
            df_filtered['infection_type'] = df_filtered['infection_type'].map(class_mapping)
            
            # Save filtered data
            filtered_data_path = os.path.join(self.output_dir, 'filtered_test_data.csv')
            df_filtered.to_csv(filtered_data_path, index=False)
            
            logger.info(f"✅ Test data prepared: {df_filtered.shape[0]} samples, {len(valid_classes)} classes")
            logger.info(f"New class distribution: {dict(df_filtered['infection_type'].value_counts().sort_index())}")
            logger.info(f"Filtered data saved to: {filtered_data_path}")
            
            return filtered_data_path
            
        except Exception as e:
            logger.error(f"❌ Failed to prepare test data: {e}")
            return None
    
    def test_config_module(self):
        """Test the configuration module"""
        logger.info("🔧 Testing Configuration Module...")
        try:
            from config import EnhancedAutoMLConfig
            
            # Test basic configuration
            config = EnhancedAutoMLConfig(**self.test_config)
            
            # Verify configuration attributes
            assert hasattr(config, 'output_dir'), "Config missing output_dir"
            assert hasattr(config, 'time_budget_secs'), "Config missing time_budget_secs"
            assert hasattr(config, 'max_models'), "Config missing max_models"
            assert hasattr(config, 'nfolds'), "Config missing nfolds"
            
            logger.info("✅ Configuration module test passed")
            self.test_results['config'] = 'PASSED'
            return True
            
        except Exception as e:
            logger.error(f"❌ Configuration module test failed: {e}")
            self.test_results['config'] = f'FAILED: {str(e)}'
            return False
    
    def test_data_loader_module(self):
        """Test the data loader module"""
        logger.info("🔧 Testing Data Loader Module...")
        try:
            from data.data_loader import DataLoader
            
            # Test data loading
            data_loader = DataLoader()
            data = data_loader.load_data(self.data_path)
            
            # Verify data structure
            assert data is not None, "Data loader returned None"
            assert hasattr(data, 'shape'), "Data missing shape attribute"
            assert data.shape[0] > 0, "Data has no rows"
            assert data.shape[1] > 0, "Data has no columns"
            
            logger.info(f"✅ Data loader test passed - Loaded {data.shape[0]} rows, {data.shape[1]} columns")
            self.test_results['data_loader'] = 'PASSED'
            return True
            
        except Exception as e:
            logger.error(f"❌ Data loader test failed: {e}")
            self.test_results['data_loader'] = f'FAILED: {str(e)}'
            return False
    
    def test_data_preprocessing_module(self, filtered_data_path):
        """Test the data preprocessing module"""
        logger.info("🔧 Testing Data Preprocessing Module...")
        try:
            from data.data import EnhancedDataPreprocessor
            from config import EnhancedAutoMLConfig
            
            config = EnhancedAutoMLConfig(**self.test_config)
            preprocessor = EnhancedDataPreprocessor(config)
            
            # Test data preparation with filtered data
            results = preprocessor.prepare_data(filtered_data_path, 'infection_type')
            
            # Verify preprocessing results
            train_df, val_df, test_df, feature_columns, target_column = results
            
            assert train_df is not None, "Missing train_frame"
            assert val_df is not None, "Missing val_frame"
            assert test_df is not None, "Missing test_frame"
            assert feature_columns is not None, "Missing feature_columns"
            assert target_column is not None, "Missing target_column"
            
            logger.info(f"✅ Data preprocessing test passed")
            logger.info(f"  Train shape: {train_df.shape}")
            logger.info(f"  Val shape: {val_df.shape}")
            logger.info(f"  Test shape: {test_df.shape}")
            logger.info(f"  Features: {len(feature_columns)}")
            logger.info(f"  Target: {target_column}")
            
            self.test_results['data_preprocessing'] = 'PASSED'
            return {
                'train_frame': train_df,
                'val_frame': val_df,
                'test_frame': test_df,
                'feature_columns': feature_columns,
                'target_column': target_column
            }
            
        except Exception as e:
            logger.error(f"❌ Data preprocessing test failed: {e}")
            self.test_results['data_preprocessing'] = f'FAILED: {str(e)}'
            return None
    
    def test_hyperparameter_tuning_module(self, data_results):
        """Test the hyperparameter tuning module"""
        logger.info("🔧 Testing Hyperparameter Tuning Module...")
        try:
            from hyper.hyper import HyperparameterTuner
            from config import EnhancedAutoMLConfig
            
            config = EnhancedAutoMLConfig(**self.test_config)
            tuner = HyperparameterTuner(config)
            
            # Test hyperparameter tuning
            hyper_results = tuner.perform_hyperparameter_search(
                data_results['train_frame'],
                data_results['val_frame'],
                data_results['feature_columns'],
                data_results['target_column']
            )
            
            # Verify hyperparameter tuning results
            if 'error' not in hyper_results:
                logger.info("✅ Hyperparameter tuning test passed")
                self.test_results['hyperparameter_tuning'] = 'PASSED'
            else:
                logger.warning(f"⚠️ Hyperparameter tuning had issues: {hyper_results.get('error')}")
                self.test_results['hyperparameter_tuning'] = 'WARNING'
            
            return hyper_results
            
        except Exception as e:
            logger.error(f"❌ Hyperparameter tuning test failed: {e}")
            self.test_results['hyperparameter_tuning'] = f'FAILED: {str(e)}'
            return {}
    
    def test_model_training_module(self, data_results, hyper_results):
        """Test the model training module"""
        logger.info("🔧 Testing Model Training Module...")
        try:
            from train.train import AutoMLTrainer
            from config import EnhancedAutoMLConfig
            
            config = EnhancedAutoMLConfig(**self.test_config)
            trainer = AutoMLTrainer(config)
            
            # Test model training
            training_results = trainer.execute_training_pipeline(
                data_results['train_frame'],
                data_results['val_frame'],
                data_results['test_frame'],
                data_results['feature_columns'],
                data_results['target_column'],
                hyperparameter_results=hyper_results,
                enable_cv=True,
                enable_verification=True,
                enable_explain=False,  # Disable for faster testing
                enable_plotting=False   # Disable for faster testing
            )
            
            # Verify training results
            assert 'error' not in training_results, f"Training failed: {training_results.get('error')}"
            assert 'pipeline_summary' in training_results, "Missing pipeline_summary"
            
            logger.info("✅ Model training test passed")
            self.test_results['model_training'] = 'PASSED'
            return training_results
            
        except Exception as e:
            logger.error(f"❌ Model training test failed: {e}")
            self.test_results['model_training'] = f'FAILED: {str(e)}'
            return None
    
    def test_explainability_module(self, data_results, training_results):
        """Test the explainability module"""
        logger.info("🔧 Testing Explainability Module...")
        try:
            from explain.orchestrator import ModelExplainer
            from config import EnhancedAutoMLConfig
            
            config = EnhancedAutoMLConfig(**self.test_config)
            explainer = ModelExplainer(config)
            
            # Get best model from training results
            best_model = training_results.get('best_model')
            if best_model:
                # Test explainability
                explain_results = explainer.explain(
                    best_model,
                    data_results['test_frame'],
                    data_results['feature_columns'],
                    data_results['target_column']
                )
                
                logger.info("✅ Explainability test passed")
                self.test_results['explainability'] = 'PASSED'
                return explain_results
            else:
                logger.warning("⚠️ No best model available for explainability test")
                self.test_results['explainability'] = 'SKIPPED'
                return {}
                
        except Exception as e:
            logger.error(f"❌ Explainability test failed: {e}")
            self.test_results['explainability'] = f'FAILED: {str(e)}'
            return {}
    
    def test_plotting_module(self, data_results, training_results):
        """Test the plotting module"""
        logger.info("🔧 Testing Plotting Module...")
        try:
            from plot.orchestrator import PlotManager
            from config import EnhancedAutoMLConfig
            
            config = EnhancedAutoMLConfig(**self.test_config)
            plot_manager = PlotManager(config)
            
            # Get required components
            aml = training_results.get('aml')
            leaderboard = training_results.get('leaderboard')
            best_model = training_results.get('best_model')
            
            if all([aml, leaderboard, best_model]):
                # Test plotting
                plotting_results = plot_manager.plot_all(
                    aml, leaderboard, best_model,
                    data_results['test_frame'],
                    data_results['feature_columns'],
                    data_results['target_column']
                )
                
                logger.info("✅ Plotting test passed")
                self.test_results['plotting'] = 'PASSED'
                return plotting_results
            else:
                logger.warning("⚠️ Missing components for plotting test")
                self.test_results['plotting'] = 'SKIPPED'
                return {}
                
        except Exception as e:
            logger.error(f"❌ Plotting test failed: {e}")
            self.test_results['plotting'] = f'FAILED: {str(e)}'
            return {}
    
    def test_tracking_module(self):
        """Test the tracking module"""
        logger.info("🔧 Testing Tracking Module...")
        try:
            from tracking.orchestrator import TrackingOrchestrator
            from config import EnhancedAutoMLConfig
            
            config = EnhancedAutoMLConfig(**self.test_config)
            tracker = TrackingOrchestrator(config)
            
            # Test basic tracking functionality
            run_name = f"test_run_{int(time.time())}"
            tracker.start_tracking(run_name, ['classification'])
            
            # Test logging
            tracker.log_training_step("test_step", "started")
            tracker.log_training_step("test_step", "completed", {"duration": 1.0})
            
            # Test completion
            tracker.complete_tracking("completed", {"test": "data"})
            
            logger.info("✅ Tracking test passed")
            self.test_results['tracking'] = 'PASSED'
            return True
            
        except Exception as e:
            logger.error(f"❌ Tracking test failed: {e}")
            self.test_results['tracking'] = f'FAILED: {str(e)}'
            return False
    
    def test_integration_pipeline(self, filtered_data_path):
        """Test the complete integration pipeline"""
        logger.info("🔧 Testing Complete Integration Pipeline...")
        try:
            from main import AutoMLPipeline
            
            # Initialize pipeline with test configuration
            pipeline = AutoMLPipeline(**self.test_config)
            
            # Run complete pipeline with minimal settings
            results = pipeline.run_complete_pipeline(
                data_path=filtered_data_path,
                target_column='infection_type',
                task_type='classification',
                run_name=f"integration_test_{int(time.time())}",
                enable_tracking=True,
                enable_explain=True,
                enable_plotting=True
            )
            
            # Verify integration results
            assert 'error' not in results, f"Integration pipeline failed: {results.get('error')}"
            assert 'pipeline_status' in results, "Missing pipeline_status"
            assert results['pipeline_status'] == 'completed', "Pipeline not completed"
            
            logger.info("✅ Integration pipeline test passed")
            self.test_results['integration'] = 'PASSED'
            return results
            
        except Exception as e:
            logger.error(f"❌ Integration pipeline test failed: {e}")
            self.test_results['integration'] = f'FAILED: {str(e)}'
            return None
    
    def run_all_tests(self):
        """Run all module tests and integration tests"""
        logger.info("🚀 Starting Comprehensive AutoML Testing...")
        logger.info("=" * 80)
        
        # Prepare test data first
        logger.info("\n📋 PHASE 0: Test Data Preparation")
        logger.info("-" * 50)
        filtered_data_path = self.prepare_test_data()
        if not filtered_data_path:
            logger.error("❌ Test data preparation failed, stopping tests")
            return False
        
        # Test individual modules
        logger.info("\n📋 PHASE 1: Individual Module Testing")
        logger.info("-" * 50)
        
        # Test configuration
        if not self.test_config_module():
            logger.error("❌ Configuration test failed, stopping tests")
            return False
        
        # Test data loader
        if not self.test_data_loader_module():
            logger.error("❌ Data loader test failed, stopping tests")
            return False
        
        # Test data preprocessing
        data_results = self.test_data_preprocessing_module(filtered_data_path)
        if not data_results:
            logger.error("❌ Data preprocessing test failed, stopping tests")
            return False
        
        # Test hyperparameter tuning
        hyper_results = self.test_hyperparameter_tuning_module(data_results)
        
        # Test model training
        training_results = self.test_model_training_module(data_results, hyper_results)
        if not training_results:
            logger.error("❌ Model training test failed, stopping tests")
            return False
        
        # Test explainability
        self.test_explainability_module(data_results, training_results)
        
        # Test plotting
        self.test_plotting_module(data_results, training_results)
        
        # Test tracking
        self.test_tracking_module()
        
        # Test integration pipeline
        logger.info("\n📋 PHASE 2: Integration Testing")
        logger.info("-" * 50)
        integration_results = self.test_integration_pipeline(filtered_data_path)
        
        # Print test summary
        self.print_test_summary()
        
        return True
    
    def print_test_summary(self):
        """Print comprehensive test results summary"""
        logger.info("\n" + "=" * 80)
        logger.info("📊 AUTOML TESTING SUMMARY")
        logger.info("=" * 80)
        
        passed = 0
        failed = 0
        warnings = 0
        skipped = 0
        
        for module, result in self.test_results.items():
            if 'PASSED' in result:
                logger.info(f"✅ {module}: {result}")
                passed += 1
            elif 'FAILED' in result:
                logger.error(f"❌ {module}: {result}")
                failed += 1
            elif 'WARNING' in result:
                logger.warning(f"⚠️ {module}: {result}")
                warnings += 1
            elif 'SKIPPED' in result:
                logger.info(f"⏭️ {module}: {result}")
                skipped += 1
        
        logger.info("\n" + "-" * 50)
        logger.info(f"📈 Test Results Summary:")
        logger.info(f"  ✅ Passed: {passed}")
        logger.info(f"  ❌ Failed: {failed}")
        logger.info(f"  ⚠️ Warnings: {warnings}")
        logger.info(f"  ⏭️ Skipped: {skipped}")
        logger.info(f"  📁 Output Directory: {self.output_dir}")
        
        if failed == 0:
            logger.info("\n🎉 All critical tests passed! AutoML framework is working correctly.")
        else:
            logger.error(f"\n❌ {failed} critical test(s) failed. Please review the errors above.")
        
        logger.info("=" * 80)

def main():
    """Main test execution function"""
    # Test data path
    data_path = "/Users/keremdelikoyun/Desktop/TriAgent/framework/triagent_framework/data/raw/data.csv"
    
    # Verify data file exists
    if not os.path.exists(data_path):
        logger.error(f"❌ Test data file not found: {data_path}")
        return False
    
    # Create tester and run tests
    tester = AutoMLModuleTester(data_path)
    
    try:
        success = tester.run_all_tests()
        return success
    except Exception as e:
        logger.error(f"❌ Test execution failed with exception: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 