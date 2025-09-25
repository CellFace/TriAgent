#!/usr/bin/env python3
"""
Test to analyze the current status of the metrics plotter and identify any issues.
"""

import sys
import os
import logging

# Add the current directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from plot.metrics_plotter import MetricsPlotter
from config import EnhancedAutoMLConfig

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s:%(name)s:%(message)s')
logger = logging.getLogger(__name__)

def test_metrics_plotter():
    """Test the metrics plotter to identify any current issues"""
    logger.info("🔍 Testing metrics plotter to identify issues...")
    
    try:
        import h2o
        import pandas as pd
        import numpy as np
        
        # Initialize H2O
        try:
            h2o.init()
        except:
            logger.info("H2O already initialized")
        
        # Create test data
        np.random.seed(42)
        n_samples = 50
        
        # Test 1: Binary classification
        logger.info("\n1. Testing binary classification metrics plotting...")
        
        binary_data = pd.DataFrame({
            'feature1': np.random.randn(n_samples),
            'feature2': np.random.randn(n_samples),
            'feature3': np.random.randn(n_samples),
            'target': np.random.choice([0, 1], n_samples)
        })
        
        hf_binary = h2o.H2OFrame(binary_data)
        hf_binary['target'] = hf_binary['target'].asfactor()
        
        from h2o.estimators import H2OGradientBoostingEstimator
        binary_gbm = H2OGradientBoostingEstimator(
            ntrees=5, max_depth=2, min_rows=1, seed=42, distribution='bernoulli'
        )
        binary_gbm.train(x=['feature1', 'feature2', 'feature3'], y='target', training_frame=hf_binary)
        
        # Test 2: Multinomial classification
        logger.info("\n2. Testing multinomial classification metrics plotting...")
        
        multinomial_data = pd.DataFrame({
            'feature1': np.random.randn(n_samples),
            'feature2': np.random.randn(n_samples),
            'feature3': np.random.randn(n_samples),
            'target': np.random.choice(['A', 'B', 'C'], n_samples)
        })
        
        hf_multinomial = h2o.H2OFrame(multinomial_data)
        hf_multinomial['target'] = hf_multinomial['target'].asfactor()
        
        multinomial_gbm = H2OGradientBoostingEstimator(
            ntrees=5, max_depth=2, min_rows=1, seed=42
        )
        multinomial_gbm.train(x=['feature1', 'feature2', 'feature3'], y='target', training_frame=hf_multinomial)
        
        # Test 3: Regression
        logger.info("\n3. Testing regression metrics plotting...")
        
        regression_data = pd.DataFrame({
            'feature1': np.random.randn(n_samples),
            'feature2': np.random.randn(n_samples),
            'feature3': np.random.randn(n_samples),
            'target': np.random.randn(n_samples)
        })
        
        hf_regression = h2o.H2OFrame(regression_data)
        
        regression_gbm = H2OGradientBoostingEstimator(
            ntrees=5, max_depth=2, min_rows=1, seed=42, distribution='gaussian'
        )
        regression_gbm.train(x=['feature1', 'feature2', 'feature3'], y='target', training_frame=hf_regression)
        
        # Initialize metrics plotter
        config = EnhancedAutoMLConfig(base_output_dir="/tmp/test_metrics_plotter")
        plotter = MetricsPlotter(config)
        
        logger.info("\n" + "="*80)
        logger.info("TESTING METRICS PLOTTER - ISSUE ANALYSIS")
        logger.info("="*80)
        
        # Test binary classification plotting
        logger.info("\nTesting binary classification plotting...")
        try:
            binary_results = plotter.plot_classification(binary_gbm, hf_binary, 'target', 'binary')
            logger.info(f"✅ Binary classification plotting results: {binary_results}")
            
            if binary_results:
                logger.info("✅ Binary classification plots generated successfully")
                for plot_type, path in binary_results.items():
                    logger.info(f"   {plot_type}: {path}")
            else:
                logger.warning("⚠️ No binary classification plots were generated")
                
        except Exception as e:
            logger.error(f"❌ Binary classification plotting failed: {e}")
            import traceback
            traceback.print_exc()
        
        # Test multinomial classification plotting
        logger.info("\nTesting multinomial classification plotting...")
        try:
            multinomial_results = plotter.plot_classification(multinomial_gbm, hf_multinomial, 'target', 'multinomial')
            logger.info(f"✅ Multinomial classification plotting results: {multinomial_results}")
            
            if multinomial_results:
                logger.info("✅ Multinomial classification plots generated successfully")
                for plot_type, path in multinomial_results.items():
                    logger.info(f"   {plot_type}: {path}")
            else:
                logger.warning("⚠️ No multinomial classification plots were generated")
                
        except Exception as e:
            logger.error(f"❌ Multinomial classification plotting failed: {e}")
            import traceback
            traceback.print_exc()
        
        # Test regression plotting
        logger.info("\nTesting regression plotting...")
        try:
            regression_results = plotter.plot_regression(regression_gbm, hf_regression, 'target', 'regression')
            logger.info(f"✅ Regression plotting results: {regression_results}")
            
            if regression_results:
                logger.info("✅ Regression plots generated successfully")
                for plot_type, path in regression_results.items():
                    logger.info(f"   {plot_type}: {path}")
            else:
                logger.warning("⚠️ No regression plots were generated")
                
        except Exception as e:
            logger.error(f"❌ Regression plotting failed: {e}")
            import traceback
            traceback.print_exc()
        
        # Test individual components to identify specific issues
        logger.info("\n" + "="*60)
        logger.info("INDIVIDUAL COMPONENT TESTING")
        logger.info("="*60)
        
        # Test ROC curve generation
        logger.info("\nTesting ROC curve generation...")
        try:
            perf = binary_gbm.model_performance(hf_binary)
            roc_data = perf.roc()
            logger.info(f"✅ ROC data type: {type(roc_data)}")
            
            if hasattr(roc_data, 'as_data_frame'):
                roc_df = roc_data.as_data_frame(use_pandas=True)
                logger.info(f"✅ ROC DataFrame created: {type(roc_df)}")
                logger.info(f"   Columns: {list(roc_df.columns)}")
                logger.info(f"   Shape: {roc_df.shape}")
            else:
                logger.warning("⚠️ ROC data does not have as_data_frame method")
                
        except Exception as e:
            logger.error(f"❌ ROC testing failed: {e}")
        
        # Test PR curve generation
        logger.info("\nTesting PR curve generation...")
        try:
            perf = binary_gbm.model_performance(hf_binary)
            pr_data = perf.pr()
            logger.info(f"✅ PR data type: {type(pr_data)}")
            
            if hasattr(pr_data, 'as_data_frame'):
                pr_df = pr_data.as_data_frame(use_pandas=True)
                logger.info(f"✅ PR DataFrame created: {type(pr_df)}")
                logger.info(f"   Columns: {list(pr_df.columns)}")
                logger.info(f"   Shape: {pr_df.shape}")
            else:
                logger.warning("⚠️ PR data does not have as_data_frame method")
                
        except Exception as e:
            logger.error(f"❌ PR testing failed: {e}")
        
        # Test confusion matrix generation
        logger.info("\nTesting confusion matrix generation...")
        try:
            perf = binary_gbm.model_performance(hf_binary)
            cm_data = perf.confusion_matrix()
            logger.info(f"✅ Confusion matrix data type: {type(cm_data)}")
            
            if hasattr(cm_data, 'as_data_frame'):
                cm_df = cm_data.as_data_frame(use_pandas=True)
                logger.info(f"✅ Confusion matrix DataFrame created: {type(cm_df)}")
                logger.info(f"   Columns: {list(cm_df.columns)}")
                logger.info(f"   Shape: {cm_df.shape}")
                logger.info(f"   Data types: {cm_df.dtypes}")
            else:
                logger.warning("⚠️ Confusion matrix data does not have as_data_frame method")
                
        except Exception as e:
            logger.error(f"❌ Confusion matrix testing failed: {e}")
        
        logger.info("\n" + "="*80)
        logger.info("METRICS PLOTTER ANALYSIS COMPLETE")
        logger.info("="*80)
        
        return True
        
    except Exception as e:
        logger.exception(f"❌ Test failed with exception: {e}")
        return False

if __name__ == "__main__":
    success = test_metrics_plotter()
    print(f"\nFinal Test Result: {'✅ ANALYSIS COMPLETE' if success else '❌ ANALYSIS FAILED'}") 