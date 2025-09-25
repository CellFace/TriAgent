#!/usr/bin/env python3
"""
Simple test script to debug data preprocessing step by step
"""

import os
import sys
import logging
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_data_preprocessing_step_by_step():
    """Test data preprocessing step by step to identify the issue"""
    try:
        from config import EnhancedAutoMLConfig
        from data.data import EnhancedDataPreprocessor
        
        # Create config
        config = EnhancedAutoMLConfig(output_dir='/tmp/test_simple', time_budget_secs=60, max_models=3)
        
        # Create preprocessor
        preprocessor = EnhancedDataPreprocessor(config)
        
        # Test data path
        data_path = '/tmp/automl_test_1755860517/filtered_test_data.csv'
        
        logger.info("🔧 Testing data preprocessing step by step...")
        
        # Step 1: Load data
        logger.info("Step 1: Loading data...")
        df = preprocessor.data_loader.load_data(data_path)
        logger.info(f"✅ Data loaded: {df.shape}")
        
        # Step 2: Assess quality
        logger.info("Step 2: Assessing data quality...")
        preprocessor._assess_data_quality(df, 'infection_type')
        logger.info("✅ Quality assessment completed")
        
        # Step 3: Advanced preprocessing
        logger.info("Step 3: Advanced preprocessing...")
        df_processed = preprocessor._advanced_data_preprocessing(df, 'infection_type')
        logger.info(f"✅ Preprocessing completed: {df_processed.shape}")
        
        # Check what features were created
        original_cols = set(df.columns)
        processed_cols = set(df_processed.columns)
        new_cols = processed_cols - original_cols
        logger.info(f"New columns created: {len(new_cols)}")
        logger.info(f"New columns: {list(new_cols)[:5]}...")  # Show first 5
        
        # Step 4: Categorical encoding
        logger.info("Step 4: Categorical encoding...")
        df_encoded = preprocessor._encode_categorical_features(df_processed, 'infection_type')
        logger.info(f"✅ Encoding completed: {df_encoded.shape}")
        
        # Step 5: Prepare features and target
        logger.info("Step 5: Preparing features and target...")
        feature_columns, target_column = preprocessor._prepare_features_and_target(df_encoded, 'infection_type')
        logger.info(f"✅ Features prepared: {len(feature_columns)} features")
        logger.info(f"Target: {target_column}")
        
        # Check if engineered features are in feature_columns
        engineered_features = [col for col in feature_columns if col in new_cols]
        logger.info(f"Engineered features in feature_columns: {len(engineered_features)}")
        
        # Step 6: Data split
        logger.info("Step 6: Data splitting...")
        train_df, val_df, test_df = preprocessor._split_data_three_way(df_encoded, 'infection_type')
        logger.info(f"✅ Split completed: Train={train_df.shape}, Val={val_df.shape}, Test={test_df.shape}")
        
        # Check if engineered features exist in split dataframes
        missing_in_train = [col for col in feature_columns if col not in train_df.columns]
        missing_in_val = [col for col in feature_columns if col not in val_df.columns]
        missing_in_test = [col for col in feature_columns if col not in test_df.columns]
        
        logger.info(f"Missing features in train: {len(missing_in_train)}")
        logger.info(f"Missing features in val: {len(missing_in_val)}")
        logger.info(f"Missing features in test: {len(missing_in_test)}")
        
        if missing_in_train:
            logger.warning(f"First 5 missing features in train: {missing_in_train[:5]}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_data_preprocessing_step_by_step()
    if success:
        logger.info("✅ Step-by-step test completed successfully")
    else:
        logger.error("❌ Step-by-step test failed") 