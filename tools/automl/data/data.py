#!/usr/bin/env python3
"""
Main Data Module for Enhanced AutoML

This module orchestrates all data operations by combining specialized modules:
- Data loading and validation
- Data quality assessment
- Data preprocessing
- Categorical encoding
- Data validation and H2O compatibility
- Data splitting and preparation

It provides a unified interface for the complete data preprocessing pipeline.
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Tuple, Optional
from pathlib import Path
import json
from datetime import datetime
import warnings
import os

# Suppress warnings
warnings.filterwarnings('ignore')

# Import specialized modules
from .data_loader import DataLoader
from .data_quality import DataQualityAssessor
from .data_preprocessing import DataPreprocessor
from .data_encoding import DataEncoder
from .data_validation import DataValidator

logger = logging.getLogger(__name__)

class EnhancedDataPreprocessor:
    """Enhanced data preprocessing with comprehensive H2O integration and data validation"""
    
    def __init__(self, config):
        self.config = config
        self.data_loader = DataLoader()
        self.quality_assessor = DataQualityAssessor()
        self.preprocessor = DataPreprocessor()
        self.encoder = DataEncoder()
        self.validator = DataValidator()
        
        # Data state
        self.feature_columns = []
        self.target_column = None
        self.data_info = {}
        self.preprocessing_summary = {}
        self.quality_report = {}
        
    def prepare_data(self, data_path: str, target_column: str, task_type: str = "auto", excluded_features: List[str] = None) -> Tuple[Any, Any, Any, List[str], str]:
        """Prepare data with comprehensive preprocessing and 3-way split for H2O AutoML
        
        Args:
            data_path (str): Path to the data file
            target_column (str): Name of the target column
            task_type (str): Type of machine learning task (default: "auto")
        """
        logger.info(f"🚀 Starting comprehensive data preprocessing for H2O AutoML")
        logger.info(f"📁 Loading data from: {data_path}")
        logger.info(f"🎯 Task type: {task_type}")
        
        # Step 1: Load and validate data
        df = self._load_and_validate_data(data_path, target_column)
        
        # Step 1.1: Remove excluded features upstream
        if excluded_features:
            original_cols = len(df.columns)
            df = df.drop(columns=[col for col in excluded_features if col in df.columns], errors='ignore')
            removed_cols = original_cols - len(df.columns)
            if removed_cols > 0:
                logger.info(f"✂️ Removed {removed_cols} excluded features upstream: {[col for col in excluded_features if col in df.columns]}")
        
        # Step 2: Comprehensive data quality assessment
        self._assess_data_quality(df, target_column)
        
        # Step 3: Advanced data preprocessing
        df = self._advanced_data_preprocessing(df, target_column)
        
        # Step 4: Categorical encoding
        df = self._encode_categorical_features(df, target_column)
        
        # Step 5: Prepare features and target with validation
        feature_columns, target_column = self._prepare_features_and_target(df, target_column)
        
        # Step 6: 3-way data split with stratification
        train_df, val_df, test_df = self._split_data_three_way(df, target_column)

        # Step 6.1: Scale numeric features using train statistics only (z-score)
        try:
            train_df, val_df, test_df, scaling_info = self._scale_numeric_features(
                train_df, val_df, test_df, target_column
            )
            # Persist scaling summary
            self.preprocessing_summary['scaling'] = scaling_info
        except Exception as scale_e:
            logger.warning(f"⚠️ Skipping scaling due to error: {scale_e}")
        
        # Step 7: Validate preprocessed data
        validation_results = self._validate_preprocessed_data(df, target_column)
        if not validation_results['passed']:
            logger.error("❌ Critical data validation errors detected. Cannot proceed with training.")
            raise ValueError("Data validation failed. Please check the preprocessing steps.")
        
        # Step 8: H2O compatibility validation
        h2o_compatible = self._validate_h2o_compatibility(df, target_column)
        if not h2o_compatible:
            logger.warning("⚠️ H2O compatibility issues detected. Proceeding with caution.")
        
        # Step 9: Ensure proper H2O data types (respect declared task_type)
        train_df = self._ensure_h2o_data_types(train_df, target_column, task_type)
        val_df = self._ensure_h2o_data_types(val_df, target_column, task_type)
        test_df = self._ensure_h2o_data_types(test_df, target_column, task_type)
        
        # Step 10: Prepare data for H2O conversion
        train_df = self._prepare_data_for_h2o(train_df, target_column)
        val_df = self._prepare_data_for_h2o(val_df, target_column)
        test_df = self._prepare_data_for_h2o(test_df, target_column)
        
        # Step 10.5: Update feature columns to match H2O-converted column names
        feature_columns = self._update_feature_columns_for_h2o(train_df, feature_columns)
        
        # Step 11: Final validation and summary
        self._final_validation_and_summary(train_df, val_df, test_df, feature_columns, target_column)
        
        # Step 12: Generate and save comprehensive reports
        self._generate_and_save_reports()
        
        # Log final summary
        self._log_final_summary(train_df, val_df, test_df, feature_columns, target_column, h2o_compatible)
        
        return train_df, val_df, test_df, feature_columns, target_column

    def _scale_numeric_features(self, train_df: pd.DataFrame, val_df: pd.DataFrame, 
                                test_df: pd.DataFrame, target_column: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
        """Standardize numeric features using z-score based on train set statistics.

        - Compute mean/std on train only
        - Apply same transform to validation and test
        - Do not scale the target column
        - Avoid scaling boolean or categorical/object columns
        """
        logger.info("🔧 Applying standard scaling to numeric features (fit on train)")

        # Identify numeric feature columns (exclude target)
        numeric_cols: List[str] = []
        for col in train_df.columns:
            if col == target_column:
                continue
            try:
                if pd.api.types.is_numeric_dtype(train_df[col]) and not pd.api.types.is_bool_dtype(train_df[col]):
                    numeric_cols.append(col)
            except Exception:
                continue

        if not numeric_cols:
            logger.info("  No numeric features found for scaling")
            return train_df, val_df, test_df, {'enabled': False, 'reason': 'no_numeric_features'}

        # Compute train statistics
        train_means = train_df[numeric_cols].mean(axis=0)
        train_stds = train_df[numeric_cols].std(axis=0).replace(0.0, 1.0)

        # Apply transform
        train_df_scaled = train_df.copy()
        val_df_scaled = val_df.copy()
        test_df_scaled = test_df.copy()

        train_df_scaled[numeric_cols] = (train_df_scaled[numeric_cols] - train_means) / train_stds
        val_df_scaled[numeric_cols] = (val_df_scaled[numeric_cols] - train_means) / train_stds
        test_df_scaled[numeric_cols] = (test_df_scaled[numeric_cols] - train_means) / train_stds

        scaling_info: Dict[str, Any] = {
            'enabled': True,
            'method': 'zscore',
            'num_features_scaled': len(numeric_cols),
            'scaled_features_sample': numeric_cols[:10],
        }

        logger.info(f"✅ Scaled {len(numeric_cols)} numeric features using z-score")
        return train_df_scaled, val_df_scaled, test_df_scaled, scaling_info
    
    def _load_and_validate_data(self, data_path: str, target_column: str) -> pd.DataFrame:
        """Load data with comprehensive validation"""
        # Load data using specialized loader
        df = self.data_loader.load_data(data_path)
        
        # Validate target column
        if not self.data_loader.validate_target_column(df, target_column):
            raise ValueError(f"Target column '{target_column}' validation failed")
        
        # Get data summary
        data_summary = self.data_loader.get_data_summary(df)
        logger.info(f"📊 Data summary: {data_summary['shape'][0]} rows, {data_summary['shape'][1]} columns")
        
        return df
    
    def _assess_data_quality(self, df: pd.DataFrame, target_column: str):
        """Comprehensive data quality assessment"""
        logger.info(f"🔍 Assessing data quality...")
        
        # Use specialized quality assessor
        self.data_info = self.quality_assessor.assess_data_quality(df, target_column)
        
        # Check for critical issues
        if self.quality_assessor.has_critical_issues():
            logger.warning("⚠️ Critical data quality issues detected. Consider addressing these before training.")
        
        # Get quality summary
        quality_summary = self.quality_assessor.get_quality_summary()
        logger.info(f"📊 Quality score: {quality_summary['quality_score']:.1f}/100")
        
        # Store quality report
        self.quality_report = self.quality_assessor.get_quality_report()
    
    def _advanced_data_preprocessing(self, df: pd.DataFrame, target_column: str) -> pd.DataFrame:
        """Advanced data preprocessing with H2O best practices"""
        logger.info(f"🔧 Starting advanced data preprocessing...")
        
        # Use specialized preprocessor
        df_processed = self.preprocessor.preprocess_data(df, target_column)
        
        # Get preprocessing summary
        self.preprocessing_summary = self.preprocessor.get_preprocessing_summary()
        
        # Get memory usage information
        memory_info = self.preprocessor.get_memory_usage(df_processed)
        logger.info(f"💾 Memory usage: {memory_info['total_memory_mb']:.2f} MB")
        
        # Get feature counts
        feature_counts = self.preprocessor.get_feature_counts(df_processed)
        logger.info(f"🔧 Feature counts: {feature_counts}")
        
        return df_processed
    
    def _encode_categorical_features(self, df: pd.DataFrame, target_column: str) -> pd.DataFrame:
        """Encode categorical features using optimal strategies"""
        logger.info(f"🔧 Encoding categorical features...")
        
        # Use specialized encoder with auto strategy
        df_encoded = self.encoder.encode_categorical_features(df, target_column, strategy='auto')
        
        # Get encoding summary
        encoding_summary = self.encoder.encoding_info
        logger.info(f"🔧 Encoding completed: {encoding_summary.get('columns_encoded', 0)} features encoded")
        
        return df_encoded
    
    def _prepare_features_and_target(self, df: pd.DataFrame, target_column: str) -> Tuple[List[str], str]:
        """Prepare features and target with comprehensive validation"""
        logger.info(f"🎯 Preparing features and target...")
        
        # Validate target column
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in dataset")
        
        # Get feature columns (exclude target)
        feature_columns = [col for col in df.columns if col != target_column]
        
        if len(feature_columns) == 0:
            raise ValueError("No feature columns found after excluding target")
        
        # Validate target column characteristics
        target_series = df[target_column]
        
        # Check for constant target (no variation)
        if target_series.nunique() <= 1:
            raise ValueError(f"Target column '{target_column}' has no variation (all values are the same)")
        
        # Check for excessive missing values in target
        target_missing_pct = (target_series.isnull().sum() / len(target_series)) * 100
        if target_missing_pct > 10:
            logger.warning(f"⚠️ Target column has {target_missing_pct:.1f}% missing values")
        
        # Validate feature columns (build a new validated list; don't mutate while iterating)
        validated_features: List[str] = []
        for col in feature_columns:
            # Guard against accidental inclusion of target
            if col == target_column:
                logger.debug(f"Skipping target column '{col}' from feature validation list")
                continue

            # Check for constant features
            try:
                if df[col].nunique() <= 1:
                    logger.warning(f"⚠️ Feature '{col}' is constant and will be removed")
                    continue
            except Exception:
                # If column missing or invalid, skip it
                continue

            # Check for excessive missing values
            try:
                missing_pct = (df[col].isnull().sum() / len(df)) * 100
                if missing_pct > 80:
                    logger.warning(f"⚠️ Feature '{col}' has {missing_pct:.1f}% missing values and will be removed")
                    continue
            except Exception:
                continue

            validated_features.append(col)

        feature_columns = validated_features
        
        # Final validation
        if len(feature_columns) == 0:
            raise ValueError("No valid feature columns remaining after validation")
        
        # Store for later use
        self.feature_columns = feature_columns
        self.target_column = target_column
        
        logger.info(f"✅ Features and target prepared:")
        logger.info(f"  Features: {len(feature_columns)} columns")
        logger.info(f"  Target: {target_column}")
        logger.info(f"  Feature columns: {feature_columns}")
        
        return feature_columns, target_column
    
    def _split_data_three_way(self, df: pd.DataFrame, target_column: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split data into train/validation/test sets with proper stratification"""
        logger.info(f"✂️ Performing 3-way data split...")
        
        # Get split parameters from config
        split_params = self.config.get_data_split_params()
        
        # Use specialized validator for data splitting
        train_df, val_df, test_df = self.validator.split_data_three_way(
            df, target_column, 
            train_size=split_params['train_size'],
            val_size=split_params['val_size'],
            test_size=split_params['test_size'],
            seed=self.config.seed
        )
        
        return train_df, val_df, test_df
    
    def _validate_preprocessed_data(self, df: pd.DataFrame, target_column: str) -> Dict[str, Any]:
        """Validate preprocessed data before H2O conversion"""
        logger.info(f"🔍 Validating preprocessed data...")
        
        # Use specialized validator
        validation_results = self.validator.validate_preprocessed_data(df, target_column)
        
        return validation_results
    
    def _validate_h2o_compatibility(self, df: pd.DataFrame, target_column: str) -> bool:
        """Validate that data is compatible with H2O AutoML requirements"""
        logger.info(f"🔍 Validating H2O compatibility...")
        
        # Use specialized validator
        h2o_compatible = self.validator.validate_h2o_compatibility(df, target_column)
        
        return h2o_compatible
    
    def _ensure_h2o_data_types(self, df: pd.DataFrame, target_column: str, task_type: str) -> pd.DataFrame:
        """Ensure proper data types for H2O training, honoring explicit task type."""
        logger.info(f"🔧 Ensuring proper H2O data types...")
        
        # Use specialized validator
        df_typed = self.validator.ensure_h2o_data_types(df, target_column, task_type=task_type)
        
        return df_typed
    
    def _prepare_data_for_h2o(self, df: pd.DataFrame, target_column: str) -> pd.DataFrame:
        """Prepare data specifically for H2O conversion"""
        logger.info(f"🔧 Preparing data for H2O conversion...")
        
        # Use specialized validator
        df_h2o = self.validator.prepare_data_for_h2o(df, target_column)
        
        return df_h2o
    
    def _update_feature_columns_for_h2o(self, df: pd.DataFrame, feature_columns: List[str]) -> List[str]:
        """Update feature columns list to match H2O-converted column names.
        Uses the same sanitization function as applied to dataframe columns.
        """
        logger.info(f"🔧 Updating feature columns for H2O compatibility...")

        updated_feature_columns: List[str] = []
        df_cols_set = set(df.columns)
        for original_name in feature_columns:
            h2o_name = self.validator._make_h2o_column_name(original_name)
            if h2o_name in df_cols_set:
                updated_feature_columns.append(h2o_name)
            else:
                logger.warning(f"⚠️ Feature column '{original_name}' (sanitized: '{h2o_name}') not found in dataframe, skipping")

        logger.info(f"✅ Updated {len(updated_feature_columns)}/{len(feature_columns)} feature columns to H2O-compatible names")
        return updated_feature_columns
    
    def _convert_to_h2o_frame(self, df: pd.DataFrame) -> Any:
        """Convert pandas DataFrame to H2O frame"""
        try:
            import h2o
            logger.info(f"🔧 Converting pandas DataFrame to H2O frame...")
            
            # Convert to H2O frame
            h2o_frame = h2o.H2OFrame(df)
            
            logger.info(f"✅ Successfully converted to H2O frame: {h2o_frame.shape}")
            return h2o_frame
            
        except ImportError:
            logger.error("❌ H2O not available. Cannot convert to H2O frame.")
            raise ImportError("H2O is required for AutoML training. Please install h2o package.")
        except Exception as e:
            logger.error(f"❌ Failed to convert to H2O frame: {e}")
            raise
    
    def _final_validation_and_summary(self, train_df: Any, val_df: Any, test_df: Any, feature_columns: List[str], target_column: str):
        """Final validation and summary of preprocessed data"""
        logger.info(f"🔍 Performing final validation...")
        
        # Use specialized validator
        final_summary = self.validator.final_validation_and_summary(
            train_df, val_df, test_df, feature_columns, target_column
        )
        
        # Store final summary
        self.preprocessing_summary['final_validation'] = final_summary
    
    def _generate_and_save_reports(self):
        """Generate and save comprehensive preprocessing reports"""
        logger.info(f"📊 Generating comprehensive reports...")
        
        # Ensure output directory exists
        os.makedirs(self.config.output_dir, exist_ok=True)
        
        try:
            # Save data quality report
            quality_report_path = os.path.join(self.config.output_dir, 'data_quality_report.json')
            with open(quality_report_path, 'w') as f:
                json.dump(self.quality_report, f, indent=2, default=str)
            logger.info(f"✅ Data quality report saved: {quality_report_path}")
            
            # Save preprocessing summary
            preprocessing_summary_path = os.path.join(self.config.output_dir, 'preprocessing_summary.json')
            with open(preprocessing_summary_path, 'w') as f:
                json.dump(self.preprocessing_summary, f, indent=2, default=str)
            logger.info(f"✅ Preprocessing summary saved: {preprocessing_summary_path}")
            
            # Save data info
            data_info_path = os.path.join(self.config.output_dir, 'data_info.json')
            with open(data_info_path, 'w') as f:
                json.dump(self.data_info, f, indent=2, default=str)
            logger.info(f"✅ Data info saved: {data_info_path}")
            
        except Exception as e:
            logger.warning(f"⚠️ Failed to save some reports: {e}")
            # Continue execution even if report saving fails
    
    def _log_final_summary(self, train_df: Any, val_df: Any, test_df: Any, feature_columns: List[str], 
                          target_column: str, h2o_compatible: bool):
        """Log final preprocessing summary"""
        logger.info(f"✅ Data preprocessing completed successfully!")
        logger.info(f"📊 Final data split: {len(train_df)} train, {len(val_df)} validation, {len(test_df)} test")
        logger.info(f"🎯 Features: {len(feature_columns)}, Target: {target_column}")
        logger.info(f"🔧 H2O Compatibility: {'✅ PASSED' if h2o_compatible else '⚠️ ISSUES DETECTED'}")
        
        # Log data quality summary
        if self.quality_report:
            logger.info(f"📊 Data Quality Summary:")
            logger.info(f"  - Total features: {len(feature_columns)}")
            logger.info(f"  - Numeric features: {len(self.quality_report.get('feature_analysis', {}).get('numeric_features', []))}")
            logger.info(f"  - Categorical features: {len(self.quality_report.get('feature_analysis', {}).get('categorical_features', []))}")
            logger.info(f"  - Quality issues: {len(self.quality_report.get('data_quality_metrics', {}).get('quality_issues', []))}")
            
            recommendations = self.quality_report.get('recommendations', [])
            if recommendations:
                logger.info(f"  - Recommendations: {len(recommendations)}")
    
    def generate_data_quality_report(self) -> Dict[str, Any]:
        """Generate comprehensive data quality report for H2O AutoML"""
        logger.info(f"📊 Generating comprehensive data quality report...")
        
        if not self.quality_report:
            logger.warning("No quality report available. Run prepare_data() first.")
            return {}
        
        return self.quality_report
    
    def get_preprocessing_summary(self) -> Dict[str, Any]:
        """Get comprehensive preprocessing summary"""
        return self.preprocessing_summary
    
    def get_data_info(self) -> Dict[str, Any]:
        """Get data information and quality metrics"""
        return self.data_info
    
    def get_encoding_summary(self) -> Dict[str, Any]:
        """Get categorical encoding summary"""
        return self.encoder.get_encoding_summary()
    
    def get_validation_summary(self) -> Dict[str, Any]:
        """Get validation summary"""
        return self.validator.get_validation_summary()
    
    def get_feature_columns(self) -> List[str]:
        """Get list of feature columns"""
        return self.feature_columns.copy()
    
    def get_target_column(self) -> str:
        """Get target column name"""
        return self.target_column
    
    def transform_new_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform new data using fitted preprocessing pipeline"""
        logger.info(f"🔄 Transforming new data using fitted preprocessing pipeline...")
        
        if not self.feature_columns or not self.target_column:
            raise ValueError("Preprocessing pipeline not fitted. Run prepare_data() first.")
        
        # Apply preprocessing steps
        df_transformed = df.copy()
        
        # Apply missing value handling
        df_transformed = self.preprocessor._handle_missing_values(df_transformed, self.target_column)
        
        # Apply outlier handling
        df_transformed = self.preprocessor._handle_outliers(df_transformed, self.target_column)
        
        # Apply feature engineering
        df_transformed = self.preprocessor._perform_feature_engineering(df_transformed, self.target_column)
        
        # Apply data type optimization
        df_transformed = self.preprocessor._optimize_data_types(df_transformed)
        
        # Apply categorical encoding
        df_transformed = self.encoder.transform_new_data(df_transformed, self.target_column)
        
        # Ensure H2O data types
        df_transformed = self.validator.ensure_h2o_data_types(df_transformed, self.target_column)
        
        # Prepare for H2O
        df_transformed = self.validator.prepare_data_for_h2o(df_transformed, self.target_column)
        
        logger.info(f"✅ New data transformation completed")
        return df_transformed
    
    def save_preprocessing_pipeline(self, file_path: str = None):
        """Save the complete preprocessing pipeline"""
        if file_path is None:
            file_path = Path(self.config.output_dir) / "preprocessing_pipeline.pkl"
        
        try:
            import pickle
            
            pipeline_data = {
                'feature_columns': self.feature_columns,
                'target_column': self.target_column,
                'data_info': self.data_info,
                'preprocessing_summary': self.preprocessing_summary,
                'quality_report': self.quality_report
            }
            
            with open(file_path, 'wb') as f:
                pickle.dump(pipeline_data, f)
            
            logger.info(f"✅ Preprocessing pipeline saved to: {file_path}")
            
        except Exception as e:
            logger.error(f"❌ Failed to save preprocessing pipeline: {e}")
    
    def load_preprocessing_pipeline(self, file_path: str):
        """Load a saved preprocessing pipeline"""
        try:
            import pickle
            
            with open(file_path, 'rb') as f:
                pipeline_data = pickle.load(f)
            
            # Restore pipeline state
            self.feature_columns = pipeline_data.get('feature_columns', [])
            self.target_column = pipeline_data.get('target_column', '')
            self.data_info = pipeline_data.get('data_info', {})
            self.preprocessing_summary = pipeline_data.get('preprocessing_summary', {})
            self.quality_report = pipeline_data.get('quality_report', {})
            
            logger.info(f"✅ Preprocessing pipeline loaded from: {file_path}")
            
        except Exception as e:
            logger.error(f"❌ Failed to load preprocessing pipeline: {e}")
    
    def get_comprehensive_summary(self) -> Dict[str, Any]:
        """Get comprehensive summary of all data operations"""
        return {
            'data_info': self.data_info,
            'quality_report': self.quality_report,
            'preprocessing_summary': self.preprocessing_summary,
            'encoding_summary': self.encoder.get_encoding_summary(),
            'validation_summary': self.validator.get_validation_summary(),
            'feature_columns': self.feature_columns,
            'target_column': self.target_column,
            'generated_at': datetime.now().isoformat()
        } 