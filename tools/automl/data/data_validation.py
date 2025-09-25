#!/usr/bin/env python3
"""
Data Validation Module for Enhanced AutoML

This module handles H2O compatibility validation, final data validation,
data splitting with stratification, and data preparation for H2O conversion.
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Tuple, Optional
from pathlib import Path
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

class DataValidator:
    """Handles data validation, H2O compatibility, and data splitting"""
    
    def __init__(self):
        self.validation_results = {}
        self.h2o_compatibility_issues = []
        self.data_split_info = {}
    
    def validate_h2o_compatibility(self, df: pd.DataFrame, target_column: str) -> bool:
        """Validate that data is compatible with H2O AutoML requirements"""
        logger.info(f"🔍 Validating H2O compatibility...")
        
        issues = []
        
        # Check for H2O-specific requirements
        if df.shape[0] < 5:
            issues.append("Dataset too small for H2O AutoML (minimum 5 rows)")
        
        if df.shape[1] < 2:
            issues.append("Dataset must have at least 2 columns")
        
        # Check for problematic column names
        for col in df.columns:
            if col.startswith('_'):
                issues.append(f"Column '{col}' starts with underscore (H2O limitation)")
            if ' ' in str(col):
                issues.append(f"Column '{col}' contains spaces (H2O limitation)")
            if len(str(col)) > 100:
                issues.append(f"Column '{col}' name too long (H2O limitation)")
        
        # Check for problematic data types
        for col in df.columns:
            if col != target_column:
                if df[col].dtype == 'object':
                    # Check for mixed types in object columns
                    unique_types = df[col].apply(type).nunique()
                    if unique_types > 1:
                        issues.append(f"Column '{col}' has mixed data types (H2O limitation)")
                
                # Check for extremely high cardinality
                if df[col].dtype in ['object', 'category']:
                    unique_count = df[col].nunique()
                    if unique_count > 1000:
                        issues.append(f"Column '{col}' has extremely high cardinality ({unique_count})")
        
        # Check target column
        target_series = df[target_column]
        if target_series.dtype == 'object':
            unique_targets = target_series.nunique()
            if unique_targets > 100:
                issues.append(f"Target column has too many unique values ({unique_targets}) for classification")
        
        # Store issues
        self.h2o_compatibility_issues = issues
        
        # Report issues
        if issues:
            logger.warning(f"⚠️ H2O compatibility issues detected:")
            for issue in issues:
                logger.warning(f"    - {issue}")
            return False
        else:
            logger.info(f"✅ H2O compatibility validation passed")
            return True
    
    def validate_preprocessed_data(self, df: pd.DataFrame, target_column: str) -> Dict[str, Any]:
        """Validate preprocessed data before H2O conversion"""
        logger.info(f"🔍 Validating preprocessed data...")
        
        validation_results = {
            'passed': True,
            'warnings': [],
            'errors': [],
            'data_summary': {}
        }
        
        # Check for remaining missing values
        missing_summary = df.isnull().sum()
        if missing_summary.sum() > 0:
            validation_results['warnings'].append(f"Dataset still has {missing_summary.sum()} missing values")
            validation_results['passed'] = False
        
        # Check for infinite values
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        inf_counts = {}
        for col in numeric_cols:
            if col != target_column:
                inf_count = np.isinf(df[col]).sum()
                if inf_count > 0:
                    inf_counts[col] = inf_count
        
        if inf_counts:
            validation_results['errors'].append(f"Infinite values detected: {inf_counts}")
            validation_results['passed'] = False
        
        # Check data types
        data_types = df.dtypes.to_dict()
        validation_results['data_summary']['data_types'] = data_types
        
        # Check for constant columns (except target)
        constant_cols = []
        for col in df.columns:
            if col != target_column and df[col].nunique() <= 1:
                constant_cols.append(col)
        
        if constant_cols:
            validation_results['warnings'].append(f"Constant columns detected: {constant_cols}")
        
        # Check target column characteristics
        target_series = df[target_column]
        target_info = {
            'dtype': str(target_series.dtype),
            'unique_count': target_series.nunique(),
            'missing_count': target_series.isnull().sum()
        }
        validation_results['data_summary']['target_info'] = target_info
        
        # Log validation results
        if validation_results['passed']:
            logger.info(f"✅ Preprocessed data validation passed")
        else:
            logger.warning(f"⚠️ Preprocessed data validation issues detected")
        
        if validation_results['warnings']:
            for warning in validation_results['warnings']:
                logger.warning(f"  ⚠️ {warning}")
        
        if validation_results['errors']:
            for error in validation_results['errors']:
                logger.error(f"  ❌ {error}")
        
        # Store validation results
        self.validation_results = validation_results
        
        return validation_results
    
    def split_data_three_way(self, df: pd.DataFrame, target_column: str, 
                            train_size: float = 0.7, val_size: float = 0.15, 
                            test_size: float = 0.15, seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split data into train/validation/test sets with proper stratification"""
        logger.info(f"✂️ Performing 3-way data split...")
        
        from sklearn.model_selection import train_test_split
        
        # Calculate split sizes
        total_size = test_size + val_size + train_size
        if abs(total_size - 1.0) > 1e-6:
            logger.warning(f"⚠️ Split proportions don't sum to 1.0: {total_size:.3f}")
            # Normalize proportions
            test_size = test_size / total_size
            val_size = val_size / total_size
            train_size = train_size / total_size
            logger.info(f"  Normalized split: train={train_size:.3f}, val={val_size:.3f}, test={test_size:.3f}")
        
        # Determine if stratification is possible
        can_stratify = self._is_classification_task(df[target_column])
        
        if can_stratify:
            # Check if we can actually perform stratified splitting
            target_counts = df[target_column].value_counts()
            min_class_size = target_counts.min()
            
            if min_class_size < 2:
                logger.warning(f"⚠️ Cannot perform stratified split: class '{target_counts.idxmin()}' has only {min_class_size} member(s)")
                logger.info(f"  Falling back to random split for classification task")
                can_stratify = False
            else:
                logger.info(f"  Using stratified split (classification task)")
        else:
            logger.info(f"  Using random split (regression task)")
        
        # First split: separate test set
        train_val_df, test_df = train_test_split(
            df, 
            test_size=test_size, 
            random_state=seed,
            stratify=df[target_column] if can_stratify else None
        )
        
        # Second split: separate validation set from remaining data
        val_ratio = val_size / (train_size + val_size)
        train_df, val_df = train_test_split(
            train_val_df,
            test_size=val_ratio,
            random_state=seed,
            stratify=train_val_df[target_column] if can_stratify else None
        )
        
        # Validate split results
        total_original = len(df)
        total_split = len(train_df) + len(val_df) + len(test_df)
        
        if total_original != total_split:
            logger.warning(f"⚠️ Data split mismatch: original={total_original}, split={total_split}")
        
        # Log split statistics
        logger.info(f"✅ Data split completed:")
        logger.info(f"  Train: {len(train_df)} samples ({len(train_df)/total_original*100:.1f}%)")
        logger.info(f"  Validation: {len(val_df)} samples ({len(val_df)/total_original*100:.1f}%)")
        logger.info(f"  Test: {len(test_df)} samples ({len(test_df)/total_original*100:.1f}%)")
        
        # Validate target distribution in splits (for classification)
        if can_stratify:
            self._validate_stratification(train_df, val_df, test_df, target_column)
        else:
            # Log target distribution for non-stratified splits
            logger.info(f"  Target distribution in splits:")
            logger.info(f"    Train: {train_df[target_column].value_counts().to_dict()}")
            logger.info(f"    Validation: {val_df[target_column].value_counts().to_dict()}")
            logger.info(f"    Test: {test_df[target_column].value_counts().to_dict()}")
        
        # Store split information
        self.data_split_info = {
            'train_size': len(train_df),
            'val_size': len(val_df),
            'test_size': len(test_df),
            'total_size': total_original,
            'stratified': can_stratify,
            'split_ratios': {
                'train': train_size,
                'val': val_size,
                'test': test_size
            }
        }
        
        return train_df, val_df, test_df
    
    def _is_classification_task(self, target_series: pd.Series) -> bool:
        """Determine if this is a classification task"""
        unique_count = target_series.nunique()
        total_count = len(target_series)
        
        # Criterion 1: Ratio of unique values to total values
        ratio = unique_count / total_count
        
        # Criterion 2: Data type check
        is_object_type = target_series.dtype == 'object' or target_series.dtype == 'category'
        
        # Criterion 3: Check if values look like categories
        if target_series.dtype in ['int64', 'float64']:
            try:
                is_integer_like = all(float(x).is_integer() for x in target_series.dropna())
                reasonable_range = unique_count <= min(100, total_count * 0.5)
                
                if is_integer_like and reasonable_range:
                    is_likely_categorical = True
                else:
                    is_likely_categorical = False
            except:
                is_likely_categorical = False
        else:
            is_likely_categorical = is_object_type
        
        # Decision logic
        if is_likely_categorical:
            return True
        elif ratio < 0.1:  # Less than 10% unique values
            return True
        elif ratio < 0.2 and is_object_type:  # Less than 20% unique values and object type
            return True
        else:
            return False
    
    def _validate_stratification(self, train_df: pd.DataFrame, val_df: pd.DataFrame, 
                               test_df: pd.DataFrame, target_column: str):
        """Validate that stratification maintained target distribution"""
        logger.info(f"🔍 Validating stratification...")
        
        # Calculate target distribution in each split
        train_dist = train_df[target_column].value_counts(normalize=True).sort_index()
        val_dist = val_df[target_column].value_counts(normalize=True).sort_index()
        test_dist = test_df[target_column].value_counts(normalize=True).sort_index()
        
        # Calculate distribution differences
        train_val_diff = np.abs(train_dist - val_dist).mean()
        train_test_diff = np.abs(train_dist - test_dist).mean()
        val_test_diff = np.abs(val_dist - test_dist).mean()
        
        logger.info(f"  Stratification validation results:")
        logger.info(f"    Train-Val difference: {train_val_diff:.4f}")
        logger.info(f"    Train-Test difference: {train_test_diff:.4f}")
        logger.info(f"    Val-Test difference: {val_test_diff:.4f}")
        
        # Warn if distributions are too different
        threshold = 0.1  # 10% difference threshold
        if train_val_diff > threshold or train_test_diff > threshold or val_test_diff > threshold:
            logger.warning(f"⚠️ Significant distribution differences detected (>10%)")
        
        # Store stratification validation results
        self.data_split_info['stratification_validation'] = {
            'train_val_difference': float(train_val_diff),
            'train_test_difference': float(train_test_diff),
            'val_test_difference': float(val_test_diff),
            'threshold': threshold,
            'passed': max(train_val_diff, train_test_diff, val_test_diff) <= threshold
        }
    
    def prepare_data_for_h2o(self, df: pd.DataFrame, target_column: str) -> pd.DataFrame:
        """Prepare data specifically for H2O conversion"""
        logger.info(f"🔧 Preparing data for H2O conversion...")
        
        df_h2o = df.copy()
        
        # Ensure all column names are H2O-compatible
        df_h2o.columns = [self._make_h2o_column_name(col) for col in df_h2o.columns]
        
        # Ensure target column is properly formatted
        if df_h2o[target_column].dtype == 'object':
            # For classification, ensure target is string
            df_h2o[target_column] = df_h2o[target_column].astype(str)
            logger.info(f"  Target column '{target_column}' converted to string for H2O")
        
        # Ensure all categorical features are strings
        categorical_cols = df_h2o.select_dtypes(include=['object', 'category']).columns
        for col in categorical_cols:
            if col != target_column:
                df_h2o[col] = df_h2o[col].astype(str)
                logger.debug(f"  Categorical column '{col}' ensured as string")
        
        # Ensure all numeric features are float (H2O prefers float)
        numeric_cols = df_h2o.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if col != target_column:
                df_h2o[col] = df_h2o[col].astype(float)
                logger.debug(f"  Numeric column '{col}' converted to float")
        
        logger.info(f"✅ Data prepared for H2O conversion")
        return df_h2o
    
    def _make_h2o_column_name(self, col_name: str) -> str:
        """Make column name H2O-compatible"""
        # Remove or replace problematic characters
        h2o_name = str(col_name)
        
        # Replace spaces with underscores
        h2o_name = h2o_name.replace(' ', '_')
        
        # Remove special characters that might cause issues
        h2o_name = ''.join(c for c in h2o_name if c.isalnum() or c in '_-')
        
        # Ensure it doesn't start with a number
        if h2o_name and h2o_name[0].isdigit():
            h2o_name = 'col_' + h2o_name
        
        # Ensure reasonable length
        if len(h2o_name) > 50:
            h2o_name = h2o_name[:50]
        
        return h2o_name
    
    def ensure_h2o_data_types(self, df: pd.DataFrame, target_column: str, task_type: str = "auto") -> pd.DataFrame:
        """Ensure proper data types for H2O training.
        If task_type is provided (classification/regression), enforce target dtype accordingly.
        """
        logger.info(f"🔧 Ensuring proper H2O data types...")
        
        df_typed = df.copy()
        
        # Decide task by explicit request first, then heuristic
        is_classification = None
        if isinstance(task_type, str) and task_type.lower() in ("classification", "regression"):
            is_classification = (task_type.lower() == "classification")
        else:
            is_classification = self._is_classification_task(df_typed[target_column])

        # Handle target column data type based on task type
        if is_classification:
            # For classification, ensure target is categorical/factor type
            if df_typed[target_column].dtype in ['int64', 'float64']:
                # Convert numeric classification targets to categorical
                df_typed[target_column] = df_typed[target_column].astype('category')
                logger.info(f"  Converted target column '{target_column}' to categorical for classification")
            elif df_typed[target_column].dtype == 'object':
                # Ensure object types are properly encoded as categorical
                df_typed[target_column] = df_typed[target_column].astype('category')
                logger.info(f"  Ensured target column '{target_column}' is categorical")
        else:
            # For regression, ensure target is numeric
            if df_typed[target_column].dtype == 'object':
                try:
                    df_typed[target_column] = pd.to_numeric(df_typed[target_column], errors='coerce')
                    logger.info(f"  Converted target column '{target_column}' to numeric for regression")
                except Exception as e:
                    logger.warning(f"  Could not convert target column to numeric: {e}")
        
        # Handle predictor columns
        for col in df_typed.columns:
            if col == target_column:
                continue
                
            if df_typed[col].dtype == 'object':
                # Convert object columns to categorical for H2O
                df_typed[col] = df_typed[col].astype('category')
                logger.debug(f"  Converted predictor '{col}' to categorical")
            elif df_typed[col].dtype == 'bool':
                # Convert boolean to int for H2O compatibility
                df_typed[col] = df_typed[col].astype('int64')
                logger.debug(f"  Converted boolean '{col}' to int64")
            elif df_typed[col].dtype == 'datetime64[ns]':
                # Extract datetime features for H2O
                df_typed[f'{col}_year'] = df_typed[col].dt.year
                df_typed[f'{col}_month'] = df_typed[col].dt.month
                df_typed[f'{col}_day'] = df_typed[col].dt.day
                df_typed[f'{col}_dayofweek'] = df_typed[col].dt.dayofweek
                # Drop original datetime column
                df_typed = df_typed.drop(columns=[col])
                logger.info(f"  Extracted datetime features from '{col}'")
        
        logger.info(f"✅ H2O data type conversion completed")
        return df_typed
    
    def final_validation_and_summary(self, train_df: pd.DataFrame, val_df: pd.DataFrame, 
                                   test_df: pd.DataFrame, feature_columns: List[str], 
                                   target_column: str) -> Dict[str, Any]:
        """Final validation and summary of preprocessed data"""
        logger.info(f"🔍 Performing final validation...")
        
        # Validate data integrity
        issues = []
        
        # Check for missing values
        for df_name, df_data in [("train", train_df), ("validation", val_df), ("test", test_df)]:
            missing_counts = df_data[feature_columns + [target_column]].isnull().sum()
            if missing_counts.sum() > 0:
                issues.append(f"{df_name} set has missing values")
        
        # Check for infinite values
        for df_name, df_data in [("train", train_df), ("validation", val_df), ("test", test_df)]:
            numeric_cols = df_data[feature_columns].select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                inf_counts = np.isinf(df_data[numeric_cols]).sum().sum()
                if inf_counts > 0:
                    issues.append(f"{df_name} set has infinite values")
        
        # Check categorical feature consistency across splits only for categorical columns
        for col in feature_columns:
            if str(train_df[col].dtype) in ("category", "object"):
                train_unique = set(train_df[col].unique())
                val_unique = set(val_df[col].unique())
                test_unique = set(test_df[col].unique())

                val_unseen = val_unique - train_unique
                test_unseen = test_unique - train_unique

                if val_unseen:
                    issues.append(f"Validation set has unseen categories in '{col}': {val_unseen}")
                if test_unseen:
                    issues.append(f"Test set has unseen categories in '{col}': {test_unseen}")
        
        # Log issues if any
        if issues:
            logger.warning(f"⚠️ Final validation issues detected:")
            for issue in issues:
                logger.warning(f"    - {issue}")
        else:
            logger.info(f"✅ Final validation passed - no issues detected")
        
        # Create final summary
        final_summary = {
            'feature_columns': feature_columns,
            'target_column': target_column,
            'split_sizes': {
                'train': len(train_df),
                'validation': len(val_df),
                'test': len(test_df)
            },
            'data_types': {
                col: str(train_df[col].dtype) for col in feature_columns + [target_column]
            },
            'validation_issues': issues,
            'h2o_compatibility': len(self.h2o_compatibility_issues) == 0,
            'h2o_issues': self.h2o_compatibility_issues,
            'data_split_info': self.data_split_info,
            'validation_results': self.validation_results
        }
        
        logger.info(f"📋 Final validation summary created")
        return final_summary
    
    def get_validation_summary(self) -> Dict[str, Any]:
        """Get comprehensive validation summary"""
        return {
            'h2o_compatibility': {
                'passed': len(self.h2o_compatibility_issues) == 0,
                'issues': self.h2o_compatibility_issues
            },
            'data_validation': self.validation_results,
            'data_split': self.data_split_info
        }
    
    def get_h2o_compatibility_issues(self) -> List[str]:
        """Get list of H2O compatibility issues"""
        return self.h2o_compatibility_issues.copy()
    
    def get_data_split_info(self) -> Dict[str, Any]:
        """Get data split information"""
        return self.data_split_info.copy() 