#!/usr/bin/env python3
"""
Data Preprocessing Module for Enhanced AutoML

This module handles core data preprocessing operations including missing value handling,
outlier detection, feature engineering, and data type optimization for H2O compatibility.
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Tuple
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

class DataPreprocessor:
    """Core data preprocessing operations for machine learning"""
    
    def __init__(self):
        self.scalers = {}
        self.encoders = {}
        self.preprocessing_steps = []
        self.feature_engineering_info = {}
    
    def preprocess_data(self, df: pd.DataFrame, target_column: str) -> pd.DataFrame:
        """Main preprocessing pipeline"""
        logger.info(f"🔧 Starting data preprocessing pipeline...")
        
        df_processed = df.copy()
        
        # Step 1: Handle missing values
        df_processed = self._handle_missing_values(df_processed, target_column)
        
        # Step 2: Handle outliers
        df_processed = self._handle_outliers(df_processed, target_column)
        
        # Step 3: Feature engineering
        df_processed = self._perform_feature_engineering(df_processed, target_column)
        
        # Step 4: Data type optimization
        df_processed = self._optimize_data_types(df_processed)
        
        # Step 5: Final validation
        self._validate_preprocessed_data(df_processed, target_column)
        
        logger.info(f"✅ Data preprocessing completed successfully")
        return df_processed
    
    def _handle_missing_values(self, df: pd.DataFrame, target_column: str) -> pd.DataFrame:
        """Intelligent missing value handling"""
        logger.info(f"🔧 Handling missing values...")
        
        df_clean = df.copy()
        missing_summary = {}
        
        for col in df_clean.columns:
            if col == target_column:
                continue
                
            missing_count = df_clean[col].isnull().sum()
            if missing_count == 0:
                continue
            
            missing_pct = (missing_count / len(df_clean)) * 100
            missing_summary[col] = {'count': missing_count, 'percentage': missing_pct}
            
            logger.info(f"  Column '{col}': {missing_count} missing values ({missing_pct:.1f}%)")
            
            if df_clean[col].dtype in ['int64', 'float64']:
                # Numeric columns: use median for moderate missing, mean for low missing
                if missing_pct > 30:
                    # High missing: use median (more robust)
                    fill_value = df_clean[col].median()
                    logger.info(f"    Using median: {fill_value}")
                else:
                    # Low missing: use mean
                    fill_value = df_clean[col].mean()
                    logger.info(f"    Using mean: {fill_value}")
                
                df_clean[col] = df_clean[col].fillna(fill_value)
                
            elif df_clean[col].dtype == 'object':
                # Categorical columns: use mode
                mode_value = df_clean[col].mode()
                if len(mode_value) > 0:
                    fill_value = mode_value.iloc[0]
                    logger.info(f"    Using mode: {fill_value}")
                    df_clean[col] = df_clean[col].fillna(fill_value)
                else:
                    # If no mode, use 'Unknown'
                    df_clean[col] = df_clean[col].fillna('Unknown')
                    logger.info(f"    Using 'Unknown' as fallback")
            
            elif df_clean[col].dtype == 'bool':
                # Boolean columns: use False as default
                df_clean[col] = df_clean[col].fillna(False)
                logger.info(f"    Using False as default for boolean")
        
        # Handle target column missing values (remove rows)
        if df_clean[target_column].isnull().sum() > 0:
            initial_rows = len(df_clean)
            df_clean = df_clean.dropna(subset=[target_column])
            removed_rows = initial_rows - len(df_clean)
            logger.info(f"  Removed {removed_rows} rows with missing target values")
        
        # Handle infinite values in numeric columns
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if col != target_column:
                inf_count = np.isinf(df_clean[col]).sum()
                if inf_count > 0:
                    logger.warning(f"  ⚠️ Column '{col}' has {inf_count} infinite values, replacing with median")
                    col_median = df_clean[col].replace([np.inf, -np.inf], np.nan).median()
                    df_clean[col] = df_clean[col].replace([np.inf, -np.inf], col_median)
        
        # Store missing value summary
        self.preprocessing_steps.append({
            'step': 'missing_value_handling',
            'summary': missing_summary,
            'rows_removed': df.shape[0] - len(df_clean)
        })
        
        return df_clean
    
    def _handle_outliers(self, df: pd.DataFrame, target_column: str) -> pd.DataFrame:
        """Handle outliers using IQR method for numeric columns"""
        logger.info(f"🔧 Handling outliers...")
        
        df_clean = df.copy()
        outlier_summary = {}
        
        # Only handle outliers in numeric feature columns
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
        numeric_cols = [col for col in numeric_cols if col != target_column]
        
        total_outliers = 0
        
        for col in numeric_cols:
            Q1 = df_clean[col].quantile(0.25)
            Q3 = df_clean[col].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = (df_clean[col] < lower_bound) | (df_clean[col] > upper_bound)
            outlier_count = outliers.sum()
            
            if outlier_count > 0:
                # Cap outliers instead of removing them
                df_clean[col] = df_clean[col].clip(lower=lower_bound, upper=upper_bound)
                total_outliers += outlier_count
                
                outlier_summary[col] = {
                    'count': int(outlier_count),
                    'percentage': float((outlier_count / len(df_clean)) * 100),
                    'lower_bound': float(lower_bound),
                    'upper_bound': float(upper_bound)
                }
                
                logger.info(f"  Capped {outlier_count} outliers in column '{col}'")
        
        if total_outliers > 0:
            logger.info(f"  Total outliers handled: {total_outliers}")
        else:
            logger.info(f"  No outliers detected")
        
        # Store outlier handling summary
        self.preprocessing_steps.append({
            'step': 'outlier_handling',
            'summary': outlier_summary,
            'total_outliers': total_outliers
        })
        
        return df_clean
    
    def _perform_feature_engineering(self, df: pd.DataFrame, target_column: str) -> pd.DataFrame:
        """Basic feature engineering for improved model performance"""
        logger.info(f"🔧 Performing feature engineering...")
        
        df_engineered = df.copy()
        engineered_features = []
        
        # Only apply to numeric columns (excluding target)
        numeric_cols = df_engineered.select_dtypes(include=[np.number]).columns
        numeric_cols = [col for col in numeric_cols if col != target_column]
        
        if len(numeric_cols) == 0:
            logger.info(f"  No numeric features found for engineering")
            return df_engineered
        
        # Create interaction features for highly correlated pairs
        # Use numeric_cols intersection with existing columns to avoid stale names
        numeric_cols = [c for c in numeric_cols if c in df_engineered.columns]
        correlation_matrix = df_engineered[numeric_cols].corr() if len(numeric_cols) > 1 else None
        high_corr_pairs = []
        if correlation_matrix is not None:
            for i in range(len(numeric_cols)):
                for j in range(i+1, len(numeric_cols)):
                    col1, col2 = numeric_cols[i], numeric_cols[j]
                    try:
                        corr = float(abs(correlation_matrix.loc[col1, col2]))
                    except Exception:
                        continue
                    if corr > 0.7:  # High correlation threshold
                        high_corr_pairs.append((col1, col2, corr))
        
        # Create interaction features for highly correlated pairs
        for col1, col2, corr in high_corr_pairs[:5]:  # Limit to top 5 interactions
            interaction_name = f"{col1}_x_{col2}"
            df_engineered[interaction_name] = df_engineered[col1] * df_engineered[col2]
            engineered_features.append({
                'type': 'interaction',
                'name': interaction_name,
                'columns': [col1, col2],
                'correlation': corr
            })
            logger.info(f"  Created interaction feature: {interaction_name} (correlation: {corr:.3f})")
        
        # Create polynomial features for important numeric columns (limit to avoid explosion)
        important_cols = numeric_cols[:3]  # Top 3 numeric columns (after intersection)
        for col in important_cols:
            # Square term
            square_name = f"{col}_squared"
            df_engineered[square_name] = df_engineered[col] ** 2
            engineered_features.append({
                'type': 'polynomial',
                'name': square_name,
                'base_column': col,
                'power': 2
            })
            
            # Square root term (with safety check)
            sqrt_name = f"{col}_sqrt"
            safe_values = df_engineered[col].clip(lower=0)
            df_engineered[sqrt_name] = np.sqrt(safe_values)
            engineered_features.append({
                'type': 'polynomial',
                'name': sqrt_name,
                'base_column': col,
                'power': 0.5
            })
            
            logger.info(f"  Created polynomial features for: {col}")
        
        # Create ratio features for highly correlated numeric pairs
        for col1, col2, corr in high_corr_pairs[:3]:  # Limit to top 3 ratios
            if corr > 0.8:  # Very high correlation
                ratio_name = f"{col1}_div_{col2}"
                # Avoid division by zero
                df_engineered[ratio_name] = df_engineered[col1] / (df_engineered[col2] + 1e-8)
                engineered_features.append({
                    'type': 'ratio',
                    'name': ratio_name,
                    'numerator': col1,
                    'denominator': col2
                })
                logger.info(f"  Created ratio feature: {ratio_name}")
        
        # Store feature engineering information
        self.feature_engineering_info = {
            'total_features_created': len(engineered_features),
            'feature_types': engineered_features,
            'correlation_threshold': 0.7,
            'max_interactions': 5,
            'max_polynomial_features': 3
        }
        
        # Store preprocessing step
        self.preprocessing_steps.append({
            'step': 'feature_engineering',
            'summary': self.feature_engineering_info
        })
        
        logger.info(f"✅ Feature engineering completed: {len(engineered_features)} features created")
        return df_engineered
    
    def _optimize_data_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """Optimize data types for memory efficiency and H2O compatibility"""
        logger.info(f"🔧 Optimizing data types...")
        
        df_optimized = df.copy()
        optimization_summary = {}
        
        for col in df_optimized.columns:
            col_optimization = {'original_dtype': str(df_optimized[col].dtype), 'optimized': False}
            
            if df_optimized[col].dtype == 'object':
                # Convert object columns to category if they have reasonable cardinality
                unique_count = df_optimized[col].nunique()
                if unique_count <= 100:  # H2O handles categories well up to this limit
                    df_optimized[col] = df_optimized[col].astype('category')
                    col_optimization['optimized'] = True
                    col_optimization['new_dtype'] = 'category'
                    col_optimization['reason'] = 'low_cardinality_categorical'
                    logger.debug(f"  Converted '{col}' to category type")
            
            elif df_optimized[col].dtype == 'float64':
                # Check if we can use float32 for memory efficiency
                if df_optimized[col].notna().all():
                    # Check if precision loss is acceptable
                    float32_col = df_optimized[col].astype('float32')
                    precision_loss = np.abs(df_optimized[col] - float32_col).max()
                    if precision_loss < 1e-6:  # Very small precision loss
                        df_optimized[col] = float32_col
                        col_optimization['optimized'] = True
                        col_optimization['new_dtype'] = 'float32'
                        col_optimization['reason'] = 'memory_efficiency'
                        logger.debug(f"  Converted '{col}' to float32 for memory efficiency")
            
            elif df_optimized[col].dtype == 'int64':
                # Check if we can use smaller integer types
                col_min, col_max = df_optimized[col].min(), df_optimized[col].max()
                
                if col_min >= 0:  # Unsigned integers
                    if col_max <= 255:
                        df_optimized[col] = df_optimized[col].astype('uint8')
                        col_optimization['optimized'] = True
                        col_optimization['new_dtype'] = 'uint8'
                        col_optimization['reason'] = 'memory_efficiency'
                        logger.debug(f"  Converted '{col}' to uint8")
                    elif col_max <= 65535:
                        df_optimized[col] = df_optimized[col].astype('uint16')
                        col_optimization['optimized'] = True
                        col_optimization['new_dtype'] = 'uint16'
                        col_optimization['reason'] = 'memory_efficiency'
                        logger.debug(f"  Converted '{col}' to uint16")
                else:  # Signed integers
                    if col_min >= -128 and col_max <= 127:
                        df_optimized[col] = df_optimized[col].astype('int8')
                        col_optimization['optimized'] = True
                        col_optimization['new_dtype'] = 'int8'
                        col_optimization['reason'] = 'memory_efficiency'
                        logger.debug(f"  Converted '{col}' to int8")
                    elif col_min >= -32768 and col_max <= 32767:
                        df_optimized[col] = df_optimized[col].astype('int16')
                        col_optimization['optimized'] = True
                        col_optimization['new_dtype'] = 'int16'
                        col_optimization['reason'] = 'memory_efficiency'
                        logger.debug(f"  Converted '{col}' to int16")
            
            elif df_optimized[col].dtype == 'bool':
                # Convert boolean to int for H2O compatibility
                df_optimized[col] = df_optimized[col].astype('int64')
                col_optimization['optimized'] = True
                col_optimization['new_dtype'] = 'int64'
                col_optimization['reason'] = 'h2o_compatibility'
                logger.debug(f"  Converted boolean column '{col}' to int for H2O compatibility")
            
            elif df_optimized[col].dtype == 'datetime64[ns]':
                # Extract datetime features for H2O
                df_optimized[f'{col}_year'] = df_optimized[col].dt.year
                df_optimized[f'{col}_month'] = df_optimized[col].dt.month
                df_optimized[f'{col}_day'] = df_optimized[col].dt.day
                df_optimized[f'{col}_dayofweek'] = df_optimized[col].dt.dayofweek
                
                # Drop original datetime column
                df_optimized = df_optimized.drop(columns=[col])
                
                col_optimization['optimized'] = True
                col_optimization['new_dtype'] = 'extracted_features'
                col_optimization['reason'] = 'h2o_compatibility'
                col_optimization['extracted_features'] = [f'{col}_year', f'{col}_month', f'{col}_day', f'{col}_dayofweek']
                logger.info(f"  Extracted datetime features from '{col}'")
            
            optimization_summary[col] = col_optimization
        
        # Store optimization summary
        self.preprocessing_steps.append({
            'step': 'data_type_optimization',
            'summary': optimization_summary
        })
        
        logger.info(f"✅ Data type optimization completed")
        return df_optimized
    
    def _validate_preprocessed_data(self, df: pd.DataFrame, target_column: str):
        """Validate preprocessed data before proceeding"""
        logger.info(f"🔍 Validating preprocessed data...")
        
        validation_issues = []
        
        # Check for remaining missing values
        missing_summary = df.isnull().sum()
        if missing_summary.sum() > 0:
            validation_issues.append(f"Dataset still has {missing_summary.sum()} missing values")
        
        # Check for infinite values
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        inf_counts = {}
        for col in numeric_cols:
            if col != target_column:
                inf_count = np.isinf(df[col]).sum()
                if inf_count > 0:
                    inf_counts[col] = inf_count
        
        if inf_counts:
            validation_issues.append(f"Infinite values detected: {inf_counts}")
        
        # Check for constant columns (except target)
        constant_cols = []
        for col in df.columns:
            if col != target_column and df[col].nunique() <= 1:
                constant_cols.append(col)
        
        if constant_cols:
            validation_issues.append(f"Constant columns detected: {constant_cols}")
        
        # Log validation results
        if validation_issues:
            logger.warning(f"⚠️ Preprocessing validation issues detected:")
            for issue in validation_issues:
                logger.warning(f"  - {issue}")
        else:
            logger.info(f"✅ Preprocessing validation passed - no issues detected")
        
        # Store validation results
        self.preprocessing_steps.append({
            'step': 'validation',
            'issues': validation_issues,
            'passed': len(validation_issues) == 0
        })
    
    def get_preprocessing_summary(self) -> Dict[str, Any]:
        """Get comprehensive preprocessing summary"""
        return {
            'preprocessing_steps': self.preprocessing_steps,
            'feature_engineering_info': self.feature_engineering_info,
            'total_steps': len(self.preprocessing_steps),
            'has_issues': any(step.get('issues', []) for step in self.preprocessing_steps if step.get('step') == 'validation')
        }
    
    def get_memory_usage(self, df: pd.DataFrame) -> Dict[str, float]:
        """Get memory usage information"""
        memory_usage = df.memory_usage(deep=True)
        
        return {
            'total_memory_mb': memory_usage.sum() / (1024 * 1024),
            'per_column_memory_mb': (memory_usage / (1024 * 1024)).to_dict(),
            'memory_efficiency': memory_usage.sum() / (df.shape[0] * df.shape[1])
        }
    
    def get_feature_counts(self, df: pd.DataFrame) -> Dict[str, int]:
        """Get feature type counts"""
        return {
            'total_features': len(df.columns),
            'numeric_features': len(df.select_dtypes(include=[np.number]).columns),
            'categorical_features': len(df.select_dtypes(include=['object', 'category']).columns),
            'boolean_features': len(df.select_dtypes(include=['bool']).columns),
            'datetime_features': len(df.select_dtypes(include=['datetime64']).columns)
        } 