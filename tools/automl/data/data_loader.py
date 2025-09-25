#!/usr/bin/env python3
"""
Data Loader Module for Enhanced AutoML

This module handles data loading, file format detection, and initial validation
for various data sources including CSV, Excel, Parquet, and JSON files.
"""

import os
import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

class DataLoader:
    """Handles data loading from various file formats with robust error handling"""
    
    def __init__(self):
        self.supported_formats = ['.csv', '.xlsx', '.xls', '.parquet', '.json', '.pkl', '.pickle']
        self.loading_errors = []
    
    def load_data(self, data_path: str, **kwargs) -> pd.DataFrame:
        """Load data from file with comprehensive error handling and validation"""
        try:
            # Validate file exists
            if not os.path.exists(data_path):
                raise FileNotFoundError(f"Data file not found: {data_path}")
            
            # Get file extension
            file_extension = Path(data_path).suffix.lower()
            
            if file_extension not in self.supported_formats:
                raise ValueError(f"Unsupported file format: {file_extension}. Supported: {self.supported_formats}")
            
            # Load data based on file extension
            df = self._load_by_format(data_path, file_extension, **kwargs)
            
            # Validate loaded data
            self._validate_loaded_data(df, data_path)
            
            logger.info(f"✅ Data loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")
            logger.info(f"📋 Columns: {list(df.columns)}")
            
            return df
            
        except Exception as e:
            logger.error(f"❌ Data loading failed: {e}")
            self.loading_errors.append(str(e))
            raise
    
    def _load_by_format(self, data_path: str, file_extension: str, **kwargs) -> pd.DataFrame:
        """Load data based on file format with robust error handling"""
        
        if file_extension == '.csv':
            return self._load_csv(data_path, **kwargs)
        elif file_extension in ['.xlsx', '.xls']:
            return self._load_excel(data_path, **kwargs)
        elif file_extension == '.parquet':
            return self._load_parquet(data_path, **kwargs)
        elif file_extension == '.json':
            return self._load_json(data_path, **kwargs)
        elif file_extension in ['.pkl', '.pickle']:
            return self._load_pickle(data_path, **kwargs)
        else:
            raise ValueError(f"Unsupported file format: {file_extension}")
    
    def _load_csv(self, data_path: str, **kwargs) -> pd.DataFrame:
        """Load CSV file with multiple fallback strategies"""
        try:
            # Try standard CSV reading first
            return pd.read_csv(data_path, **kwargs)
        except UnicodeDecodeError:
            # Try with different encodings
            for encoding in ['latin-1', 'utf-8', 'cp1252']:
                try:
                    logger.info(f"  Trying encoding: {encoding}")
                    return pd.read_csv(data_path, encoding=encoding, **kwargs)
                except UnicodeDecodeError:
                    continue
            # If all encodings fail, try with error handling
            return pd.read_csv(data_path, encoding='latin-1', errors='replace', **kwargs)
        except Exception as e:
            # Try with different separators
            for sep in [',', ';', '\t', '|']:
                try:
                    logger.info(f"  Trying separator: {sep}")
                    return pd.read_csv(data_path, sep=sep, **kwargs)
                except Exception:
                    continue
            # Final fallback with Python engine
            return pd.read_csv(data_path, sep=None, engine='python', **kwargs)
    
    def _load_excel(self, data_path: str, **kwargs) -> pd.DataFrame:
        """Load Excel file with sheet selection"""
        try:
            # Try to read first sheet
            return pd.read_excel(data_path, **kwargs)
        except Exception as e:
            # Try with different engines
            for engine in ['openpyxl', 'xlrd']:
                try:
                    logger.info(f"  Trying Excel engine: {engine}")
                    return pd.read_excel(data_path, engine=engine, **kwargs)
                except Exception:
                    continue
            raise e
    
    def _load_parquet(self, data_path: str, **kwargs) -> pd.DataFrame:
        """Load Parquet file"""
        try:
            return pd.read_parquet(data_path, **kwargs)
        except Exception as e:
            logger.error(f"Failed to load parquet file: {e}")
            raise
    
    def _load_json(self, data_path: str, **kwargs) -> pd.DataFrame:
        """Load JSON file with orientation detection"""
        try:
            # Try standard JSON loading
            return pd.read_json(data_path, **kwargs)
        except Exception as e:
            # Try with different orientations
            for orient in ['records', 'split', 'index', 'columns', 'values', 'table']:
                try:
                    logger.info(f"  Trying JSON orientation: {orient}")
                    return pd.read_json(data_path, orient=orient, **kwargs)
                except Exception:
                    continue
            raise e
    
    def _load_pickle(self, data_path: str, **kwargs) -> pd.DataFrame:
        """Load Pickle file"""
        try:
            return pd.read_pickle(data_path, **kwargs)
        except Exception as e:
            logger.error(f"Failed to load pickle file: {e}")
            raise
    
    def _validate_loaded_data(self, df: pd.DataFrame, data_path: str):
        """Validate loaded data meets basic requirements"""
        # Check if data is empty
        if df.empty:
            raise ValueError("Data file is empty")
        
        # Check minimum dimensions
        if df.shape[1] < 2:
            raise ValueError("Data must have at least 2 columns (features + target)")
        
        # Check for reasonable dataset size
        if df.shape[0] < 5:
            logger.warning(f"⚠️ Very small dataset: {df.shape[0]} rows. AutoML works best with larger datasets.")
        
        if df.shape[1] > 1000:
            logger.warning(f"⚠️ Very wide dataset: {df.shape[1]} columns. Consider feature selection for performance.")
        
        # Check for problematic column names
        long_columns = [col for col in df.columns if len(str(col)) > 50]
        if long_columns:
            logger.warning(f"⚠️ Long column names detected (>50 chars): {long_columns[:3]}. These may be truncated.")
        
        # Remove completely empty rows and columns
        initial_shape = df.shape
        df.dropna(how='all', inplace=True)
        df.dropna(axis=1, how='all', inplace=True)
        
        if df.shape != initial_shape:
            logger.info(f"  Removed empty rows/columns: {initial_shape} -> {df.shape}")
    
    def get_file_info(self, data_path: str) -> Dict[str, Any]:
        """Get comprehensive file information"""
        try:
            file_path = Path(data_path)
            file_stat = file_path.stat()
            
            info = {
                'file_path': str(data_path),
                'file_name': file_path.name,
                'file_extension': file_path.suffix.lower(),
                'file_size_mb': file_stat.st_size / (1024 * 1024),
                'last_modified': pd.Timestamp(file_stat.st_mtime, unit='s'),
                'exists': file_path.exists(),
                'is_file': file_path.is_file(),
                'is_readable': os.access(data_path, os.R_OK)
            }
            
            return info
            
        except Exception as e:
            logger.error(f"Failed to get file info: {e}")
            return {'error': str(e)}
    
    def validate_target_column(self, df: pd.DataFrame, target_column: str) -> bool:
        """Validate that target column exists and is valid"""
        try:
            # Check if target column exists
            if target_column not in df.columns:
                available_columns = list(df.columns)
                raise ValueError(f"Target column '{target_column}' not found. Available columns: {available_columns}")
            
            # Check target column characteristics
            target_series = df[target_column]
            
            # Check for missing values in target
            missing_count = target_series.isnull().sum()
            missing_pct = (missing_count / len(target_series)) * 100
            
            if missing_pct > 10:
                logger.warning(f"⚠️ Target column has {missing_pct:.1f}% missing values")
            
            # Check for constant target
            if target_series.nunique() <= 1:
                raise ValueError(f"Target column '{target_column}' has no variation (all values are the same)")
            
            logger.info(f"✅ Target column validation passed: {target_column}")
            return True
            
        except Exception as e:
            logger.error(f"❌ Target column validation failed: {e}")
            return False
    
    def get_data_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Get comprehensive data summary"""
        summary = {
            'shape': df.shape,
            'memory_usage_mb': df.memory_usage(deep=True).sum() / (1024 * 1024),
            'data_types': df.dtypes.to_dict(),
            'missing_values': df.isnull().sum().to_dict(),
            'missing_percentage': (df.isnull().sum() / len(df) * 100).to_dict(),
            'unique_counts': df.nunique().to_dict(),
            'numeric_columns': df.select_dtypes(include=[np.number]).columns.tolist(),
            'categorical_columns': df.select_dtypes(include=['object', 'category']).columns.tolist(),
            'datetime_columns': df.select_dtypes(include=['datetime64']).columns.tolist(),
            'boolean_columns': df.select_dtypes(include=['bool']).columns.tolist()
        }
        
        # Add descriptive statistics for numeric columns
        if summary['numeric_columns']:
            summary['numeric_stats'] = df[summary['numeric_columns']].describe().to_dict()
        
        # Add value counts for categorical columns (limited to avoid memory issues)
        if summary['categorical_columns']:
            summary['categorical_stats'] = {}
            for col in summary['categorical_columns']:
                value_counts = df[col].value_counts()
                if len(value_counts) <= 20:  # Only include if reasonable number of categories
                    summary['categorical_stats'][col] = value_counts.head(10).to_dict()
                else:
                    summary['categorical_stats'][col] = {
                        'unique_count': len(value_counts),
                        'top_5_values': value_counts.head(5).to_dict()
                    }
        
        return summary
    
    def get_loading_errors(self) -> list:
        """Get list of loading errors encountered"""
        return self.loading_errors.copy()
    
    def clear_loading_errors(self):
        """Clear loading errors list"""
        self.loading_errors.clear() 