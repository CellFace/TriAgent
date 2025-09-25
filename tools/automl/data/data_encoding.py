#!/usr/bin/env python3
"""
Data Encoding Module for Enhanced AutoML

This module handles categorical encoding strategies including label encoding,
target encoding, frequency encoding, and other encoding methods for machine learning.
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Tuple, Optional
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

class DataEncoder:
    """Handles categorical encoding strategies for machine learning"""
    
    def __init__(self):
        self.encoders = {}
        self.encoding_info = {}
        self.target_means = {}
        self.frequency_maps = {}
    
    def encode_categorical_features(self, df: pd.DataFrame, target_column: str, 
                                 strategy: str = 'auto') -> pd.DataFrame:
        """Encode categorical features using specified strategy"""
        logger.info(f"🔧 Encoding categorical features using strategy: {strategy}")
        
        df_encoded = df.copy()
        encoding_summary = {}
        
        # Identify categorical columns
        categorical_cols = self._identify_categorical_columns(df, target_column)
        
        if not categorical_cols:
            logger.info(f"  No categorical features found for encoding")
            return df_encoded
        
        logger.info(f"  Found {len(categorical_cols)} categorical features: {categorical_cols}")
        
        # Encode each categorical column
        for col in categorical_cols:
            encoding_result = self._encode_single_column(df_encoded, col, target_column, strategy)
            encoding_summary[col] = encoding_result
            
            if encoding_result['success']:
                logger.info(f"  Successfully encoded '{col}' using {encoding_result['method']}")
            else:
                logger.warning(f"  Failed to encode '{col}': {encoding_result['error']}")
        
        # Store encoding information
        self.encoding_info = {
            'strategy_used': strategy,
            'columns_encoded': len([r for r in encoding_summary.values() if r['success']]),
            'encoding_summary': encoding_summary,
            'total_categorical_features': len(categorical_cols)
        }
        
        logger.info(f"✅ Categorical encoding completed: {self.encoding_info['columns_encoded']} features encoded")
        return df_encoded
    
    def _identify_categorical_columns(self, df: pd.DataFrame, target_column: str) -> List[str]:
        """Identify categorical columns for encoding"""
        categorical_cols = []
        
        for col in df.columns:
            if col == target_column:
                continue
                
            # Check if column is categorical
            if df[col].dtype in ['object', 'category', 'string']:
                categorical_cols.append(col)
            elif df[col].dtype in ['int64', 'float64']:
                # Check if numeric column might be categorical
                unique_count = df[col].nunique()
                total_count = len(df[col])
                
                # If unique values are less than 20% of total and reasonable count
                if unique_count <= min(50, total_count * 0.2):
                    categorical_cols.append(col)
        
        return categorical_cols
    
    def _encode_single_column(self, df: pd.DataFrame, col: str, target_column: str, 
                            strategy: str) -> Dict[str, Any]:
        """Encode a single categorical column"""
        try:
            unique_count = df[col].nunique()
            result = {
                'column': col,
                'unique_count': unique_count,
                'method': None,
                'success': False,
                'error': None
            }
            
            # Determine encoding method
            if strategy == 'auto':
                method = self._determine_optimal_encoding_method(df[col], df[target_column], unique_count)
            else:
                method = strategy
            
            # Apply encoding
            if method == 'label':
                df[col] = self._apply_label_encoding(df[col], col)
                result['method'] = 'label_encoding'
                result['success'] = True
                
            elif method == 'target':
                df[col] = self._apply_target_encoding(df[col], df[target_column], col)
                result['method'] = 'target_encoding'
                result['success'] = True
                
            elif method == 'frequency':
                df[col] = self._apply_frequency_encoding(df[col], col)
                result['method'] = 'frequency_encoding'
                result['success'] = True
                
            elif method == 'onehot':
                df = self._apply_onehot_encoding(df, col, target_column)
                result['method'] = 'onehot_encoding'
                result['success'] = True
                
            elif method == 'hash':
                df[col] = self._apply_hash_encoding(df[col], col)
                result['method'] = 'hash_encoding'
                result['success'] = True
                
            else:
                result['error'] = f"Unknown encoding method: {method}"
                return result
            
            return result
            
        except Exception as e:
            return {
                'column': col,
                'unique_count': df[col].nunique() if col in df.columns else 0,
                'method': None,
                'success': False,
                'error': str(e)
            }
    
    def _determine_optimal_encoding_method(self, series: pd.Series, target_series: pd.Series, 
                                         unique_count: int) -> str:
        """Determine optimal encoding method based on data characteristics"""
        
        # For very low cardinality (≤5), one-hot encoding is often best
        if unique_count <= 5:
            return 'onehot'
        
        # For low cardinality (≤20), label encoding is usually good
        elif unique_count <= 20:
            return 'label'
        
        # For medium cardinality (≤100), target encoding if classification
        elif unique_count <= 100:
            if self._is_classification_task(target_series):
                return 'target'
            else:
                return 'label'
        
        # For high cardinality (>100), frequency encoding
        else:
            return 'frequency'
    
    def _is_classification_task(self, target_series: pd.Series) -> bool:
        """Determine if this is a classification task"""
        unique_count = target_series.nunique()
        total_count = len(target_series)
        
        # Check if target looks like categorical
        if target_series.dtype in ['object', 'category', 'string']:
            return True
        
        # Check ratio of unique values
        if unique_count / total_count < 0.1:
            return True
        
        # Check if values are integers in reasonable range
        if target_series.dtype in ['int64', 'float64']:
            try:
                is_integer_like = all(float(x).is_integer() for x in target_series.dropna())
                if is_integer_like and unique_count <= 100:
                    return True
            except:
                pass
        
        return False
    
    def _apply_label_encoding(self, series: pd.Series, col: str) -> pd.Series:
        """Apply label encoding to categorical series"""
        try:
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder()
            encoded_series = le.fit_transform(series.astype(str))
            
            # Store encoder for later use
            self.encoders[col] = {
                'type': 'label_encoder',
                'encoder': le,
                'categories': le.classes_.tolist()
            }
            
            return pd.Series(encoded_series, index=series.index, name=col)
            
        except Exception as e:
            logger.warning(f"Label encoding failed for '{col}': {e}")
            # Fallback: simple integer mapping
            unique_values = series.unique()
            value_map = {val: idx for idx, val in enumerate(unique_values)}
            encoded_series = series.map(value_map)
            
            self.encoders[col] = {
                'type': 'simple_mapping',
                'value_map': value_map
            }
            
            return encoded_series
    
    def _apply_target_encoding(self, series: pd.Series, target_series: pd.Series, col: str) -> pd.Series:
        """Apply target encoding to categorical series"""
        try:
            # Calculate target means for each category
            target_means = target_series.groupby(series).mean()
            
            # Create encoded series
            encoded_series = series.map(target_means)
            
            # Fill any missing values with global mean
            global_mean = target_series.mean()
            encoded_series = encoded_series.fillna(global_mean)
            
            # Store target means for later use
            self.target_means[col] = {
                'category_means': target_means.to_dict(),
                'global_mean': global_mean
            }
            
            return encoded_series
            
        except Exception as e:
            logger.warning(f"Target encoding failed for '{col}': {e}")
            # Fallback to label encoding
            return self._apply_label_encoding(series, col)
    
    def _apply_frequency_encoding(self, series: pd.Series, col: str) -> pd.Series:
        """Apply frequency encoding to categorical series"""
        try:
            # Calculate frequency of each category
            value_counts = series.value_counts()
            
            # Create encoded series
            encoded_series = series.map(value_counts)
            
            # Normalize by total count
            encoded_series = encoded_series / len(series)
            
            # Store frequency map for later use
            self.frequency_maps[col] = value_counts.to_dict()
            
            return encoded_series
            
        except Exception as e:
            logger.warning(f"Frequency encoding failed for '{col}': {e}")
            # Fallback to label encoding
            return self._apply_label_encoding(series, col)
    
    def _apply_onehot_encoding(self, df: pd.DataFrame, col: str, target_column: str) -> pd.DataFrame:
        """Apply one-hot encoding to categorical series"""
        try:
            # Get unique values
            unique_values = df[col].unique()
            
            # Create one-hot encoded columns
            for value in unique_values:
                if pd.isna(value):
                    continue
                    
                # Create safe column name
                safe_value = str(value).replace(' ', '_').replace('-', '_')
                safe_value = ''.join(c for c in safe_value if c.isalnum() or c == '_')
                
                # Create binary column
                new_col_name = f"{col}_{safe_value}"
                df[new_col_name] = (df[col] == value).astype(int)
            
            # Drop original column
            df = df.drop(columns=[col])
            
            # Store encoding info
            self.encoders[col] = {
                'type': 'onehot_encoding',
                'unique_values': unique_values.tolist(),
                'new_columns': [f"{col}_{str(v).replace(' ', '_').replace('-', '_')}" 
                               for v in unique_values if not pd.isna(v)]
            }
            
            return df
            
        except Exception as e:
            logger.warning(f"One-hot encoding failed for '{col}': {e}")
            # Fallback to label encoding
            df[col] = self._apply_label_encoding(df[col], col)
            return df
    
    def _apply_hash_encoding(self, series: pd.Series, col: str) -> pd.Series:
        """Apply hash encoding to categorical series"""
        try:
            # Use hash function to create numeric representation
            encoded_series = series.astype(str).apply(hash) % 1000  # Modulo to keep reasonable range
            
            # Store encoding info
            self.encoders[col] = {
                'type': 'hash_encoding',
                'hash_modulo': 1000
            }
            
            return encoded_series
            
        except Exception as e:
            logger.warning(f"Hash encoding failed for '{col}': {e}")
            # Fallback to label encoding
            return self._apply_label_encoding(series, col)
    
    def get_encoding_summary(self) -> Dict[str, Any]:
        """Get comprehensive encoding summary"""
        return {
            'encoding_info': self.encoding_info,
            'encoders': {col: info.get('type', 'unknown') for col, info in self.encoders.items()},
            'target_means': list(self.target_means.keys()),
            'frequency_maps': list(self.frequency_maps.keys())
        }
    
    def get_encoder_info(self, column: str) -> Optional[Dict[str, Any]]:
        """Get detailed information about encoder for a specific column"""
        if column in self.encoders:
            return self.encoders[column]
        return None
    
    def transform_new_data(self, df: pd.DataFrame, target_column: str = None) -> pd.DataFrame:
        """Transform new data using fitted encoders"""
        logger.info(f"🔄 Transforming new data using fitted encoders...")
        
        df_transformed = df.copy()
        
        for col, encoder_info in self.encoders.items():
            if col not in df_transformed.columns:
                continue
                
            encoder_type = encoder_info.get('type')
            
            if encoder_type == 'label_encoder':
                # Use fitted label encoder
                try:
                    le = encoder_info['encoder']
                    df_transformed[col] = le.transform(df_transformed[col].astype(str))
                except Exception as e:
                    logger.warning(f"Label encoding transformation failed for '{col}': {e}")
                    
            elif encoder_type == 'simple_mapping':
                # Use value map
                try:
                    value_map = encoder_info['value_map']
                    df_transformed[col] = df_transformed[col].map(value_map)
                    # Handle unseen values
                    df_transformed[col] = df_transformed[col].fillna(-1)
                except Exception as e:
                    logger.warning(f"Simple mapping transformation failed for '{col}': {e}")
                    
            elif encoder_type == 'target_encoding':
                # Use stored target means
                if col in self.target_means:
                    try:
                        category_means = self.target_means[col]['category_means']
                        global_mean = self.target_means[col]['global_mean']
                        
                        df_transformed[col] = df_transformed[col].map(category_means)
                        df_transformed[col] = df_transformed[col].fillna(global_mean)
                    except Exception as e:
                        logger.warning(f"Target encoding transformation failed for '{col}': {e}")
                        
            elif encoder_type == 'frequency_encoding':
                # Use stored frequency map
                if col in self.frequency_maps:
                    try:
                        frequency_map = self.frequency_maps[col]
                        df_transformed[col] = df_transformed[col].map(frequency_map)
                        # Handle unseen values with global frequency
                        global_freq = np.mean(list(frequency_map.values()))
                        df_transformed[col] = df_transformed[col].fillna(global_freq)
                    except Exception as e:
                        logger.warning(f"Frequency encoding transformation failed for '{col}': {e}")
                        
            elif encoder_type == 'hash_encoding':
                # Apply hash function
                try:
                    hash_modulo = encoder_info.get('hash_modulo', 1000)
                    df_transformed[col] = df_transformed[col].astype(str).apply(hash) % hash_modulo
                except Exception as e:
                    logger.warning(f"Hash encoding transformation failed for '{col}': {e}")
        
        logger.info(f"✅ New data transformation completed")
        return df_transformed
    
    def save_encoders(self, file_path: str):
        """Save fitted encoders to file"""
        try:
            import pickle
            
            # Prepare encoders for saving (remove non-serializable objects)
            saveable_encoders = {}
            for col, info in self.encoders.items():
                if info['type'] == 'label_encoder':
                    # Save label encoder separately
                    saveable_encoders[col] = {
                        'type': info['type'],
                        'categories': info['categories']
                    }
                else:
                    saveable_encoders[col] = info
            
            save_data = {
                'encoders': saveable_encoders,
                'target_means': self.target_means,
                'frequency_maps': self.frequency_maps,
                'encoding_info': self.encoding_info
            }
            
            with open(file_path, 'wb') as f:
                pickle.dump(save_data, f)
            
            logger.info(f"✅ Encoders saved to: {file_path}")
            
        except Exception as e:
            logger.error(f"❌ Failed to save encoders: {e}")
    
    def load_encoders(self, file_path: str):
        """Load fitted encoders from file"""
        try:
            import pickle
            
            with open(file_path, 'rb') as f:
                save_data = pickle.load(f)
            
            self.encoders = save_data['encoders']
            self.target_means = save_data['target_means']
            self.frequency_maps = save_data['frequency_maps']
            self.encoding_info = save_data['encoding_info']
            
            logger.info(f"✅ Encoders loaded from: {file_path}")
            
        except Exception as e:
            logger.error(f"❌ Failed to load encoders: {e}") 