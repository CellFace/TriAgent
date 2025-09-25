#!/usr/bin/env python3
"""
Data Quality Assessment Module for Enhanced AutoML

This module handles comprehensive data quality assessment, validation,
and reporting for machine learning datasets.
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Tuple
from datetime import datetime
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

class DataQualityAssessor:
    """Comprehensive data quality assessment and validation"""
    
    def __init__(self):
        self.data_info = {}
        self.quality_issues = []
        self.quality_metrics = {}
        self.recommendations = []
    
    def assess_data_quality(self, df: pd.DataFrame, target_column: str) -> Dict[str, Any]:
        """Comprehensive data quality assessment"""
        logger.info(f"🔍 Assessing data quality...")
        
        # Initialize data info structure
        self.data_info = {
            'total_rows': len(df),
            'total_columns': len(df.columns),
            'missing_values': {},
            'data_types': {},
            'unique_values': {},
            'target_analysis': {},
            'quality_issues': [],
            'data_characteristics': {},
            'statistical_analysis': {}
        }
        
        # Analyze each column
        self._analyze_columns(df, target_column)
        
        # Analyze target column specifically
        self._analyze_target_column(df, target_column)
        
        # Perform statistical analysis
        self._perform_statistical_analysis(df, target_column)
        
        # Generate quality metrics
        self._generate_quality_metrics()
        
        # Generate recommendations
        self._generate_recommendations()
        
        # Log quality assessment
        self._log_quality_assessment()
        
        return self.data_info
    
    def _analyze_columns(self, df: pd.DataFrame, target_column: str):
        """Analyze individual columns for quality issues"""
        for col in df.columns:
            col_info = {
                'dtype': str(df[col].dtype),
                'missing_count': df[col].isnull().sum(),
                'missing_percentage': (df[col].isnull().sum() / len(df)) * 100,
                'unique_count': df[col].nunique(),
                'unique_percentage': (df[col].nunique() / len(df)) * 100,
                'constant': df[col].nunique() <= 1,
                'high_cardinality': df[col].nunique() > len(df) * 0.5
            }
            
            # Add data type specific analysis
            if df[col].dtype in ['int64', 'float64']:
                col_info.update(self._analyze_numeric_column(df[col]))
            elif df[col].dtype == 'object':
                col_info.update(self._analyze_categorical_column(df[col]))
            elif df[col].dtype == 'datetime64[ns]':
                col_info.update(self._analyze_datetime_column(df[col]))
            elif df[col].dtype == 'bool':
                col_info.update(self._analyze_boolean_column(df[col]))
            
            self.data_info['data_types'][col] = col_info
            
            # Check for quality issues
            self._identify_column_quality_issues(col, col_info)
    
    def _analyze_numeric_column(self, series: pd.Series) -> Dict[str, Any]:
        """Analyze numeric column characteristics"""
        if series.isnull().all():
            return {'min': None, 'max': None, 'mean': None, 'std': None, 'outliers': 0}
        
        clean_series = series.dropna()
        
        # Basic statistics
        stats = {
            'min': float(clean_series.min()),
            'max': float(clean_series.max()),
            'mean': float(clean_series.mean()),
            'std': float(clean_series.std()),
            'median': float(clean_series.median()),
            'q25': float(clean_series.quantile(0.25)),
            'q75': float(clean_series.quantile(0.75))
        }
        
        # Outlier detection using IQR method
        Q1, Q3 = stats['q25'], stats['q75']
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = ((clean_series < lower_bound) | (clean_series > upper_bound)).sum()
        stats['outliers'] = int(outliers)
        stats['outlier_percentage'] = (outliers / len(clean_series)) * 100
        
        # Check for infinite values
        inf_count = np.isinf(clean_series).sum()
        stats['infinite_count'] = int(inf_count)
        
        # Check for zero variance
        stats['zero_variance'] = stats['std'] == 0
        
        return stats
    
    def _analyze_categorical_column(self, series: pd.Series) -> Dict[str, Any]:
        """Analyze categorical column characteristics"""
        if series.isnull().all():
            return {'most_common': None, 'most_common_count': 0, 'cardinality': 0}
        
        clean_series = series.dropna()
        
        # Value counts analysis
        value_counts = clean_series.value_counts()
        
        stats = {
            'most_common': str(value_counts.index[0]) if len(value_counts) > 0 else None,
            'most_common_count': int(value_counts.iloc[0]) if len(value_counts) > 0 else 0,
            'cardinality': len(value_counts),
            'least_common': str(value_counts.index[-1]) if len(value_counts) > 0 else None,
            'least_common_count': int(value_counts.iloc[-1]) if len(value_counts) > 0 else 0
        }
        
        # Check for imbalanced categories
        if len(value_counts) > 1:
            most_common_pct = (stats['most_common_count'] / len(clean_series)) * 100
            stats['imbalanced'] = most_common_pct > 80
            stats['most_common_percentage'] = most_common_pct
        else:
            stats['imbalanced'] = False
            stats['most_common_percentage'] = 100.0
        
        return stats
    
    def _analyze_datetime_column(self, series: pd.Series) -> Dict[str, Any]:
        """Analyze datetime column characteristics"""
        if series.isnull().all():
            return {'min_date': None, 'max_date': None, 'date_range_days': 0}
        
        clean_series = series.dropna()
        
        stats = {
            'min_date': clean_series.min().isoformat(),
            'max_date': clean_series.max().isoformat(),
            'date_range_days': (clean_series.max() - clean_series.min()).days
        }
        
        # Check for reasonable date ranges
        if stats['date_range_days'] > 365 * 100:  # More than 100 years
            stats['unusual_range'] = True
        else:
            stats['unusual_range'] = False
        
        return stats
    
    def _analyze_boolean_column(self, series: pd.Series) -> Dict[str, Any]:
        """Analyze boolean column characteristics"""
        if series.isnull().all():
            return {'true_count': 0, 'false_count': 0, 'true_percentage': 0}
        
        clean_series = series.dropna()
        
        true_count = clean_series.sum()
        false_count = len(clean_series) - true_count
        
        stats = {
            'true_count': int(true_count),
            'false_count': int(false_count),
            'true_percentage': (true_count / len(clean_series)) * 100
        }
        
        # Check for imbalanced boolean
        stats['imbalanced'] = stats['true_percentage'] < 10 or stats['true_percentage'] > 90
        
        return stats
    
    def _identify_column_quality_issues(self, col: str, col_info: Dict[str, Any]):
        """Identify quality issues for a specific column"""
        issues = []
        
        # Missing value issues
        if col_info['missing_percentage'] > 50:
            issues.append(f"Column '{col}' has {col_info['missing_percentage']:.1f}% missing values")
        
        # Constant column issues
        if col_info['constant']:
            issues.append(f"Column '{col}' is constant (no variation)")
        
        # High cardinality issues
        if col_info['high_cardinality']:
            issues.append(f"Column '{col}' has extremely high cardinality ({col_info['unique_count']} unique values)")
        
        # Outlier issues for numeric columns
        if 'outlier_percentage' in col_info and col_info['outlier_percentage'] > 10:
            issues.append(f"Column '{col}' has {col_info['outlier_percentage']:.1f}% outliers")
        
        # Infinite value issues
        if 'infinite_count' in col_info and col_info['infinite_count'] > 0:
            issues.append(f"Column '{col}' has {col_info['infinite_count']} infinite values")
        
        # Imbalanced categorical issues
        if 'imbalanced' in col_info and col_info['imbalanced']:
            if 'most_common_percentage' in col_info:
                issues.append(f"Column '{col}' is imbalanced (most common value: {col_info['most_common_percentage']:.1f}%)")
        
        # Add issues to global list
        self.data_info['quality_issues'].extend(issues)
    
    def _analyze_target_column(self, df: pd.DataFrame, target_column: str):
        """Analyze target column specifically"""
        target_series = df[target_column]
        
        target_info = {
            'dtype': str(target_series.dtype),
            'missing_count': target_series.isnull().sum(),
            'missing_percentage': (target_series.isnull().sum() / len(target_series)) * 100,
            'unique_count': target_series.nunique(),
            'unique_values': target_series.unique().tolist() if target_series.nunique() <= 20 else f"Too many unique values ({target_series.nunique()})"
        }
        
        # Add data type specific analysis
        if target_series.dtype in ['int64', 'float64']:
            target_info.update(self._analyze_numeric_column(target_series))
        elif target_series.dtype == 'object':
            target_info.update(self._analyze_categorical_column(target_series))
        
        # Determine task type
        target_info['task_type'] = self._determine_task_type(target_series)
        
        self.data_info['target_analysis'] = target_info
    
    def _determine_task_type(self, target_series: pd.Series) -> str:
        """Determine if this is a classification or regression task"""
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
            return 'classification'
        elif ratio < 0.1:  # Less than 10% unique values
            return 'classification'
        elif ratio < 0.2 and is_object_type:  # Less than 20% unique values and object type
            return 'classification'
        else:
            return 'regression'
    
    def _perform_statistical_analysis(self, df: pd.DataFrame, target_column: str):
        """Perform statistical analysis on the dataset"""
        logger.info(f"📊 Performing statistical analysis...")
        
        # Correlation analysis for numeric features
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 1:
            correlation_matrix = df[numeric_cols].corr()
            
            # Find highly correlated features
            high_corr_pairs = []
            for i in range(len(numeric_cols)):
                for j in range(i+1, len(numeric_cols)):
                    col1, col2 = numeric_cols[i], numeric_cols[j]
                    corr = abs(correlation_matrix.loc[col1, col2])
                    if corr > 0.8:  # High correlation threshold
                        high_corr_pairs.append((col1, col2, corr))
            
            self.data_info['statistical_analysis']['high_correlations'] = high_corr_pairs
        
        # Distribution analysis
        self.data_info['statistical_analysis']['distributions'] = {}
        for col in numeric_cols:
            if col != target_column:
                series = df[col].dropna()
                if len(series) > 0:
                    # Check for normal distribution using skewness
                    skewness = series.skew()
                    self.data_info['statistical_analysis']['distributions'][col] = {
                        'skewness': float(skewness),
                        'is_normal': abs(skewness) < 1.0,
                        'is_skewed': abs(skewness) > 2.0
                    }
    
    def _generate_quality_metrics(self):
        """Generate overall quality metrics"""
        total_columns = self.data_info['total_columns']
        quality_issues = self.data_info['quality_issues']
        
        # Calculate quality scores
        self.quality_metrics = {
            'total_issues': len(quality_issues),
            'critical_issues': len([issue for issue in quality_issues if 'missing' in issue.lower() and '50%' in issue]),
            'warning_issues': len([issue for issue in quality_issues if 'missing' in issue.lower() and '10%' in issue]),
            'quality_score': max(0, 100 - len(quality_issues) * 5),  # Simple scoring
            'missing_data_score': self._calculate_missing_data_score(),
            'data_type_score': self._calculate_data_type_score(),
            'outlier_score': self._calculate_outlier_score()
        }
        
        self.data_info['quality_metrics'] = self.quality_metrics
    
    def _calculate_missing_data_score(self) -> float:
        """Calculate score based on missing data"""
        total_columns = self.data_info['total_columns']
        if total_columns == 0:
            return 0.0
        
        missing_percentages = []
        for col_info in self.data_info['data_types'].values():
            missing_percentages.append(col_info.get('missing_percentage', 0))
        
        avg_missing = np.mean(missing_percentages)
        
        if avg_missing == 0:
            return 100.0
        elif avg_missing < 5:
            return 90.0
        elif avg_missing < 10:
            return 80.0
        elif avg_missing < 20:
            return 60.0
        elif avg_missing < 50:
            return 30.0
        else:
            return 10.0
    
    def _calculate_data_type_score(self) -> float:
        """Calculate score based on data type appropriateness"""
        total_columns = self.data_info['total_columns']
        if total_columns == 0:
            return 0.0
        
        type_score = 0
        for col_info in self.data_info['data_types'].values():
            if col_info.get('constant', False):
                type_score += 0  # Constant columns get 0 points
            elif col_info.get('high_cardinality', False):
                type_score += 50  # High cardinality columns get reduced points
            else:
                type_score += 100  # Good columns get full points
        
        return type_score / total_columns
    
    def _calculate_outlier_score(self) -> float:
        """Calculate score based on outlier presence"""
        total_numeric = 0
        outlier_score = 0
        
        for col_info in self.data_info['data_types'].values():
            if 'outlier_percentage' in col_info:
                total_numeric += 1
                outlier_pct = col_info['outlier_percentage']
                
                if outlier_pct == 0:
                    outlier_score += 100
                elif outlier_pct < 5:
                    outlier_score += 90
                elif outlier_pct < 10:
                    outlier_score += 80
                elif outlier_pct < 20:
                    outlier_score += 60
                else:
                    outlier_score += 30
        
        return outlier_score / total_numeric if total_numeric > 0 else 100.0
    
    def _generate_recommendations(self):
        """Generate recommendations based on quality assessment"""
        recommendations = []
        
        # Missing data recommendations
        high_missing_cols = [col for col, info in self.data_info['data_types'].items() 
                           if info.get('missing_percentage', 0) > 30]
        if high_missing_cols:
            recommendations.append(f"Consider removing or imputing columns with high missing values: {high_missing_cols[:5]}")
        
        # Constant column recommendations
        constant_cols = [col for col, info in self.data_info['data_types'].items() 
                        if info.get('constant', False)]
        if constant_cols:
            recommendations.append(f"Remove constant columns: {constant_cols}")
        
        # High cardinality recommendations
        high_card_cols = [col for col, info in self.data_info['data_types'].items() 
                         if info.get('high_cardinality', False)]
        if high_card_cols:
            recommendations.append(f"Consider feature engineering for high cardinality columns: {high_card_cols[:5]}")
        
        # Outlier recommendations
        high_outlier_cols = [col for col, info in self.data_info['data_types'].items() 
                           if info.get('outlier_percentage', 0) > 10]
        if high_outlier_cols:
            recommendations.append(f"Consider outlier handling for columns: {high_outlier_cols[:5]}")
        
        # Dataset size recommendations
        if self.data_info['total_rows'] < 100:
            recommendations.append("Dataset is small - consider data augmentation or simpler models")
        
        if self.data_info['total_columns'] > 500:
            recommendations.append("Dataset is very wide - consider dimensionality reduction")
        
        self.recommendations = recommendations
        self.data_info['recommendations'] = recommendations
    
    def _log_quality_assessment(self):
        """Log quality assessment results"""
        logger.info(f"📊 Data quality assessment completed:")
        logger.info(f"  Total rows: {self.data_info['total_rows']}")
        logger.info(f"  Total columns: {self.data_info['total_columns']}")
        logger.info(f"  Quality issues found: {len(self.data_info['quality_issues'])}")
        logger.info(f"  Overall quality score: {self.quality_metrics['quality_score']:.1f}/100")
        
        if self.data_info['quality_issues']:
            logger.warning(f"⚠️ Quality issues detected:")
            for issue in self.data_info['quality_issues'][:10]:  # Limit to first 10 issues
                logger.warning(f"    - {issue}")
            if len(self.data_info['quality_issues']) > 10:
                logger.warning(f"    ... and {len(self.data_info['quality_issues']) - 10} more issues")
        
        if self.recommendations:
            logger.info(f"💡 Recommendations:")
            for rec in self.recommendations[:5]:  # Limit to first 5 recommendations
                logger.info(f"    - {rec}")
            if len(self.recommendations) > 5:
                logger.info(f"    ... and {len(self.recommendations) - 5} more recommendations")
    
    def get_quality_report(self) -> Dict[str, Any]:
        """Get comprehensive quality report"""
        return {
            'data_info': self.data_info,
            'quality_metrics': self.quality_metrics,
            'recommendations': self.recommendations,
            'generated_at': datetime.now().isoformat()
        }
    
    def get_quality_summary(self) -> Dict[str, Any]:
        """Get summary of quality metrics"""
        return {
            'total_issues': len(self.data_info.get('quality_issues', [])),
            'quality_score': self.quality_metrics.get('quality_score', 0),
            'missing_data_score': self.quality_metrics.get('missing_data_score', 0),
            'data_type_score': self.quality_metrics.get('data_type_score', 0),
            'outlier_score': self.quality_metrics.get('outlier_score', 0),
            'task_type': self.data_info.get('target_analysis', {}).get('task_type', 'unknown')
        }
    
    def has_critical_issues(self) -> bool:
        """Check if there are critical quality issues"""
        return self.quality_metrics.get('critical_issues', 0) > 0
    
    def get_issue_summary(self) -> Dict[str, int]:
        """Get summary of different types of issues"""
        issues = self.data_info.get('quality_issues', [])
        
        issue_types = {
            'missing_data': len([i for i in issues if 'missing' in i.lower()]),
            'constant_columns': len([i for i in issues if 'constant' in i.lower()]),
            'high_cardinality': len([i for i in issues if 'cardinality' in i.lower()]),
            'outliers': len([i for i in issues if 'outlier' in i.lower()]),
            'infinite_values': len([i for i in issues if 'infinite' in i.lower()]),
            'imbalanced': len([i for i in issues if 'imbalanced' in i.lower()])
        }
        
        return issue_types 