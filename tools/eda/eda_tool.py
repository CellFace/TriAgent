"""
EDA Tool for TriAgent v2.0 Framework

This tool performs exploratory data analysis on datasets and provides
comprehensive insights for research planning.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Optional, Union
import warnings
import logging
from datetime import datetime
import json
import sys
import os

warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from base_tool import AnalysisTool


class EDATool(AnalysisTool):
    """
    EDA Tool for comprehensive exploratory data analysis.
    
    This tool provides:
    - Basic statistical analysis
    - Data quality assessment
    - Feature analysis and visualization
    - Missing data analysis
    - Distribution analysis
    - Correlation analysis
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize the EDA tool."""
        default_config = {
            "analysis_types": ["statistical", "quality", "feature", "distribution", "correlation"],
            "output_formats": ["json", "html", "png"],
            "max_features": 50,
            "correlation_threshold": 0.8,
            "missing_threshold": 0.5
        }
        
        if config:
            default_config.update(config)
        
        super().__init__("eda_tool", default_config)
        
        self.logger.info("EDA Tool initialized")
    
    async def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute EDA analysis on the provided data.
        
        Args:
            input_data: Dictionary containing:
                - data_path: Path to data file
                - target_features: List of target features (optional)
                - analysis_types: Specific analysis types to perform (optional)
                
        Returns:
            Dictionary containing EDA results and insights
        """
        try:
            self.logger.info("Starting EDA analysis")
            
            # Extract input parameters
            data_path = input_data.get("data_path")
            target_features = input_data.get("target_features", [])
            analysis_types = input_data.get("analysis_types", self.analysis_types)
            
            if not data_path:
                raise ValueError("data_path is required for EDA analysis")
            
            # Load data
            df = await self._load_data(data_path)
            if df is None:
                raise ValueError(f"Failed to load data from {data_path}")
            
            # Perform EDA analysis
            eda_results = await self._perform_eda_analysis(df, target_features, analysis_types)
            
            # Save results
            results_file = await self._save_results(eda_results)
            
            # Record successful execution
            self._record_usage(success=True)
            
            self.logger.info("EDA analysis completed successfully")
            
            return {
                "status": "success",
                "tool_id": self.tool_id,
                "eda_results": eda_results,
                "results_file": str(results_file),
                "output_directory": str(self.output_dir)
            }
            
        except Exception as e:
            self.logger.error(f"EDA analysis failed: {e}")
            self._record_usage(success=False)
            return {
                "status": "error",
                "error": str(e),
                "tool_id": self.tool_id
            }
    
    async def validate_input(self, input_data: Dict[str, Any]) -> bool:
        """Validate input data before processing."""
        required_fields = ["data_path"]
        
        for field in required_fields:
            if field not in input_data:
                self.logger.error(f"Missing required field: {field}")
                return False
        
        data_path = input_data["data_path"]
        if not Path(data_path).exists():
            self.logger.error(f"Data file does not exist: {data_path}")
            return False
        
        return True
    
    async def get_capabilities(self) -> Dict[str, Any]:
        """Get tool capabilities and limitations."""
        return {
            "tool_name": self.tool_name,
            "tool_type": self.tool_type,
            "analysis_types": self.analysis_types,
            "output_formats": self.output_formats,
            "max_features": self.config["max_features"],
            "supported_file_formats": [".csv", ".xlsx", ".parquet", ".json"],
            "max_file_size_mb": 1000
        }
    
    async def get_analysis_types(self) -> List[str]:
        """Get supported analysis types."""
        return self.analysis_types
    
    async def get_output_formats(self) -> List[str]:
        """Get supported output formats."""
        return self.output_formats
    
    async def _load_data(self, data_path: str) -> Optional[pd.DataFrame]:
        """Load data from file."""
        try:
            file_path = Path(data_path)
            file_extension = file_path.suffix.lower()
            
            if file_extension == ".csv":
                df = pd.read_csv(data_path)
            elif file_extension == ".xlsx":
                df = pd.read_excel(data_path)
            elif file_extension == ".parquet":
                df = pd.read_parquet(data_path)
            elif file_extension == ".json":
                df = pd.read_json(data_path)
            else:
                self.logger.error(f"Unsupported file format: {file_extension}")
                return None
            
            self.logger.info(f"Data loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")
            return df
            
        except Exception as e:
            self.logger.error(f"Failed to load data: {e}")
            return None
    
    async def _perform_eda_analysis(self, df: pd.DataFrame, target_features: List[str], 
                                   analysis_types: List[str]) -> Dict[str, Any]:
        """Perform comprehensive EDA analysis."""
        eda_results = {
            "basic_info": {},
            "data_quality": {},
            "feature_analysis": {},
            "statistical_summary": {},
            "warnings": [],
            "recommendations": []
        }
        
        # Basic information
        if "statistical" in analysis_types:
            eda_results["basic_info"] = await self._analyze_basic_info(df)
        
        # Data quality assessment
        if "quality" in analysis_types:
            eda_results["data_quality"] = await self._assess_data_quality(df)
        
        # Feature analysis
        if "feature" in analysis_types:
            eda_results["feature_analysis"] = await self._analyze_features(df, target_features)
        
        # Statistical summary
        if "statistical" in analysis_types:
            eda_results["statistical_summary"] = await self._generate_statistical_summary(df)
        
        # Generate warnings and recommendations
        eda_results["warnings"] = await self._generate_warnings(df, eda_results)
        eda_results["recommendations"] = await self._generate_recommendations(df, eda_results)
        
        return eda_results
    
    async def _analyze_basic_info(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze basic dataset information."""
        return {
            "row_count": len(df),
            "column_count": len(df.columns),
            "memory_usage_mb": df.memory_usage(deep=True).sum() / 1024 / 1024,
            "data_types": df.dtypes.to_dict(),
            "feature_list": list(df.columns),
            "duplicate_rows": df.duplicated().sum(),
            "null_counts": df.isnull().sum().to_dict()
        }
    
    async def _assess_data_quality(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Assess data quality."""
        total_cells = df.shape[0] * df.shape[1]
        null_cells = df.isnull().sum().sum()
        missing_percentage = (null_cells / total_cells) * 100
        
        quality_issues = []
        if missing_percentage > 20:
            quality_issues.append(f"High missing data: {missing_percentage:.1f}%")
        
        # Check for duplicate rows
        duplicate_percentage = (df.duplicated().sum() / len(df)) * 100
        if duplicate_percentage > 10:
            quality_issues.append(f"High duplicate rate: {duplicate_percentage:.1f}%")
        
        # Check for constant columns
        constant_columns = [col for col in df.columns if df[col].nunique() == 1]
        if constant_columns:
            quality_issues.append(f"Constant columns found: {constant_columns}")
        
        return {
            "missing_percentage": missing_percentage,
            "duplicate_percentage": duplicate_percentage,
            "constant_columns": constant_columns,
            "quality_issues": quality_issues,
            "overall_quality_score": max(0, 100 - missing_percentage - duplicate_percentage)
        }
    
    async def _analyze_features(self, df: pd.DataFrame, target_features: List[str]) -> Dict[str, Any]:
        """Analyze individual features."""
        feature_analysis = {}
        
        for column in df.columns:
            if df[column].dtype in ['object', 'category']:
                # Categorical feature
                feature_analysis[column] = {
                    "type": "categorical",
                    "unique_count": df[column].nunique(),
                    "most_common": df[column].value_counts().head(5).to_dict(),
                    "missing_count": df[column].isnull().sum()
                }
            elif df[column].dtype in ['int64', 'float64']:
                # Numerical feature
                feature_analysis[column] = {
                    "type": "numerical",
                    "min": df[column].min(),
                    "max": df[column].max(),
                    "mean": df[column].mean(),
                    "median": df[column].median(),
                    "std": df[column].std(),
                    "missing_count": df[column].isnull().sum(),
                    "is_target": column in target_features
                }
        
        return feature_analysis
    
    async def _generate_statistical_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Generate statistical summary."""
        numerical_columns = df.select_dtypes(include=[np.number]).columns
        
        summary = {
            "descriptive_stats": df[numerical_columns].describe().to_dict(),
            "correlation_matrix": {},
            "skewness": {},
            "kurtosis": {}
        }
        
        # Calculate correlations for numerical columns
        if len(numerical_columns) > 1:
            corr_matrix = df[numerical_columns].corr()
            # Convert to dict format for JSON serialization
            summary["correlation_matrix"] = {
                col: corr_matrix[col].to_dict() for col in numerical_columns
            }
        
        # Calculate skewness and kurtosis
        for col in numerical_columns:
            summary["skewness"][col] = float(df[col].skew())
            summary["kurtosis"][col] = float(df[col].kurtosis())
        
        return summary
    
    async def _generate_warnings(self, df: pd.DataFrame, eda_results: Dict[str, Any]) -> List[str]:
        """Generate warnings based on analysis results."""
        warnings = []
        
        # Check for high missing data
        if eda_results["data_quality"]["missing_percentage"] > 20:
            warnings.append("High percentage of missing data detected")
        
        # Check for imbalanced categorical features
        for col, info in eda_results["feature_analysis"].items():
            if info["type"] == "categorical" and info["unique_count"] > 50:
                warnings.append(f"High cardinality categorical feature: {col}")
        
        # Check for extreme values in numerical features
        for col, info in eda_results["feature_analysis"].items():
            if info["type"] == "numerical":
                q1 = df[col].quantile(0.25)
                q3 = df[col].quantile(0.75)
                iqr = q3 - q1
                outliers = df[(df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)]
                if len(outliers) > len(df) * 0.05:
                    warnings.append(f"High number of outliers detected in {col}")
        
        return warnings
    
    async def _generate_recommendations(self, df: pd.DataFrame, eda_results: Dict[str, Any]) -> List[str]:
        """Generate recommendations based on analysis results."""
        recommendations = []
        
        # Data quality recommendations
        if eda_results["data_quality"]["missing_percentage"] > 10:
            recommendations.append("Consider imputation strategies for missing data")
        
        if eda_results["data_quality"]["duplicate_percentage"] > 5:
            recommendations.append("Remove duplicate rows to improve data quality")
        
        # Feature engineering recommendations
        numerical_features = [col for col, info in eda_results["feature_analysis"].items() 
                            if info["type"] == "numerical"]
        
        if len(numerical_features) > 10:
            recommendations.append("Consider feature selection for high-dimensional data")
        
        # Target feature recommendations
        if not any(info.get("is_target", False) for info in eda_results["feature_analysis"].values()):
            recommendations.append("No target features identified - consider specifying target columns")
        
        return recommendations
    
    async def _save_results(self, eda_results: Dict[str, Any]) -> Path:
        """Save EDA results to file."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save JSON results
        results_file = self.output_dir / f"eda_results_{timestamp}.json"
        with open(results_file, 'w') as f:
            json.dump(eda_results, f, indent=2, default=str)
        
        self.logger.info(f"EDA results saved to: {results_file}")
        return results_file
    
    def get_capabilities(self) -> Dict[str, Any]:
        """Get tool capabilities and configuration."""
        return {
            "tool_name": self.tool_name,
            "tool_type": self.tool_type,
            "analysis_types": self.analysis_types,
            "output_formats": self.output_formats,
            "max_features": self.config["max_features"],
            "correlation_threshold": self.config["correlation_threshold"],
            "missing_threshold": self.config["missing_threshold"],
            "status": "active"
        } 