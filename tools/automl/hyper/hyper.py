#!/usr/bin/env python3
"""
Hyperparameter Tuning Module for Enhanced AutoML

This module handles comprehensive hyperparameter tuning including:
- Grid search and random search strategies
- Intelligent parameter selection based on data characteristics
- H2O algorithm-specific parameter grids
- Cross-validation integration
- Fallback search strategies
- Performance optimization and time management
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Tuple, Optional, Union
import time
import random
import warnings
from pathlib import Path

# Suppress warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

class HyperparameterTuner:
    """Comprehensive hyperparameter tuning for H2O algorithms"""
    
    def __init__(self, config):
        self.config = config
        self.hyperparameter_results = {}
        self.grid_searches = {}
        self.search_history = {}
        self.best_models = {}
        self.algorithm_mapping = {}
        self.data_characteristics = {}
        
        # Initialize algorithm mapping
        self._initialize_algorithm_mapping()
    
    def _initialize_algorithm_mapping(self):
        """Initialize mapping of algorithm names to H2O estimator classes"""
        try:
            import h2o
            from h2o.estimators import (
                H2OGradientBoostingEstimator, H2ORandomForestEstimator,
                H2OGeneralizedLinearEstimator, H2ODeepLearningEstimator,
                H2OSupportVectorMachineEstimator, H2ONaiveBayesEstimator
            )
            
            self.algorithm_mapping = {
                'GBM': H2OGradientBoostingEstimator,
                'DRF': H2ORandomForestEstimator,
                'GLM': H2OGeneralizedLinearEstimator,
                'DeepLearning': H2ODeepLearningEstimator,
                'SVM': H2OSupportVectorMachineEstimator,
                'NaiveBayes': H2ONaiveBayesEstimator
            }
            
            logger.info("✅ Algorithm mapping initialized successfully")
            
        except ImportError as e:
            logger.error(f"❌ Failed to import H2O estimators: {e}")
            self.algorithm_mapping = {}

    def _reconnect_h2o(self):
        """Best-effort reconnect to H2O cluster following a transient failure.
        See H2O docs: Starting H2O-3 from Python and connection semantics.
        """
        try:
            import h2o, time
            try:
                h2o.cluster_info()
                return True
            except Exception:
                pass
            try:
                h2o.init(strict_version_check=False)
            except Exception:
                # Try random port
                h2o.init(port=None, strict_version_check=False)
            # Final small wait to allow backend to settle
            time.sleep(1.0)
            return True
        except Exception:
            return False
    
    @staticmethod
    def _to_h2o_frame(df: pd.DataFrame, target_column: str = None, task_type: Optional[str] = None):
        """Convert pandas DataFrame to H2OFrame; only coerce target to factor when task_type indicates classification.
        This avoids breaking regression by incorrectly calling asfactor() on real-valued targets.
        """
        import h2o

        if df is None:
            return None

        logger.info("🔧 Converting pandas DataFrame to H2O frame...")

        try:
            # Convert to H2O frame
            h2o_frame = h2o.H2OFrame(df)

            # Only coerce target to factor if the **declared** task is classification
            if target_column and target_column in h2o_frame.columns and task_type is not None:
                task = str(task_type).lower()
                if task in ("classification", "binomial", "multinomial"):
                    try:
                        h2o_frame[target_column] = h2o_frame[target_column].asfactor()
                        logger.info(f"✅ Target column '{target_column}' coerced to factor for classification")
                    except Exception as ce:
                        # Some H2O builds restrict asfactor on reals; fall back via ascharacter()->asfactor()
                        try:
                            h2o_frame[target_column] = h2o_frame[target_column].ascharacter().asfactor()
                            logger.info(f"✅ Target column '{target_column}' coerced to factor via ascharacter() fallback")
                        except Exception as ce2:
                            logger.warning(f"⚠️ Could not convert target to factor: {ce}; fallback failed: {ce2}")
                else:
                    logger.info(f"✅ Target column '{target_column}' kept as numeric for regression")

            logger.info(f"✅ Successfully converted DataFrame to H2O frame: {h2o_frame.shape}")
            return h2o_frame

        except Exception as e:
            logger.error(f"❌ Failed to convert DataFrame to H2O frame: {e}")
            return None
    def _infer_task_type_from_pandas(self, df: pd.DataFrame, target_column: str) -> str:
        """Infer task type from pandas dtype and cardinality.
        - object/category/bool -> classification (binomial if 2 levels else multinomial)
        - numeric -> regression
        """
        try:
            s = df[target_column]
            if pd.api.types.is_bool_dtype(s) or pd.api.types.is_categorical_dtype(s) or s.dtype == object:
                n = int(s.nunique(dropna=True))
                return 'binomial' if n == 2 else 'multinomial'
            if pd.api.types.is_integer_dtype(s) or pd.api.types.is_float_dtype(s):
                return 'regression'
        except Exception:
            pass
        # Config override if present
        explicit = getattr(self.config, 'task_types', {}).get(target_column, None) or getattr(self.config, 'task_type', None)
        if explicit:
            return str(explicit).lower()
        return 'regression'
    
    def _metric_for_sorting(self, task_type: str):
        """Get the appropriate metric for sorting based on task type"""
        if task_type == 'binomial':
            return 'AUC', True  # (metric, descending)
        elif task_type == 'multinomial':
            return 'logloss', False  # Lower is better
        else:  # regression
            return 'RMSE', False  # Lower is better
    
    def perform_hyperparameter_search(self, train_frame: pd.DataFrame, val_frame: pd.DataFrame,
                                     feature_columns: List[str], target_column: str,
                                     algorithms: Optional[List[str]] = None,
                                     task_type: Optional[str] = None) -> Dict[str, Any]:
        """Perform hyperparameter search for specified algorithms"""

        logger.info("🔍 Starting hyperparameter search...")

        # Default algorithms if not specified
        if algorithms is None:
            algorithms = ['GBM', 'DRF', 'GLM']

        # Decide task type (prefer explicit config/arg; else infer from pandas)
        if task_type is None:
            # Config override
            explicit = getattr(self.config, 'task_types', {}).get(target_column, None) or getattr(self.config, 'task_type', None)
            task_type = explicit or self._infer_task_type_from_pandas(train_frame, target_column)
        logger.info(f"📊 Planned task type (pre-conversion): {task_type}")

        # Convert to H2O frames with correct target handling
        train_h2o = self._to_h2o_frame(train_frame, target_column, task_type)
        val_h2o = self._to_h2o_frame(val_frame, target_column, task_type)

        if train_h2o is None or val_h2o is None:
            logger.error("❌ Failed to convert data to H2O frames")
            return {}

        # Fallback: verify task type from H2O after conversion
        detected = self._determine_task_type(train_h2o, target_column)
        if detected and str(detected).lower() != str(task_type).lower():
            logger.info(f"ℹ️ Adjusted task type after H2O inspection: {detected}")
            task_type = detected
        logger.info(f"📊 Using task type: {task_type}")

        results = {}
        # MLflow: open a nested run for HPO if available
        mlflow_tracker = None
        try:
            from ..tracking.orchestrator import TrackingOrchestrator  # avoid cycle, we only need tracker instance from config
            if hasattr(self.config, 'mlflow_enabled') and self.config.mlflow_enabled:
                # access pipeline tracker indirectly if attached later; else skip
                pass
        except Exception:
            pass

        for algo in algorithms:
            if algo not in self.algorithm_mapping:
                logger.warning(f"⚠️ Algorithm {algo} not supported, skipping...")
                continue

            logger.info(f"🔧 Tuning hyperparameters for {algo}...")

            try:
                # Get algorithm class
                algo_class = self.algorithm_mapping[algo]

                # Perform search
                best_model, best_params = self._search_hyperparameters(
                    algo_class, train_h2o, val_h2o, feature_columns,
                    target_column, algo, task_type
                )

                if best_model is not None:
                    results[algo] = {
                        'model': best_model,
                        'best_params': best_params,
                        'algorithm_class': algo_class
                    }
                    # Log best params to MLflow if enabled
                    try:
                        from ..tracking.mlflow_tracker import MLflowTracker
                        if getattr(self.config, 'mlflow_enabled', False):
                            # Lazily create a tracker to log params (non-invasive)
                            _t = MLflowTracker(self.config)
                            # Do not start a new run; rely on active one; if none, this is a no-op
                            if hasattr(_t, 'mlflow') and _t.mlflow.active_run() is not None:
                                for pk, pv in (best_params or {}).items():
                                    try:
                                        _t.mlflow.log_param(f"HPO.{algo}.{pk}", pv)
                                    except Exception:
                                        pass
                    except Exception:
                        pass
                    logger.info(f"✅ {algo} hyperparameter tuning completed")
                else:
                    logger.warning(f"⚠️ {algo} hyperparameter tuning failed")

            except Exception as e:
                logger.error(f"❌ Error tuning {algo}: {e}")
                continue

        logger.info(f"🎯 Hyperparameter search completed for {len(results)} algorithms")
        return results
    
    def _determine_task_type(self, h2o_frame, target_column: str) -> str:
        """Determine if task is binomial, multinomial, or regression using H2O column typing."""
        try:
            target_col = h2o_frame[target_column]
            # Factor => classification; Numeric => regression (per docs)
            # https://docs.h2o.ai/h2o/latest-stable/h2o-docs/data-munging/change-column-type.html
            if hasattr(target_col, 'isfactor') and bool(target_col.isfactor()[0]):
                nlv = int(target_col.nlevels()[0]) if hasattr(target_col, 'nlevels') else None
                if nlv == 2:
                    return 'binomial'
                return 'multinomial'
            return 'regression'
        except Exception as e:
            logger.warning(f"⚠️ Could not determine task type from H2O frame: {e}; defaulting to regression")
            return 'regression'
    
    def _search_hyperparameters(self, algo_class, train_h2o, val_h2o, 
                               feature_columns: List[str], target_column: str, 
                               algo_name: str, task_type: str):
        """Search hyperparameters for a specific algorithm"""
        
        # Get parameter grids
        param_grids = self._get_parameter_grids(algo_name, task_type)
        if not param_grids:
            logger.warning(f"No parameter grids for {algo_name}")
            return None, None
        
        # Get search criteria
        search_criteria = self._get_search_criteria(task_type)
        
        try:
            # Try H2O Grid Search first
            best_model, best_params = self._perform_h2o_grid_search(
                algo_class, train_h2o, val_h2o, feature_columns, 
                target_column, param_grids, search_criteria, algo_name, task_type
            )
            
            if best_model is not None:
                return best_model, best_params
            
        except Exception as e:
            logger.warning(f"⚠️ H2O Grid Search failed for {algo_name}: {e}")
        
        # Fallback to manual search
        logger.info(f"🔄 Using fallback search for {algo_name}...")
        return self._fallback_hyperparameter_search(
            algo_class, train_h2o, val_h2o, feature_columns, target_column, algo_name, task_type
        )
    
    def _perform_h2o_grid_search(self, algo_class, train_h2o, val_h2o,
                                feature_columns: List[str], target_column: str,
                                param_grids: Dict, search_criteria: Dict,
                                algo_name: str, task_type: str):
        """Perform H2O Grid Search"""
        from h2o.grid import H2OGridSearch
        import h2o

        try:
            logger.info(f"🎯 Starting H2O Grid Search for {algo_name}...")

            # Instantiate model with fixed family for GLM (per docs)
            # https://docs.h2o.ai/h2o/latest-stable/h2o-docs/data-science/glm.html
            if algo_name == 'GLM':
                if task_type == 'binomial':
                    base_model = algo_class(family='binomial')
                elif task_type == 'multinomial':
                    base_model = algo_class(family='multinomial')
                else:
                    base_model = algo_class(family='gaussian')
            else:
                base_model = algo_class()

            # Create grid search
            grid = H2OGridSearch(
                model=base_model,
                hyper_params=param_grids,
                search_criteria=search_criteria
            )

            # Train grid
            grid.train(
                x=feature_columns,
                y=target_column,
                training_frame=train_h2o,
                validation_frame=val_h2o
            )

            # Get best model using proper sorting
            sort_metric, descending = self._metric_for_sorting(task_type)

            try:
                sorted_grid = grid.get_grid(sort_by=sort_metric, decreasing=descending)
                best_model_id = sorted_grid.model_ids[0]
                best_model = h2o.get_model(best_model_id)

                logger.info(f"✅ H2O Grid Search completed for {algo_name}")
                logger.info(f"🎯 Best model: {best_model_id}")
                logger.info(f"📊 Total models trained: {len(grid.model_ids)}")

                return best_model, best_model.params

            except Exception as e:
                logger.error(f"❌ Failed to retrieve best model from grid: {e}")
                return None, None

        except Exception as e:
            logger.error(f"❌ H2O Grid Search failed for {algo_name}: {e}")
            # Attempt to reconnect H2O once before falling back
            try:
                self._reconnect_h2o()
            except Exception:
                pass
            return None, None
    
    def _get_search_criteria(self, task_type: str) -> Dict[str, Any]:
        """Get search criteria based on task type"""
        sort_metric, _ = self._metric_for_sorting(task_type)
        
        return {
            'strategy': 'RandomDiscrete',
            'max_models': getattr(self.config, 'max_models_per_algo', 5),
            'max_runtime_secs': getattr(self.config, 'max_runtime_per_algo', 300),
            'seed': getattr(self.config, 'seed', 42),
            'stopping_metric': sort_metric,
            'stopping_tolerance': 0.001,
            'stopping_rounds': 3
        }
    
    def _get_parameter_grids(self, algorithm_name: str, task_type: str = None) -> Dict[str, List]:
        """Get parameter grids for different algorithms"""
        
        grids = {
            'GBM': {
                'ntrees': [50, 100, 150],
                'max_depth': [3, 5, 7],
                'learn_rate': [0.01, 0.1, 0.2],
                'sample_rate': [0.7, 0.8, 0.9],
                'col_sample_rate': [0.7, 0.8, 0.9]
            },
            'DRF': {
                'ntrees': [50, 100, 150],
                'max_depth': [5, 10, 15],
                'sample_rate': [0.632, 0.8, 0.9],
                'col_sample_rate_per_tree': [0.7, 0.8, 0.9],
                'min_rows': [1, 2, 5]
            },
            'GLM': {
                'alpha': [0.0, 0.5, 1.0],
                'lambda_': [0.0, 0.001, 0.01, 0.1]
            },
            'DeepLearning': {
                'hidden': [[50], [100], [50, 50], [100, 100]],
                'epochs': [10, 20, 50],
                'activation': ['Rectifier', 'Tanh'],
                'input_dropout_ratio': [0.0, 0.1, 0.2],
                'hidden_dropout_ratios': [[0.0, 0.0], [0.1, 0.1], [0.2, 0.2]]
            }
        }
        
        return grids.get(algorithm_name, {})
    
    def _fallback_hyperparameter_search(self, algo_class, train_h2o, val_h2o,
                                      feature_columns: List[str], target_column: str,
                                      algo_name: str, task_type: str) -> Tuple[Any, Dict]:
        """Fallback manual hyperparameter search"""
        logger.info(f"🔄 Using fallback manual search for {algo_name}...")

        # Get parameter grid
        param_grids = self._get_parameter_grids(algo_name, task_type)
        if not param_grids:
            logger.warning(f"No parameter grid defined for {algo_name}")
            return None, {}

        best_model = None
        best_score = None
        best_params = {}
        sort_metric, is_higher_better = self._metric_for_sorting(task_type)

        # Try a few random parameter combinations
        for i in range(min(3, 5)):  # Limit to 3 attempts for speed
            try:
                # Sample random parameters
                params = {}
                for param_name, param_values in param_grids.items():
                    params[param_name] = random.choice(param_values)

                # Train model with these parameters
                if algo_name == 'GLM':
                    fam = 'gaussian' if task_type == 'regression' else ('binomial' if task_type == 'binomial' else 'multinomial')
                    model = algo_class(family=fam, **params)
                else:
                    model = algo_class(**params)
                model.train(
                    x=feature_columns,
                    y=target_column,
                    training_frame=train_h2o,
                    validation_frame=val_h2o
                )

                # Get performance
                perf = model.model_performance(val_h2o)

                # Extract metric
                if sort_metric == 'AUC' and hasattr(perf, 'auc'):
                    score = perf.auc()
                elif sort_metric == 'logloss' and hasattr(perf, 'logloss'):
                    score = perf.logloss()
                elif sort_metric == 'RMSE' and hasattr(perf, 'rmse'):
                    score = perf.rmse()
                else:
                    continue

                # Check if this is the best model
                if best_model is None:
                    best_model = model
                    best_score = score
                    best_params = params
                else:
                    if is_higher_better and score > best_score:
                        best_model = model
                        best_score = score
                        best_params = params
                    elif not is_higher_better and score < best_score:
                        best_model = model
                        best_score = score
                        best_params = params

                logger.info(f"📊 Model {i+1}: {sort_metric} = {score:.4f}")

            except Exception as e:
                logger.warning(f"⚠️ Failed to train model {i+1}: {e}")
                continue

        if best_model is not None:
            logger.info(f"✅ Fallback search completed. Best {sort_metric}: {best_score:.4f}")
        else:
            logger.warning(f"⚠️ Fallback search failed for {algo_name}")

        return best_model, best_params
    
    def get_search_summary(self) -> Dict[str, Any]:
        """Get comprehensive summary of hyperparameter search results"""
        
        summary = {
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'total_algorithms_tested': len(self.hyperparameter_results),
            'successful_searches': sum(1 for result in self.hyperparameter_results.values() 
                                     if result.get('model') is not None),
            'algorithm_results': {},
            'search_history': self.search_history,
            'recommendations': []
        }
        
        # Add individual algorithm results
        for algo, result in self.hyperparameter_results.items():
            if result.get('model') is not None:
                summary['algorithm_results'][algo] = {
                    'status': 'successful',
                    'best_params': result.get('best_params', {}),
                    'model_id': getattr(result.get('model'), 'model_id', 'unknown')
                }
            else:
                summary['algorithm_results'][algo] = {
                    'status': 'failed',
                    'reason': result.get('error', 'Unknown error')
                }
        
        # Add recommendations
        if summary['successful_searches'] > 0:
            summary['recommendations'].append("Hyperparameter tuning completed successfully")
        else:
            summary['recommendations'].append("Consider adjusting search parameters or data preprocessing")
        
        return summary
    
    def save_hyperparameter_results(self, output_dir: str) -> bool:
        """Save hyperparameter search results to disk"""
        try:
            import json
            
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            # Save summary
            summary = self.get_search_summary()
            summary_path = output_path / 'hyperparameter_search_summary.json'
            
            with open(summary_path, 'w') as f:
                json.dump(summary, f, indent=2, default=str)
            
            logger.info(f"✅ Hyperparameter results saved to {summary_path}")
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to save hyperparameter results: {e}")
            return False