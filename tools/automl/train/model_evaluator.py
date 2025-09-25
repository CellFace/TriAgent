#!/usr/bin/env python3
"""
Model Evaluator Module for Enhanced AutoML

This module handles comprehensive model evaluation including:
- Performance metrics extraction from H2O models
- Confusion matrix analysis and interpretation
- Regression metrics calculation
- Model performance comparison and ranking
- Detailed model assessment and validation
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
import json
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

class ModelEvaluator:
    """Comprehensive model evaluation and performance analysis"""
    
    def __init__(self, config):
        self.config = config
        self.evaluation_results = {}
        self.performance_metrics = {}
        self.confusion_matrices = {}
        self.model_comparisons = {}

    def _task_hint_from_config(self, target_column: Optional[str]) -> Optional[str]:
        try:
            if hasattr(self.config, 'task_types') and isinstance(self.config.task_types, dict) and target_column:
                hint = self.config.task_types.get(target_column)
                if hint:
                    return str(hint).lower()
            if hasattr(self.config, 'task_type') and self.config.task_type:
                return str(self.config.task_type).lower()
        except Exception:
            pass
        return None
        
    def _to_h2o_frame(self, frame):
        try:
            import h2o
        except Exception:
            return frame
        if frame is not None and hasattr(frame, 'nrows'):
            return frame
        if isinstance(frame, (pd.DataFrame, pd.Series)):
            try:
                import h2o
                return h2o.H2OFrame(frame)
            except Exception:
                return frame
        return frame

    def _to_float(self, val):
        """Return a float if val is a scalar; otherwise None (for lists/tables)."""
        try:
            if val is None:
                return None
            if isinstance(val, (list, tuple, dict)):
                return None
            if hasattr(val, 'shape') or hasattr(val, 'values'):
                return None
            f = float(val)
            if np.isnan(f):
                return None
            return f
        except Exception:
            return None
    def evaluate_model(self, model, test_frame, feature_columns: List[str], 
                      target_column: str) -> Dict[str, Any]:
        """Evaluate a single model comprehensively"""
        try:
            logger.info(f"📊 Evaluating model: {model.model_id}")

            test_frame = self._to_h2o_frame(test_frame)
            # Determine task type
            task_type = self._determine_task_type(model, test_frame, target_column)
            logger.info(f"🧭 Task type resolved to: {task_type}")

            # Get comprehensive performance metrics
            performance_metrics = self._get_comprehensive_performance(
                model, test_frame, target_column, task_type
            )
            
            # Store evaluation results
            model_id = getattr(model, 'model_id', str(model))
            self.evaluation_results[model_id] = {
                'task_type': task_type,
                'performance_metrics': performance_metrics,
                'feature_columns': feature_columns,
                'target_column': target_column,
                'evaluation_timestamp': pd.Timestamp.now().isoformat()
            }
            
            logger.info(f"✅ Model evaluation completed for {model_id}")
            return self.evaluation_results[model_id]
            
        except Exception as e:
            logger.error(f"❌ Model evaluation failed: {e}")
            return {'error': str(e)}
    
    def evaluate_multiple_models(self, models: Dict[str, Any], test_frame, 
                                feature_columns: List[str], target_column: str) -> Dict[str, Any]:
        """Evaluate multiple models and compare performance"""
        try:
            logger.info(f"📊 Evaluating {len(models)} models...")
            
            evaluation_results = {}
            
            for model_id, model_info in models.items():
                try:
                    model = model_info.get('model')
                    if model is not None:
                        result = self.evaluate_model(model, test_frame, feature_columns, target_column)
                        evaluation_results[model_id] = result
                    else:
                        logger.warning(f"⚠️ No model object found for {model_id}")
                        
                except Exception as e:
                    logger.error(f"❌ Failed to evaluate model {model_id}: {e}")
                    evaluation_results[model_id] = {'error': str(e)}
            
            # Compare models
            comparison_results = self._compare_models(evaluation_results)
            
            # Store results
            self.model_comparisons = comparison_results
            
            logger.info(f"✅ Multiple model evaluation completed: {len(evaluation_results)} models")
            return {
                'individual_evaluations': evaluation_results,
                'model_comparison': comparison_results
            }
            
        except Exception as e:
            logger.error(f"❌ Multiple model evaluation failed: {e}")
            return {'error': str(e)}
    
    def _determine_task_type(self, model, test_frame, target_column: str) -> str:
        """Determine task as 'binomial'|'multinomial'|'regression' using H2O metadata first, per docs.
        Order: model._model_json → model.params → H2OFrame column typing → pandas dtype → config hint → default.
        """
        try:
            # 0) Explicit hint from config (highest priority if present)
            hint = self._task_hint_from_config(target_column)
            if hint in ('binomial', 'multinomial', 'classification', 'regression'):
                if hint == 'classification':
                    # If we can differentiate, try to decide between binomial/multinomial
                    try:
                        if test_frame is not None and target_column is not None and hasattr(test_frame, '__getitem__'):
                            col = test_frame[target_column]
                            if hasattr(col, 'nlevels'):
                                nlv = int(col.nlevels()[0])
                                return 'binomial' if nlv == 2 else 'multinomial'
                    except Exception:
                        pass
                    return 'binomial'  # safe default within classification
                return hint

            # 1) Model JSON category (doc-backed)
            try:
                out = getattr(model, '_model_json', {}).get('output', {})
                mc = (out.get('model_category') or '').lower()
                if mc in ('binomial', 'multinomial', 'regression'):
                    return mc
                if mc == 'clustering':  # unsupported here
                    logger.warning('Clustering model detected; treating as regression for metrics gating')
                    return 'regression'
            except Exception:
                pass

            # 2) Model params (GLM family / distribution)
            try:
                params = getattr(model, 'params', {}) or {}
                # Accept both dict-of-dicts and plain dict
                def _value(p):
                    if isinstance(p, dict):
                        return p.get('actual') or p.get('default') or p.get('value') or p
                    return p
                fam = _value(params.get('family'))
                dist = _value(params.get('distribution'))
                for v in (str(fam).lower() if fam else None, str(dist).lower() if dist else None):
                    if not v:
                        continue
                    if v in ('bernoulli', 'binomial'):
                        return 'binomial'
                    if v == 'multinomial':
                        return 'multinomial'
                    if v in ('gaussian', 'poisson', 'gamma', 'tweedie', 'laplace', 'huber'):
                        return 'regression'
            except Exception:
                pass

            # 3) H2OFrame column typing (factor ⇒ classification; numeric ⇒ regression)
            if test_frame is not None and target_column is not None:
                try:
                    col = test_frame[target_column]
                    if hasattr(col, 'isfactor') and bool(col.isfactor()[0]):
                        nlv = int(col.nlevels()[0]) if hasattr(col, 'nlevels') else None
                        if nlv == 2:
                            return 'binomial'
                        return 'multinomial'
                    # If numeric, treat as regression
                    return 'regression'
                except Exception:
                    pass

            # 4) Pandas dtype fallback if available via as_data_frame()
            try:
                if test_frame is not None and hasattr(test_frame, '__getitem__'):
                    col = test_frame[target_column]
                    if hasattr(col, 'as_data_frame'):
                        s = col.as_data_frame()[target_column]
                        if s.dtype == 'object' or getattr(s.dtype, 'name', '') == 'category' or str(s.dtype).startswith('bool'):
                            n = int(getattr(s, 'nunique', lambda **_: 0)(dropna=True)) if hasattr(s, 'nunique') else 0
                            return 'binomial' if n == 2 else 'multinomial'
                        return 'regression'
            except Exception:
                pass

            # 5) Last resort: prefer regression (avoids mis-scoring classification metrics on numeric targets)
            logger.warning("Could not determine task type from model/frame; defaulting to regression")
            return 'regression'
        except Exception as e:
            logger.warning(f"Task type determination failed: {type(e).__name__}: {e}; defaulting to regression")
            return 'regression'
    
    def _is_classification(self, target_values) -> bool:
        """Helper method to determine if target values indicate classification"""
        try:
            # Check if categorical
            if hasattr(target_values, 'dtype'):
                if target_values.dtype == 'object' or target_values.dtype.name == 'category':
                    return True
            
            # Check unique values (if few unique values, likely classification)
            unique_count = len(set(target_values))
            if unique_count <= 10:  # Arbitrary threshold
                return True
            
            # Check if values are integers (common for classification)
            if hasattr(target_values, 'dtype'):
                if target_values.dtype in ['int64', 'int32']:
                    return True
            
            return False
            
        except Exception as e:
            logger.debug(f"Could not determine if target is classification: {e}")
            return True
    
    def _get_comprehensive_performance(self, model, test_frame, target_column: str, 
                                     task_type: str) -> Dict[str, Any]:
        """Get comprehensive performance metrics for a model"""
        try:
            logger.info(f"📊 Extracting comprehensive performance for {model.model_id}")
            test_frame = self._to_h2o_frame(test_frame)
            # Get model performance on test set
            if hasattr(model, 'model_performance'):
                perf = model.model_performance(test_frame)

                if perf is None:
                    logger.warning(f"Performance object is None for {model.model_id}")
                    return {}

                metrics = {}

                # Extract task-specific metrics
                if task_type == 'classification':
                    metrics.update(self._extract_classification_metrics(perf, model, test_frame, target_column))
                else:
                    metrics.update(self._extract_regression_metrics(perf, model, test_frame, target_column))

                # Add common metrics that apply to both task types
                metrics.update(self._extract_common_metrics(perf, model))

                # Add model metadata
                metrics['task_type'] = task_type
                metrics['algorithm'] = getattr(model, 'algo', 'Unknown')
                metrics['model_id'] = model.model_id

                # Log summary of extracted metrics
                if metrics:
                    logger.info(f"✅ Successfully extracted {len(metrics)} metrics for {model.model_id}")
                    logger.debug(f"Metrics: {list(metrics.keys())}")
                else:
                    logger.warning(f"⚠️ No metrics could be extracted for {model.model_id}")

                return metrics
            else:
                logger.warning(f"Model {model.model_id} does not have model_performance method")
                return {}

        except Exception as e:
            logger.error(f"❌ Comprehensive performance extraction failed for {model.model_id}: {e}")
            logger.debug(f"Performance error details: {type(e).__name__}: {str(e)}")
            return {}
    
    def _extract_classification_metrics(self, perf, model, test_frame=None, 
                                      target_column: str = None) -> Dict[str, Any]:
        """Extract comprehensive classification metrics"""
        metrics = {}
        try:
            # Scalar metrics available on binomial/multinomial (when applicable)
            scalar_methods = {
                'auc': 'auc',           # binomial
                'aucpr': 'aucpr',       # binomial
                'logloss': 'logloss',   # both
                'mean_per_class_error': 'mean_per_class_error',
                'gini': 'gini'
            }
            for name, m in scalar_methods.items():
                try:
                    if hasattr(perf, m):
                        val = getattr(perf, m)()
                        f = self._to_float(val)
                        if f is not None:
                            metrics[name] = f
                            logger.debug(f"✅ {name.upper()}: {f}")
                except Exception as e:
                    logger.debug(f"Could not get {name}: {e}")

            # Thresholded metrics that return arrays/tables; take the best or summarize
            thresholded = ['f1', 'f0point5', 'f2', 'accuracy', 'precision', 'recall', 'specificity', 'mcc']
            for name in thresholded:
                try:
                    if hasattr(perf, name):
                        table = getattr(perf, name)()  # list-like of [threshold, metric]
                        # prefer the best value across thresholds
                        best = None
                        try:
                            # H2O returns list of lists [(thr, val)] or similar
                            best = max((row[1] for row in table if isinstance(row, (list, tuple)) and len(row) > 1), default=None)
                        except Exception:
                            best = None
                        if best is not None:
                            f = self._to_float(best)
                            if f is not None:
                                metrics[name] = f
                                logger.debug(f"✅ {name.upper()} (best): {f}")
                except Exception as e:
                    logger.debug(f"Could not get {name}: {e}")

            # Additional metrics that might not be directly available
            metrics.update(self._calculate_additional_classification_metrics(perf, model, test_frame, target_column))

            # Handle GLM models specifically (they often need manual calculation)
            if hasattr(model, 'algo') and model.algo == 'glm':
                metrics.update(self._calculate_glm_classification_metrics(model, test_frame, target_column))

        except Exception as e:
            logger.error(f"Error extracting classification metrics: {e}")
        return metrics
    
    def _extract_regression_metrics(self, perf, model, test_frame=None, 
                                  target_column: str = None) -> Dict[str, Any]:
        """Extract comprehensive regression metrics"""
        metrics = {}
        try:
            # Core regression metrics from H2O performance object
            metric_extractors = {
                'r2': 'r2',
                'mse': 'mse',
                'rmse': 'rmse',
                'rmsle': 'rmsle',
                'mae': 'mae',
                'mape': 'mape',  # Mean Absolute Percentage Error
                'smape': 'smape',  # Symmetric Mean Absolute Percentage Error
                'mean_residual_deviance': 'mean_residual_deviance'
            }
            for metric_name, perf_method in metric_extractors.items():
                try:
                    if hasattr(perf, perf_method):
                        method = getattr(perf, perf_method)
                        if callable(method):
                            val = method()
                        else:
                            val = method
                        f = self._to_float(val)
                        if f is not None:
                            metrics[metric_name] = f
                            logger.debug(f"✅ {metric_name.upper()}: {f}")
                except Exception as e:
                    logger.debug(f"Could not get {metric_name} for {model.model_id}: {e}")

            # Additional regression metrics
            metrics.update(self._calculate_additional_regression_metrics(perf, model, test_frame, target_column))

        except Exception as e:
            logger.error(f"Error extracting regression metrics: {e}")
        return metrics
    
    def _extract_common_metrics(self, perf, model) -> Dict[str, Any]:
        """Extract metrics that are common to both classification and regression"""
        metrics = {}
        try:
            # Common performance metrics
            common_metrics = {
                'nobs': 'nobs',  # Number of observations
                'null_deviance': 'null_deviance',
                'residual_deviance': 'residual_deviance',
                'aic': 'aic',  # Akaike Information Criterion
                'aicc': 'aicc',  # Corrected AIC
                'h2o_rmse': 'rmse',  # H2O's RMSE (might be different from our calculation)
                'h2o_mae': 'mae'   # H2O's MAE (might be different from our calculation)
            }
            for metric_name, perf_method in common_metrics.items():
                try:
                    if hasattr(perf, perf_method):
                        method = getattr(perf, perf_method)
                        if callable(method):
                            val = method()
                        else:
                            val = method
                        f = self._to_float(val)
                        if f is not None:
                            metrics[metric_name] = f
                            logger.debug(f"✅ {metric_name.upper()}: {f}")
                except Exception as e:
                    logger.debug(f"Could not get {metric_name} for {model.model_id}: {e}")
        except Exception as e:
            logger.error(f"Error extracting common metrics: {e}")
        return metrics
    
    def _calculate_additional_classification_metrics(self, perf, model, test_frame=None, 
                                                   target_column: str = None) -> Dict[str, Any]:
        """Calculate additional classification metrics not directly available from H2O"""
        metrics = {}
        try:
            test_frame = self._to_h2o_frame(test_frame)
            # Try to get confusion matrix for additional calculations
            if hasattr(perf, 'confusion_matrix'):
                try:
                    cm = perf.confusion_matrix()
                    cm_df = None
                    if hasattr(cm, 'as_data_frame'):
                        cm_df = cm.as_data_frame()
                    elif hasattr(cm, 'table') and hasattr(cm.table, 'as_data_frame'):
                        cm_df = cm.table.as_data_frame()
                    if isinstance(cm_df, pd.DataFrame) and not cm_df.empty:
                        metrics.update(self._calculate_metrics_from_confusion_matrix(cm_df.values))
                except Exception as e:
                    logger.debug(f"Could not get confusion matrix: {e}")

            # Calculate additional metrics from predictions if test frame available
            if test_frame is not None and target_column is not None:
                try:
                    predictions = model.predict(test_frame)
                    if predictions is not None and hasattr(predictions, 'as_data_frame'):
                        pred_df = predictions.as_data_frame()
                        if isinstance(pred_df, pd.DataFrame) and 'predict' in pred_df.columns:
                            metrics.update(self._calculate_metrics_from_predictions(pred_df, test_frame, target_column))
                except Exception as e:
                    logger.debug(f"Could not calculate metrics from predictions: {e}")
        except Exception as e:
            logger.error(f"Error calculating additional classification metrics: {e}")
        return metrics
    
    def _calculate_additional_regression_metrics(self, perf, model, test_frame=None, 
                                               target_column: str = None) -> Dict[str, Any]:
        """Calculate additional regression metrics not directly available from H2O"""
        metrics = {}
        try:
            test_frame = self._to_h2o_frame(test_frame)
            # Calculate additional regression metrics from predictions if test frame available
            if test_frame is not None and target_column is not None:
                try:
                    predictions = model.predict(test_frame)
                    if predictions is not None and hasattr(predictions, 'as_data_frame'):
                        pred_df = predictions.as_data_frame()
                        if 'predict' in pred_df.columns:
                            metrics.update(self._calculate_regression_metrics_from_predictions(pred_df, test_frame, target_column))
                except Exception as e:
                    logger.debug(f"Error calculating regression metrics from predictions: {e}")
        except Exception as e:
            logger.error(f"Error calculating additional regression metrics: {e}")
        return metrics
    
    def _calculate_metrics_from_confusion_matrix(self, cm) -> Dict[str, Any]:
        """Calculate metrics from confusion matrix"""
        metrics = {}
        try:
            cm_array = None
            if isinstance(cm, pd.DataFrame):
                cm_array = cm.select_dtypes(include=[np.number]).values
            elif hasattr(cm, 'values'):
                cm_array = np.asarray(cm.values)
            else:
                cm_array = np.asarray(cm)

            if cm_array is not None and len(cm_array) > 0 and len(cm_array[0]) > 0:
                # Calculate accuracy
                total = sum(sum(row) for row in cm_array)
                correct = sum(cm_array[i][i] for i in range(min(len(cm_array), len(cm_array[0]))))
                if total > 0:
                    accuracy = correct / total
                    metrics['accuracy_from_cm'] = float(accuracy)

                    # For binary classification, calculate additional metrics
                    if len(cm_array) == 2 and len(cm_array[0]) == 2:
                        tp = float(cm_array[0][0])
                        fp = float(cm_array[0][1])
                        fn = float(cm_array[1][0])
                        tn = float(cm_array[1][1])

                        # Precision, Recall, F1
                        if (tp + fp) > 0:
                            metrics['precision_from_cm'] = float(tp / (tp + fp))
                        if (tp + fn) > 0:
                            metrics['recall_from_cm'] = float(tp / (tp + fn))

                        if 'precision_from_cm' in metrics and 'recall_from_cm' in metrics:
                            p, r = metrics['precision_from_cm'], metrics['recall_from_cm']
                            if (p + r) > 0:
                                metrics['f1_from_cm'] = float(2 * p * r / (p + r))

                        # Specificity
                        if (tn + fp) > 0:
                            metrics['specificity_from_cm'] = float(tn / (tn + fp))

                        # Balanced Accuracy
                        if 'recall_from_cm' in metrics and 'specificity_from_cm' in metrics:
                            metrics['balanced_accuracy'] = float((metrics['recall_from_cm'] + metrics['specificity_from_cm']) / 2)
        except Exception as e:
            logger.debug(f"Error calculating metrics from confusion matrix: {e}")
        return metrics
    
    def _calculate_metrics_from_predictions(self, pred_df, test_frame, target_column: str) -> Dict[str, Any]:
        """Calculate classification metrics from predictions"""
        metrics = {}
        try:
            test_frame = self._to_h2o_frame(test_frame)
            if 'predict' in pred_df.columns:
                pred_classes = pred_df['predict'].values
                actual_df = test_frame[target_column].as_data_frame()
                actual_values = actual_df[target_column].values

                # Calculate accuracy
                correct_predictions = sum(1 for pred, actual in zip(pred_classes, actual_values) if pred == actual)
                total_predictions = len(pred_classes)

                if total_predictions > 0:
                    accuracy = correct_predictions / total_predictions
                    metrics['accuracy_from_pred'] = float(accuracy)

                    # For binary classification, calculate additional metrics
                    unique_values = list(set(actual_values))
                    if len(unique_values) == 2:
                        positive_class = sorted(unique_values)[1]
                        actual_binary = [1 if val == positive_class else 0 for val in actual_values]
                        pred_binary = [1 if val == positive_class else 0 for val in pred_classes]

                        # Calculate TP, FP, FN, TN
                        tp = sum(1 for pred, actual in zip(pred_binary, actual_binary) if pred == 1 and actual == 1)
                        fp = sum(1 for pred, actual in zip(pred_binary, actual_binary) if pred == 1 and actual == 0)
                        fn = sum(1 for pred, actual in zip(pred_binary, actual_binary) if pred == 0 and actual == 1)
                        tn = sum(1 for pred, actual in zip(pred_binary, actual_binary) if pred == 0 and actual == 0)

                        # Calculate metrics
                        if (tp + fp) > 0:
                            metrics['precision_from_pred'] = float(tp / (tp + fp))
                        if (tp + fn) > 0:
                            metrics['recall_from_pred'] = float(tp / (tp + fn))

                        if 'precision_from_pred' in metrics and 'recall_from_pred' in metrics:
                            p, r = metrics['precision_from_pred'], metrics['recall_from_pred']
                            if (p + r) > 0:
                                metrics['f1_from_pred'] = float(2 * p * r / (p + r))

                        # Matthews Correlation Coefficient
                        denominator = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
                        if denominator > 0:
                            mcc = (tp * tn - fp * fn) / denominator
                            metrics['mcc_from_pred'] = float(mcc)
        except Exception as e:
            logger.debug(f"Error calculating metrics from predictions: {e}")
        return metrics
    
    def _calculate_regression_metrics_from_predictions(self, pred_df, test_frame, target_column: str) -> Dict[str, Any]:
        """Calculate regression metrics from predictions"""
        metrics = {}
        try:
            test_frame = self._to_h2o_frame(test_frame)
            if 'predict' in pred_df.columns:
                pred_values = pred_df['predict'].values
                actual_df = test_frame[target_column].as_data_frame()
                actual_values = actual_df[target_column].values

                # Convert to numpy arrays for calculations
                pred_array = np.array(pred_values, dtype=float)
                actual_array = np.array(actual_values, dtype=float)

                # Remove any NaN values
                valid_mask = ~(np.isnan(pred_array) | np.isnan(actual_array))
                if np.sum(valid_mask) > 0:
                    pred_clean = pred_array[valid_mask]
                    actual_clean = actual_array[valid_mask]

                    # Calculate additional regression metrics
                    residuals = actual_clean - pred_clean

                    # Mean Absolute Error
                    mae = np.mean(np.abs(residuals))
                    metrics['mae_from_pred'] = float(mae)

                    # Root Mean Squared Error
                    rmse = np.sqrt(np.mean(residuals ** 2))
                    metrics['rmse_from_pred'] = float(rmse)

                    # Mean Squared Error
                    mse = np.mean(residuals ** 2)
                    metrics['mse_from_pred'] = float(mse)

                    # R-squared
                    ss_res = np.sum(residuals ** 2)
                    ss_tot = np.sum((actual_clean - np.mean(actual_clean)) ** 2)
                    if ss_tot > 0:
                        r2 = 1 - (ss_res / ss_tot)
                        metrics['r2_from_pred'] = float(r2)

                    # Mean Absolute Percentage Error
                    if np.all(actual_clean != 0):
                        mape = np.mean(np.abs(residuals / actual_clean)) * 100
                        metrics['mape_from_pred'] = float(mape)

                    # Symmetric Mean Absolute Percentage Error
                    if np.all(actual_clean != 0):
                        smape = 2.0 * np.mean(np.abs(residuals) / (np.abs(actual_clean) + np.abs(pred_clean))) * 100
                        metrics['smape_from_pred'] = float(smape)
        except Exception as e:
            logger.debug(f"Error calculating regression metrics from predictions: {e}")
        return metrics
    
    def _calculate_glm_classification_metrics(self, model, test_frame, target_column: str) -> Dict[str, Any]:
        """Calculate classification metrics specifically for GLM models"""
        metrics = {}
        
        try:
            if test_frame is not None and target_column is not None:
                predictions = model.predict(test_frame)
                if predictions is not None and hasattr(predictions, 'as_data_frame'):
                    pred_df = predictions.as_data_frame()
                    if 'predict' in pred_df.columns:
                        # Use the prediction-based calculation
                        pred_metrics = self._calculate_metrics_from_predictions(pred_df, test_frame, target_column)
                        metrics.update(pred_metrics)
                        
                        # Add GLM-specific metrics
                        if hasattr(model, 'params'):
                            params = model.params
                            if 'family' in params:
                                metrics['glm_family'] = params['family']
                            if 'link' in params:
                                metrics['glm_link'] = params['link']
        
        except Exception as e:
            logger.debug(f"Error calculating GLM classification metrics: {e}")
        
        return metrics
    
    def _compare_models(self, evaluation_results: Dict[str, Any]) -> Dict[str, Any]:
        """Compare performance across multiple models"""
        try:
            logger.info("📊 Comparing model performance...")
            
            comparison = {
                'model_rankings': {},
                'best_models': {},
                'performance_summary': {},
                'comparison_metrics': []
            }
            
            # Group models by task type
            classification_models = {}
            regression_models = {}
            
            for model_id, result in evaluation_results.items():
                if 'error' in result:
                    continue
                    
                task_type = result.get('task_type', 'unknown')
                metrics = result.get('performance_metrics', {})
                
                if task_type == 'classification':
                    classification_models[model_id] = metrics
                elif task_type == 'regression':
                    regression_models[model_id] = metrics
            
            # Rank classification models
            if classification_models:
                comparison['model_rankings']['classification'] = self._rank_classification_models(classification_models)
                comparison['best_models']['classification'] = self._get_best_classification_model(classification_models)
            
            # Rank regression models
            if regression_models:
                comparison['model_rankings']['regression'] = self._rank_regression_models(regression_models)
                comparison['best_models']['regression'] = self._get_best_regression_model(regression_models)
            
            # Generate performance summary
            comparison['performance_summary'] = self._generate_performance_summary(evaluation_results)
            
            logger.info("✅ Model comparison completed")
            return comparison
            
        except Exception as e:
            logger.error(f"❌ Model comparison failed: {e}")
            return {'error': str(e)}
    
    def _rank_classification_models(self, classification_models: Dict[str, Dict]) -> List[Tuple[str, float]]:
        """Rank classification models by performance"""
        try:
            rankings = []
            
            for model_id, metrics in classification_models.items():
                # Calculate composite score (prioritize AUC, then F1, then accuracy)
                score = 0.0
                
                if 'auc' in metrics:
                    score += metrics['auc'] * 0.4  # 40% weight
                if 'f1' in metrics:
                    score += metrics['f1'] * 0.3   # 30% weight
                if 'accuracy' in metrics:
                    score += metrics['accuracy'] * 0.2  # 20% weight
                if 'precision' in metrics:
                    score += metrics['precision'] * 0.1  # 10% weight
                
                rankings.append((model_id, score))
            
            # Sort by score (descending)
            rankings.sort(key=lambda x: x[1], reverse=True)
            
            return rankings
            
        except Exception as e:
            logger.error(f"❌ Failed to rank classification models: {e}")
            return []
    
    def _rank_regression_models(self, regression_models: Dict[str, Dict]) -> List[Tuple[str, float]]:
        """Rank regression models by performance"""
        try:
            rankings = []
            
            for model_id, metrics in regression_models.items():
                # Calculate composite score (prioritize R², then negative RMSE, then negative MAE)
                score = 0.0
                
                if 'r2' in metrics:
                    score += metrics['r2'] * 0.5  # 50% weight
                if 'rmse' in metrics:
                    score -= metrics['rmse'] * 0.3  # 30% weight (negative because lower is better)
                if 'mae' in metrics:
                    score -= metrics['mae'] * 0.2   # 20% weight (negative because lower is better)
                
                rankings.append((model_id, score))
            
            # Sort by score (descending)
            rankings.sort(key=lambda x: x[1], reverse=True)
            
            return rankings
            
        except Exception as e:
            logger.error(f"❌ Failed to rank regression models: {e}")
            return []
    
    def _get_best_classification_model(self, classification_models: Dict[str, Dict]) -> str:
        """Get the best classification model ID"""
        rankings = self._rank_classification_models(classification_models)
        return rankings[0][0] if rankings else None
    
    def _get_best_regression_model(self, regression_models: Dict[str, Dict]) -> str:
        """Get the best regression model ID"""
        rankings = self._rank_regression_models(regression_models)
        return rankings[0][0] if rankings else None
    
    def _generate_performance_summary(self, evaluation_results: Dict[str, Any]) -> Dict[str, Any]:
        """Generate summary of all model performances"""
        try:
            summary = {
                'total_models': len(evaluation_results),
                'classification_models': 0,
                'regression_models': 0,
                'successful_evaluations': 0,
                'failed_evaluations': 0,
                'available_metrics': set()
            }
            
            for model_id, result in evaluation_results.items():
                if 'error' in result:
                    summary['failed_evaluations'] += 1
                    continue
                
                summary['successful_evaluations'] += 1
                
                task_type = result.get('task_type', 'unknown')
                if task_type == 'classification':
                    summary['classification_models'] += 1
                elif task_type == 'regression':
                    summary['regression_models'] += 1
                
                metrics = result.get('performance_metrics', {})
                summary['available_metrics'].update(metrics.keys())
            
            # Convert set to list for JSON serialization
            summary['available_metrics'] = list(summary['available_metrics'])
            
            return summary
            
        except Exception as e:
            logger.error(f"❌ Failed to generate performance summary: {e}")
            return {}
    
    def get_evaluation_results(self, model_id: str = None) -> Dict[str, Any]:
        """Get evaluation results"""
        if model_id:
            return self.evaluation_results.get(model_id, {})
        return self.evaluation_results
    
    def get_model_comparison(self) -> Dict[str, Any]:
        """Get model comparison results"""
        return self.model_comparisons
    
    def get_best_model_by_task(self, task_type: str) -> str:
        """Get the best model ID for a specific task type"""
        if task_type == 'classification':
            return self.model_comparisons.get('best_models', {}).get('classification')
        elif task_type == 'regression':
            return self.model_comparisons.get('best_models', {}).get('regression')
        return None
    
    def save_evaluation_results(self, output_dir: str) -> str:
        """Save evaluation results to file"""
        try:
            output_path = Path(output_dir) / "evaluation_results.json"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Prepare results for JSON serialization
            save_data = {
                'evaluation_results': self.evaluation_results,
                'model_comparisons': self.model_comparisons,
                'generated_at': pd.Timestamp.now().isoformat()
            }
            
            with open(output_path, 'w') as f:
                json.dump(save_data, f, indent=2, default=str)
            
            logger.info(f"✅ Evaluation results saved to: {output_path}")
            return str(output_path)
            
        except Exception as e:
            logger.error(f"❌ Failed to save evaluation results: {e}")
            return ""
    
    def load_evaluation_results(self, file_path: str):
        """Load evaluation results from file"""
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            
            # Restore evaluation results
            self.evaluation_results = data.get('evaluation_results', {})
            self.model_comparisons = data.get('model_comparisons', {})
            
            logger.info(f"✅ Evaluation results loaded from: {file_path}")
            
        except Exception as e:
            logger.error(f"❌ Failed to load evaluation results: {e}")
    
    def reset_evaluation_results(self):
        """Reset all evaluation results"""
        self.evaluation_results = {}
        self.performance_metrics = {}
        self.confusion_matrices = {}
        self.model_comparisons = {}
        logger.info("🔄 Evaluation results reset") 