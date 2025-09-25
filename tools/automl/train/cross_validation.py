#!/usr/bin/env python3
"""
Cross-Validation Module for Enhanced AutoML

This module handles cross-validation functionality including:
- Fold management and data splitting
- CV metrics calculation and aggregation
- CV-based model selection and validation
- Stratified and time-series CV strategies
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Tuple, Optional
from pathlib import Path
import json
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

class CrossValidator:
    """Cross-validation functionality for model training and evaluation"""
    
    def __init__(self, config):
        self.config = config
        self.cv_results = {}
        self.fold_assignments = {}
        self.cv_metrics = {}
        self.cv_strategies = {
            'stratified': self._stratified_cv,
            'random': self._random_cv,
            'time_series': self._time_series_cv
        }
    
    def perform_cross_validation(self, model, train_frame, feature_columns: List[str], 
                                target_column: str, strategy: str = 'stratified') -> Dict[str, Any]:
        """Perform cross-validation using specified strategy"""
        try:
            logger.info(f"🔄 Starting cross-validation with strategy: {strategy}")
            
            # For regression tasks, force random CV (no stratification)
            try:
                is_classification = self._is_classification_task(train_frame, target_column)
            except Exception:
                is_classification = True

            if not is_classification:
                strategy = 'random'
            # Validate strategy
            if strategy not in self.cv_strategies:
                logger.warning(f"⚠️ Unknown CV strategy '{strategy}', using 'stratified'")
                strategy = 'stratified'
            
            # Get CV strategy function
            cv_function = self.cv_strategies[strategy]
            
            # Perform cross-validation
            cv_results = cv_function(model, train_frame, feature_columns, target_column)
            
            # Store results
            self.cv_results[strategy] = cv_results
            
            logger.info(f"✅ Cross-validation completed with {strategy} strategy")
            return cv_results
            
        except Exception as e:
            logger.error(f"❌ Cross-validation failed: {e}")
            return {'error': str(e)}
    
    def _stratified_cv(self, model, train_frame, feature_columns: List[str], 
                       target_column: str) -> Dict[str, Any]:
        """Perform stratified cross-validation"""
        try:
            logger.info(f"📊 Performing stratified cross-validation (nfolds={self.config.nfolds})")
            
            # Determine if classification task
            is_classification = self._is_classification_task(train_frame, target_column)
            
            # Get fold assignments
            fold_assignments = self._get_stratified_fold_assignments(
                train_frame, target_column, self.config.nfolds
            )
            
            # Perform CV
            cv_results = self._execute_cv_folds(
                model, train_frame, feature_columns, target_column, 
                fold_assignments, is_classification
            )
            
            # Add strategy information
            cv_results['strategy'] = 'stratified'
            cv_results['nfolds'] = self.config.nfolds
            
            return cv_results
            
        except Exception as e:
            logger.error(f"❌ Stratified CV failed: {e}")
            return {'error': str(e)}
    
    def _random_cv(self, model, train_frame, feature_columns: List[str], 
                   target_column: str) -> Dict[str, Any]:
        """Perform random cross-validation"""
        try:
            logger.info(f"🎲 Performing random cross-validation (nfolds={self.config.nfolds})")
            
            # Determine if classification task
            is_classification = self._is_classification_task(train_frame, target_column)
            
            # Get random fold assignments
            fold_assignments = self._get_random_fold_assignments(
                train_frame, self.config.nfolds
            )
            
            # Perform CV
            cv_results = self._execute_cv_folds(
                model, train_frame, feature_columns, target_column, 
                fold_assignments, is_classification
            )
            
            # Add strategy information
            cv_results['strategy'] = 'random'
            cv_results['nfolds'] = self.config.nfolds
            
            return cv_results
            
        except Exception as e:
            logger.error(f"❌ Random CV failed: {e}")
            return {'error': str(e)}
    
    def _time_series_cv(self, model, train_frame, feature_columns: List[str], 
                        target_column: str) -> Dict[str, Any]:
        """Perform time-series cross-validation"""
        try:
            logger.info(f"⏰ Performing time-series cross-validation (nfolds={self.config.nfolds})")
            
            # Check if data has time index
            if not self._has_time_index(train_frame):
                logger.warning("⚠️ Data doesn't have time index, falling back to random CV")
                return self._random_cv(model, train_frame, feature_columns, target_column)
            
            # Determine if classification task
            is_classification = self._is_classification_task(train_frame, target_column)
            
            # Get time-series fold assignments
            fold_assignments = self._get_time_series_fold_assignments(
                train_frame, self.config.nfolds
            )
            
            # Perform CV
            cv_results = self._execute_cv_folds(
                model, train_frame, feature_columns, target_column, 
                fold_assignments, is_classification
            )
            
            # Add strategy information
            cv_results['strategy'] = 'time_series'
            cv_results['nfolds'] = self.config.nfolds
            
            return cv_results
            
        except Exception as e:
            logger.error(f"❌ Time-series CV failed: {e}")
            return {'error': str(e)}
    
    def _get_stratified_fold_assignments(self, train_frame, target_column: str, 
                                       nfolds: int) -> List[int]:
        """Get stratified fold assignments for classification tasks"""
        try:
            # Convert to pandas for easier manipulation
            if hasattr(train_frame, 'as_data_frame'):
                train_df = train_frame.as_data_frame()
            else:
                train_df = train_frame
            
            # Get target values
            target_values = train_df[target_column].values
            
            # Use scikit-learn for stratified fold assignment
            from sklearn.model_selection import StratifiedKFold
            
            skf = StratifiedKFold(n_splits=nfolds, shuffle=True, random_state=self.config.seed)
            fold_assignments = []
            
            for train_idx, val_idx in skf.split(train_df, target_values):
                fold_assignments.append((train_idx, val_idx))
            
            logger.info(f"✅ Stratified fold assignments created: {len(fold_assignments)} folds")
            return fold_assignments
            
        except Exception as e:
            logger.error(f"❌ Failed to create stratified fold assignments: {e}")
            # Fallback to random assignment
            return self._get_random_fold_assignments(train_frame, nfolds)
    
    def _get_random_fold_assignments(self, train_frame, nfolds: int) -> List[int]:
        """Get random fold assignments"""
        try:
            # Convert to pandas for easier manipulation
            if hasattr(train_frame, 'as_data_frame'):
                train_df = train_frame.as_data_frame()
            else:
                train_df = train_frame
            
            n_samples = len(train_df)
            
            # Create random fold assignments
            np.random.seed(self.config.seed)
            fold_assignments = []
            
            # Shuffle indices
            indices = np.random.permutation(n_samples)
            
            # Split into folds
            fold_size = n_samples // nfolds
            for i in range(nfolds):
                start_idx = i * fold_size
                end_idx = start_idx + fold_size if i < nfolds - 1 else n_samples
                
                val_indices = indices[start_idx:end_idx]
                train_indices = np.concatenate([
                    indices[:start_idx], 
                    indices[end_idx:]
                ])
                
                fold_assignments.append((train_indices, val_indices))
            
            logger.info(f"✅ Random fold assignments created: {len(fold_assignments)} folds")
            return fold_assignments
            
        except Exception as e:
            logger.error(f"❌ Failed to create random fold assignments: {e}")
            return []
    
    def _get_time_series_fold_assignments(self, train_frame, nfolds: int) -> List[int]:
        """Get time-series fold assignments"""
        try:
            # Convert to pandas for easier manipulation
            if hasattr(train_frame, 'as_data_frame'):
                train_df = train_frame.as_data_frame()
            else:
                train_df = train_frame
            
            n_samples = len(train_df)
            
            # Create time-series fold assignments (expanding window)
            fold_assignments = []
            fold_size = n_samples // nfolds
            
            for i in range(nfolds):
                # Training set: all data up to current fold
                train_end = (i + 1) * fold_size
                train_indices = np.arange(train_end)
                
                # Validation set: current fold
                val_start = train_end
                val_end = min(val_start + fold_size, n_samples)
                val_indices = np.arange(val_start, val_end)
                
                if len(val_indices) > 0:
                    fold_assignments.append((train_indices, val_indices))
            
            logger.info(f"✅ Time-series fold assignments created: {len(fold_assignments)} folds")
            return fold_assignments
            
        except Exception as e:
            logger.error(f"❌ Failed to create time-series fold assignments: {e}")
            # Fallback to random assignment
            return self._get_random_fold_assignments(train_frame, nfolds)
    
    def _execute_cv_folds(self, model, train_frame, feature_columns: List[str], 
                          target_column: str, fold_assignments: List[Tuple], 
                          is_classification: bool) -> Dict[str, Any]:
        """Execute cross-validation across all folds"""
        try:
            logger.info(f"🔄 Executing {len(fold_assignments)} CV folds...")
            
            fold_results = []
            fold_metrics = {}
            
            for fold_idx, (train_indices, val_indices) in enumerate(fold_assignments):
                logger.info(f"  Processing fold {fold_idx + 1}/{len(fold_assignments)}")
                
                try:
                    # Split data for this fold via pandas, then force H2OFrame conversion
                    if hasattr(train_frame, 'as_data_frame'):
                        base_df = train_frame.as_data_frame()
                    else:
                        base_df = train_frame

                    fold_train_df = base_df.iloc[train_indices]
                    fold_val_df = base_df.iloc[val_indices]

                    # Convert to H2OFrame and enforce response type per task
                    import h2o
                    fold_train = h2o.H2OFrame(fold_train_df)
                    fold_val = h2o.H2OFrame(fold_val_df)
                    try:
                        if is_classification:
                            fold_train[target_column] = fold_train[target_column].asfactor()
                            fold_val[target_column] = fold_val[target_column].asfactor()
                        else:
                            fold_train[target_column] = fold_train[target_column].asnumeric()
                            fold_val[target_column] = fold_val[target_column].asnumeric()
                    except Exception as dtype_e:
                        logger.debug(f"CV fold {fold_idx+1}: dtype enforcement skipped: {dtype_e}")

                    # Resolve available feature columns for this fold (H2O can drop unavailable cols)
                    try:
                        fold_cols = list(fold_train.columns) if hasattr(fold_train, 'columns') else []
                    except Exception:
                        fold_cols = []
                    # Intersect features with actually present columns and exclude response
                    fold_features = [c for c in feature_columns if c in fold_cols and c != target_column]
                    if not fold_features:
                        logger.warning(f"    Fold {fold_idx + 1} has no usable predictors after column alignment; skipping fold")
                        continue

                    # Train model on this fold
                    fold_model = self._train_fold_model(model, fold_train, fold_features, target_column)
                    
                    # Evaluate on validation set
                    fold_performance = self._evaluate_fold_model(
                        fold_model, fold_val, feature_columns, target_column, is_classification
                    )
                    
                    # Store fold results
                    fold_result = {
                        'fold_idx': fold_idx,
                        'train_samples': len(train_indices),
                        'val_samples': len(val_indices),
                        'performance': fold_performance,
                        'used_features': fold_features,
                        'model': fold_model
                    }
                    
                    fold_results.append(fold_result)
                    
                    # Aggregate metrics
                    for metric, value in fold_performance.items():
                        if metric not in fold_metrics:
                            fold_metrics[metric] = []
                        fold_metrics[metric].append(value)
                    
                    logger.info(f"    Fold {fold_idx + 1} completed successfully")
                    
                except Exception as e:
                    logger.warning(f"    Fold {fold_idx + 1} failed: {e}")
                    continue
            
            # Calculate aggregated metrics
            aggregated_metrics = self._aggregate_cv_metrics(fold_metrics)
            
            # Prepare CV results
            cv_results = {
                'fold_results': fold_results,
                'aggregated_metrics': aggregated_metrics,
                'fold_assignments': fold_assignments,
                'successful_folds': len(fold_results),
                'total_folds': len(fold_assignments)
            }
            
            logger.info(f"✅ CV execution completed: {len(fold_results)}/{len(fold_assignments)} folds successful")
            return cv_results
            
        except Exception as e:
            logger.error(f"❌ CV execution failed: {e}")
            return {'error': str(e)}
    
    def _train_fold_model(self, base_model, fold_train, feature_columns: List[str], 
                          target_column: str):
        """Train a model on a specific fold"""
        try:
            # Clone the base model for this fold
            if hasattr(base_model, 'clone'):
                fold_model = base_model.clone()
            else:
                # For H2O models, create a new instance
                fold_model = type(base_model)()
            
            # Train the model
            fold_model.train(
                x=feature_columns,
                y=target_column,
                training_frame=fold_train
            )
            
            return fold_model
            
        except Exception as e:
            logger.error(f"❌ Failed to train fold model: {e}")
            raise
    
    def _evaluate_fold_model(self, fold_model, fold_val, feature_columns: List[str], 
                            target_column: str, is_classification: bool) -> Dict[str, float]:
        """Evaluate a model on validation data"""
        try:
            # Get predictions
            predictions = fold_model.predict(fold_val)
            
            # Get performance metrics
            if hasattr(fold_model, 'model_performance'):
                perf = fold_model.model_performance(fold_val)
                metrics = self._extract_performance_metrics(perf, is_classification)
            else:
                # Calculate metrics manually
                metrics = self._calculate_manual_metrics(
                    fold_val, predictions, target_column, is_classification
                )
            
            return metrics
            
        except Exception as e:
            logger.error(f"❌ Failed to evaluate fold model: {e}")
            return {}
    
    def _extract_performance_metrics(self, perf, is_classification: bool) -> Dict[str, float]:
        """Extract performance metrics from H2O performance object"""
        metrics = {}
        
        try:
            if is_classification:
                # Classification metrics
                metric_extractors = {
                    'auc': 'auc',
                    'accuracy': 'accuracy',
                    'precision': 'precision',
                    'recall': 'recall',
                    'f1': 'f1',
                    'logloss': 'logloss'
                }
            else:
                # Regression metrics
                metric_extractors = {
                    'rmse': 'rmse',
                    'mae': 'mae',
                    'r2': 'r2',
                    'mse': 'mse'
                }
            
            for metric_name, perf_method in metric_extractors.items():
                try:
                    if hasattr(perf, perf_method):
                        method = getattr(perf, perf_method)
                        if callable(method):
                            value = method()
                        else:
                            value = method
                        
                        if value is not None and not np.isnan(value):
                            metrics[metric_name] = float(value)
                except Exception as e:
                    logger.debug(f"Could not get {metric_name}: {e}")
            
        except Exception as e:
            logger.error(f"❌ Failed to extract performance metrics: {e}")
        
        return metrics
    
    def _calculate_manual_metrics(self, fold_val, predictions, target_column: str, 
                                 is_classification: bool) -> Dict[str, float]:
        """Calculate metrics manually if H2O performance object is not available"""
        metrics = {}
        
        try:
            # Convert to pandas for calculations
            if hasattr(fold_val, 'as_data_frame'):
                val_df = fold_val.as_data_frame()
            else:
                val_df = fold_val
            
            if hasattr(predictions, 'as_data_frame'):
                pred_df = predictions.as_data_frame()
            else:
                pred_df = predictions
            
            # Get actual and predicted values
            actual = val_df[target_column].values
            predicted = pred_df['predict'].values if 'predict' in pred_df.columns else pred_df.iloc[:, 0].values
            
            if is_classification:
                # Classification metrics
                from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
                
                metrics['accuracy'] = float(accuracy_score(actual, predicted))
                metrics['precision'] = float(precision_score(actual, predicted, average='weighted', zero_division=0))
                metrics['recall'] = float(recall_score(actual, predicted, average='weighted', zero_division=0))
                metrics['f1'] = float(f1_score(actual, predicted, average='weighted', zero_division=0))
            else:
                # Regression metrics
                from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
                
                metrics['mse'] = float(mean_squared_error(actual, predicted))
                metrics['rmse'] = float(np.sqrt(metrics['mse']))
                metrics['mae'] = float(mean_absolute_error(actual, predicted))
                metrics['r2'] = float(r2_score(actual, predicted))
            
        except Exception as e:
            logger.error(f"❌ Failed to calculate manual metrics: {e}")
        
        return metrics
    
    def _aggregate_cv_metrics(self, fold_metrics: Dict[str, List[float]]) -> Dict[str, Dict[str, float]]:
        """Aggregate metrics across all folds"""
        aggregated = {}
        
        try:
            for metric, values in fold_metrics.items():
                if values:
                    values = [v for v in values if v is not None and not np.isnan(v)]
                    if values:
                        aggregated[metric] = {
                            'mean': float(np.mean(values)),
                            'std': float(np.std(values)),
                            'min': float(np.min(values)),
                            'max': float(np.max(values)),
                            'median': float(np.median(values))
                        }
            
            logger.info(f"✅ CV metrics aggregated for {len(aggregated)} metrics")
            
        except Exception as e:
            logger.error(f"❌ Failed to aggregate CV metrics: {e}")
        
        return aggregated
    
    def _is_classification_task(self, train_frame, target_column: str) -> bool:
        """Determine if the task is classification"""
        try:
            # Convert to pandas for easier analysis
            if hasattr(train_frame, 'as_data_frame'):
                train_df = train_frame.as_data_frame()
            else:
                train_df = train_frame
            
            # Check target column type
            target_series = train_df[target_column]
            
            # Check if categorical
            if target_series.dtype == 'object' or target_series.dtype.name == 'category':
                return True
            
            # Check unique values (if few unique values, likely classification)
            unique_count = target_series.nunique()
            if unique_count <= 10:  # Arbitrary threshold
                return True
            
            # Check if values are integers (common for classification)
            if target_series.dtype in ['int64', 'int32']:
                return True
            
            return False
            
        except Exception as e:
            logger.warning(f"Could not determine task type: {e}, defaulting to classification")
            return True
    
    def _has_time_index(self, train_frame) -> bool:
        """Check if data has a time index"""
        try:
            # Convert to pandas for easier analysis
            if hasattr(train_frame, 'as_data_frame'):
                train_df = train_frame.as_data_frame()
            else:
                train_df = train_frame
            
            # Check if index is datetime
            if isinstance(train_df.index, pd.DatetimeIndex):
                return True
            
            # Check if any column looks like a date/time
            for col in train_df.columns:
                if col.lower() in ['date', 'time', 'timestamp', 'datetime']:
                    return True
                if train_df[col].dtype == 'datetime64[ns]':
                    return True
            
            return False
            
        except Exception as e:
            logger.debug(f"Could not check time index: {e}")
            return False
    
    def get_cv_results(self, strategy: str = None) -> Dict[str, Any]:
        """Get cross-validation results"""
        if strategy:
            return self.cv_results.get(strategy, {})
        return self.cv_results
    
    def get_cv_metrics(self, strategy: str = None) -> Dict[str, Any]:
        """Get aggregated CV metrics"""
        cv_results = self.get_cv_results(strategy)
        return cv_results.get('aggregated_metrics', {})
    
    def get_fold_assignments(self, strategy: str = None) -> List[Tuple]:
        """Get fold assignments"""
        cv_results = self.get_cv_results(strategy)
        return cv_results.get('fold_assignments', [])
    
    def save_cv_results(self, output_dir: str, strategy: str = None) -> str:
        """Save cross-validation results to file"""
        try:
            output_path = Path(output_dir) / f"cv_results_{strategy or 'all'}.json"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Prepare results for JSON serialization
            cv_results = self.get_cv_results(strategy)
            
            # Remove non-serializable objects
            serializable_results = {}
            for key, value in cv_results.items():
                if key == 'fold_results':
                    # Clean fold results
                    clean_fold_results = []
                    for fold_result in value:
                        clean_fold_result = {
                            'fold_idx': fold_result['fold_idx'],
                            'train_samples': fold_result['train_samples'],
                            'val_samples': fold_result['val_samples'],
                            'performance': fold_result['performance']
                        }
                        clean_fold_results.append(clean_fold_result)
                    serializable_results[key] = clean_fold_results
                else:
                    serializable_results[key] = value
            
            with open(output_path, 'w') as f:
                json.dump(serializable_results, f, indent=2, default=str)
            
            logger.info(f"✅ CV results saved to: {output_path}")
            return str(output_path)
            
        except Exception as e:
            logger.error(f"❌ Failed to save CV results: {e}")
            return ""
    
    def load_cv_results(self, file_path: str):
        """Load cross-validation results from file"""
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            
            # Restore CV results
            strategy = data.get('strategy', 'unknown')
            self.cv_results[strategy] = data
            
            logger.info(f"✅ CV results loaded from: {file_path}")
            
        except Exception as e:
            logger.error(f"❌ Failed to load CV results: {e}")
    
    def reset_cv_results(self):
        """Reset all cross-validation results"""
        self.cv_results = {}
        self.fold_assignments = {}
        self.cv_metrics = {}
        logger.info("🔄 CV results reset")
    
    def get_cv_summary(self) -> Dict[str, Any]:
        """Get summary of all CV results"""
        summary = {
            'total_strategies': len(self.cv_results),
            'strategies': list(self.cv_results.keys()),
            'total_folds': 0,
            'successful_folds': 0,
            'metrics_available': []
        }
        
        for strategy, results in self.cv_results.items():
            if 'total_folds' in results:
                summary['total_folds'] += results['total_folds']
            if 'successful_folds' in results:
                summary['successful_folds'] += results['successful_folds']
            if 'aggregated_metrics' in results:
                summary['metrics_available'].extend(list(results['aggregated_metrics'].keys()))
        
        # Remove duplicates
        summary['metrics_available'] = list(set(summary['metrics_available']))
        
        return summary 