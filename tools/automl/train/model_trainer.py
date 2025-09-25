#!/usr/bin/env python3
"""
Model Trainer Module for Enhanced AutoML

- Uses H2OAutoML with a leaderboard_frame (test set) so leaderboard metrics are comparable
- Retrieves *every* model via h2o.get_model(model_id) (works in H2O 3.46.x)
- Scores each model on the provided test_frame to extract consistent metrics
- Robust categorical detection before H2O conversion (no H2O column nunique())
- Uses h2o.automl.get_leaderboard(..., extra_columns="ALL") for timing columns
"""

import logging
import time
import warnings
from typing import Dict, List, Any, Optional
from pathlib import Path
import json
import pandas as pd
import numpy as np

# Suppress warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

class ModelTrainer:
    """Core model training functionality for H2O algorithms"""

    def __init__(self, config, performance_logger=None):
        self.config = config
        self.performance_logger = performance_logger
        self.aml = None
        self.leaderboard = None       # H2OFrame with extra columns
        self.all_models: Dict[str, Dict[str, Any]] = {}
        self.training_history: Dict[str, Any] = {}
        self.training_start_time: Optional[float] = None
        self.training_end_time: Optional[float] = None
        self._feature_columns_cache: List[str] = []
        self._target_column_cache: Optional[str] = None

    # ----------------------------
    # Connection & Retry Helpers
    # ----------------------------
    def _ensure_h2o_connection(self) -> bool:
        """Ensure we have an active H2O connection; reconnect if needed.

        Doc basis:
        - h2o.init() connects to / starts local H2O (recommended default)
        - h2o.connect(url=...) for remote servers
        """
        try:
            import h2o
            try:
                # Prefer high-level connection check
                conn = h2o.connection()
                if conn is not None:
                    return True
            except Exception:
                pass

            # Optional remote connection if provided in config
            url = getattr(self.config, 'h2o_url', None)
            ip = getattr(self.config, 'h2o_ip', None)
            port = getattr(self.config, 'h2o_port', None)
            https = getattr(self.config, 'h2o_https', None)
            if url or ip or port:
                try:
                    h2o.connect(url=url, ip=ip, port=port, https=https)
                    return True
                except Exception:
                    # fall back to init
                    pass

            # (Re)initialize local H2O if connection missing
            try:
                h2o.init(
                    max_mem_size=getattr(self.config, 'max_mem_size', None),
                    nthreads=getattr(self.config, 'nthreads', None),
                    port=getattr(self.config, 'port', None),
                    strict_version_check=False
                )
            except Exception:
                # As a fallback, let H2O choose a free port automatically
                h2o.init(
                    max_mem_size=getattr(self.config, 'max_mem_size', None),
                    nthreads=getattr(self.config, 'nthreads', None),
                    port=None,
                    strict_version_check=False
                )
            return True
        except Exception as e:
            logger.error(f"❌ H2O connection/initialization failed: {type(e).__name__}: {e}")
            return False
    def _safe_model_performance(self, model, frame, retries: int = None, wait: float = None):
        """Call model.model_performance(frame) with basic retry & reconnection."""
        import time
        try:
            import h2o
            fr = frame
            if isinstance(fr, pd.DataFrame):
                fr = h2o.H2OFrame(fr)
        except Exception:
            fr = frame

        if retries is None:
            retries = int(getattr(self.config, 'eval_retries', 2) or 2)
        if wait is None:
            wait = float(getattr(self.config, 'eval_retry_wait', 1.5) or 1.5)

        last_exc = None
        for attempt in range(retries + 1):
            try:
                return model.model_performance(fr)
            except Exception as e:
                last_exc = e
                logger.debug(f"model_performance attempt {attempt+1} failed: {type(e).__name__}: {e}")
                self._ensure_h2o_connection()
                time.sleep(wait)
        logger.error(f"❌ model_performance failed after {retries+1} attempts: {type(last_exc).__name__}: {last_exc}")
        return None

    def _safe_automl_training(self, aml, train_frame, val_frame, leaderboard_frame, 
                              feature_columns, target_column, retries: int = 2, wait: float = 2.0):
        """Call aml.train(...) with basic retry and reconnection.

        Doc basis:
        - aml.train() can fail if connection drops during training
        - Retry with reconnection attempts to handle transient failures
        """
        import time
        
        last_exc = None
        for attempt in range(retries + 1):
            try:
                aml.train(
                    x=feature_columns,
                    y=target_column,
                    training_frame=train_frame,
                    validation_frame=val_frame,
                    leaderboard_frame=leaderboard_frame
                )
                return aml
            except Exception as e:
                last_exc = e
                logger.debug(f"AutoML training attempt {attempt+1} failed: {type(e).__name__}: {e}")
                
                # Try to recover connection
                if attempt < retries:
                    self._ensure_h2o_connection()
                    time.sleep(wait)
                
        # All attempts failed
        raise last_exc

    def _validate_training_frames(self, train_frame, val_frame, leaderboard_frame, target_column):
        """Validate that all frames contain the response column before training.

        Doc basis:
        - H2O requires the response column to be present in training data
        - Missing response column causes training to fail with unclear errors
        """
        frames_to_check = [
            ("training", train_frame),
            ("validation", val_frame) if val_frame is not None else None,
            ("leaderboard", leaderboard_frame) if leaderboard_frame is not None else None
        ]
        
        for frame_name, frame in frames_to_check:
            if frame is None:
                continue
                
            try:
                has_resp = False
                if hasattr(frame, 'columns') and frame.columns is not None:
                    has_resp = (target_column in list(frame.columns))
                elif hasattr(frame, 'names') and frame.names is not None:
                    has_resp = (target_column in list(frame.names))
                elif hasattr(frame, 'col_names') and frame.col_names is not None:
                    has_resp = (target_column in list(frame.col_names))
                
                if not has_resp:
                    raise ValueError(f"Frame '{frame_name}' missing response column '{target_column}'. Cannot proceed with training.")
                    
            except Exception as e:
                logger.error(f"❌ Frame validation failed for {frame_name}: {type(e).__name__}: {e}")
                raise

    def _cluster_health_check(self) -> bool:
        """Log a lightweight cluster status snapshot and return True if reachable.
        Uses documented inspection utilities; if the check fails, attempts a reconnect.
        """
        try:
            import h2o
            # Quick connectivity & status print (doc: Starting H2O and Inspecting the Cluster)
            try:
                # Prefer the programmatic object if available
                cl = h2o.cluster()
                # Some H2O builds provide show_status; fall back to cluster_info otherwise
                if hasattr(cl, 'show_status'):
                    cl.show_status(True)
                else:
                    h2o.cluster_info()
            except Exception:
                h2o.cluster_info()
            # Touch DKV to ensure responsiveness
            _ = h2o.ls()
            return True
        except Exception as e:
            logger.warning(f"⚠️ Cluster health check failed: {type(e).__name__}: {e}")
            # Try to reconnect once
            ok = self._ensure_h2o_connection()
            return bool(ok)

    def _attempt_cluster_recovery(self, hard_restart: bool = False) -> bool:
        """Attempt to recover an unhealthy cluster.
        - If hard_restart, try a best-effort shutdown then re-init.
        - Otherwise, just re-init the client connection.
        """
        try:
            import h2o, time
            if hard_restart:
                try:
                    cl = h2o.cluster()
                    if hasattr(cl, 'shutdown'):
                        logger.warning("🧹 Attempting hard cluster restart via shutdown() …")
                        cl.shutdown()
                        time.sleep(3.0)
                except Exception as se:
                    logger.debug(f"Shutdown attempt warning: {se}")
            # Re-init/connect (prefer new free port if explicit reconnect fails)
            ok = self._ensure_h2o_connection()
            if not ok:
                try:
                    h2o.init(
                        max_mem_size=getattr(self.config, 'max_mem_size', None),
                        nthreads=getattr(self.config, 'nthreads', None),
                        port=None,
                        strict_version_check=False
                    )
                    ok = True
                except Exception as ie:
                    logger.warning(f"Fallback init on random port failed: {ie}")
            return bool(ok)
        except Exception as e:
            logger.error(f"❌ Cluster recovery failed: {type(e).__name__}: {e}")
            return False

    # ----------------------------
    # Post-phase cleanup hook
    # ----------------------------
    def _post_phase_cleanup(self, train_h2o=None, valid_h2o=None, test_h2o=None) -> bool:
        """Free H2O cluster memory after a phase.
        - Removes the AutoML object and all models on the leaderboard (best-effort).
        - Optionally removes train/valid/test frames if config.cleanup_remove_frames is True.
        - Returns True if any cleanup was attempted.

        Best practice notes (docs & community):
        - Use `h2o.remove(obj)` to delete specific models/frames; use `h2o.remove_all()` for a full purge
          (dangerous in multi-run pipelines). See Python API `h2o.remove`/`h2o.remove_all`. 
        """
        try:
            import h2o
            attempted = False

            # Remove AutoML object
            try:
                if self.aml is not None:
                    h2o.remove(self.aml)
                    attempted = True
            except Exception as e:
                logger.debug(f"Cleanup warning (remove aml): {e}")

            # Remove models listed on the leaderboard
            try:
                if self.leaderboard is not None:
                    lb_df = self.leaderboard.as_data_frame()
                    for mid in lb_df.get('model_id', []):
                        try:
                            mdl = h2o.get_model(mid)
                            if mdl is not None:
                                h2o.remove(mdl)
                                attempted = True
                        except Exception as me:
                            logger.debug(f"Cleanup warning (remove model {mid}): {me}")
            except Exception as e:
                logger.debug(f"Cleanup warning (leaderboard traversal): {e}")

            # Optionally remove frames
            if getattr(self.config, 'cleanup_remove_frames', False):
                for nm, fr in (('train', train_h2o), ('valid', valid_h2o), ('test', test_h2o)):
                    try:
                        if fr is not None:
                            h2o.remove(fr)
                            attempted = True
                    except Exception as fe:
                        logger.debug(f"Cleanup warning (remove {nm} frame): {fe}")

            return attempted
        except Exception as e:
            logger.debug(f"Cleanup skipped: {e}")
            return False

    # ----------------------------
    # Public API
    # ----------------------------
    def train_automl(
        self,
        train_frame,
        val_frame,
        test_frame,
        feature_columns: List[str],
        target_column: str,
        hyperparameter_results: Dict = None
    ) -> Dict[str, Any]:
        """Train models using H2O AutoML and extract consistent metrics."""
        try:
            logger.info("🚀 Starting H2O AutoML training...")
            self.training_start_time = time.time()
            self._feature_columns_cache = list(feature_columns)
            self._target_column_cache = target_column

            # Ensure H2O backend is reachable
            if not self._ensure_h2o_connection():
                raise RuntimeError("H2O cluster initialization failed. Cannot proceed with training.")

            # Convert pandas → H2O (robust categorical handling)
            train_h2o = self._convert_to_h2o_frame(train_frame, target_column)
            valid_h2o = self._convert_to_h2o_frame(val_frame, target_column) if val_frame is not None else None
            test_h2o  = self._convert_to_h2o_frame(test_frame, target_column) if test_frame is not None else None

            # Validate that all frames contain the response column
            self._validate_training_frames(train_h2o, valid_h2o, test_h2o, target_column)

            # Cluster health gate (helps when running heavy phases back-to-back)
            if not self._cluster_health_check():
                logger.warning("⚠️ Cluster appears unhealthy pre-training; attempting recovery …")
                if not self._attempt_cluster_recovery(hard_restart=getattr(self.config, 'hard_restart_on_unhealthy', False)):
                    raise RuntimeError("Cluster is unreachable/unhealthy before training and recovery failed.")

            # Prepare AutoML params
            automl_params = self._prepare_automl_parameters(hyperparameter_results)

            # Train AutoML; use leaderboard_frame so leaderboard metrics are scored on the same frame
            self.aml = self._execute_automl_training(
                train_frame=train_h2o,
                val_frame=valid_h2o,
                leaderboard_frame=test_h2o,
                feature_columns=feature_columns,
                target_column=target_column,
                automl_params=automl_params
            )

            # Extract results (fetch models via h2o.get_model and score on test_h2o)
            training_results = self._extract_training_results(
                aml=self.aml,
                test_frame=test_h2o,
                feature_columns=feature_columns,
                target_column=target_column
            )

            # Update history
            self._update_training_history(training_results)

            self.training_end_time = time.time()
            training_results['execution_time'] = self.training_end_time - self.training_start_time
            logger.info(f"✅ AutoML training completed in {training_results['execution_time']:.2f} seconds")
            # Optional post-phase cleanup to stabilize back-to-back runs
            if getattr(self.config, 'cleanup_between_phases', False):
                did_cleanup = self._post_phase_cleanup(train_h2o, valid_h2o, test_h2o)
                if did_cleanup:
                    logger.info("🧹 Post-phase cleanup completed (models/frames removed)")
            return training_results

        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            logger.error(f"❌ AutoML training failed: {err}")
            return {'error': err, 'execution_time': 0}

    def get_leaderboard(self):
        if self.leaderboard is None:
            raise RuntimeError("Training not completed yet")
        return self.leaderboard

    def get_best_model(self):
        if self.aml is None:
            raise RuntimeError("Training not completed yet")
        return self.aml.leader

    def get_all_models(self) -> Dict[str, Any]:
        return self.all_models.copy()

    def get_training_summary(self) -> Dict[str, Any]:
        return self._generate_training_summary()

    def get_training_history(self) -> Dict[str, Any]:
        return self.training_history.copy()

    def save_training_results(self, output_dir: str) -> str:
        """Save compact training summary/history to JSON."""
        try:
            output_path = Path(output_dir) / "training_results.json"
            output_path.parent.mkdir(parents=True, exist_ok=True)

            save_data = {
                'training_summary': self._generate_training_summary(),
                'training_history': self.training_history,
                'feature_columns': self._feature_columns_cache,
                'target_column': self._target_column_cache or '',
                'total_models': len(self.all_models),
                'execution_time': (self.training_end_time - self.training_start_time) if (self.training_start_time and self.training_end_time) else 0,
                'generated_at': time.strftime('%Y-%m-%d %H:%M:%S')
            }

            with open(output_path, 'w') as f:
                json.dump(save_data, f, indent=2, default=str)

            logger.info(f"✅ Training results saved to: {output_path}")
            return str(output_path)
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            logger.exception(f"❌ Failed to save training results: {err}")
            return ""

    def load_training_results(self, file_path: str):
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            self.training_history = data.get('training_history', {})
            logger.info(f"✅ Training results loaded from: {file_path}")
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            logger.exception(f"❌ Failed to load training results: {err}")

    def reset_training_results(self):
        self.aml = None
        self.leaderboard = None
        self.all_models = {}
        self.training_history = {}
        self.training_start_time = None
        self.training_end_time = None
        self._feature_columns_cache = []
        self._target_column_cache = None
        logger.info("🔄 Training results reset")

    # ----------------------------
    # Internals
    # ----------------------------
    def _convert_to_h2o_frame(self, df: pd.DataFrame, target_column: Optional[str] = None):
        """Convert pandas DataFrame to H2OFrame with safe categorical handling.

        H2O-3 treats enum/factor response as classification and numeric as regression. Force the
        target to factor when it's a small-set integer code (e.g. 0/1/2/3).
        """
        import h2o
        from pandas.api.types import is_numeric_dtype, is_categorical_dtype

        logger.info("🔧 Converting pandas DataFrame to H2O frame...")
        if df is None:
            return None

        df_copy = df.copy()

        # Determine task intent (explicit config.task_type preferred; else infer from pandas)
        task_type = str(getattr(self.config, 'task_type', 'auto') or 'auto').lower()
        if task_type == 'auto':
            try:
                s = df_copy[target_column] if target_column in df_copy.columns else None
                if s is not None:
                    import pandas as pd
                    n = int(s.nunique(dropna=True))
                    # Binary or categorical → classification
                    if pd.api.types.is_bool_dtype(s) or pd.api.types.is_categorical_dtype(s) or s.dtype == object:
                        task_type = 'classification'
                    elif pd.api.types.is_integer_dtype(s) or pd.api.types.is_float_dtype(s):
                        # Numeric with 2 unique values (0/1 etc.) → classification, else regression
                        task_type = 'classification' if n <= 2 else 'regression'
            except Exception:
                pass
        logger.info(f"🧭 Resolved task type for training conversion: {task_type}")

        # Decide target handling using task_type first, then pandas heuristics
        if target_column and target_column in df_copy.columns:
            tgt = df_copy[target_column]
            if task_type == 'regression':
                # Ensure numeric target for regression across all frames
                if not is_numeric_dtype(tgt) or np.issubdtype(tgt.dtype, np.number) is False:
                    try:
                        df_copy[target_column] = pd.to_numeric(df_copy[target_column], errors='coerce')
                    except Exception:
                        pass
            else:
                target_should_be_cat = (
                    (not is_numeric_dtype(tgt) and not np.issubdtype(tgt.dtype, np.number)) or
                    is_categorical_dtype(tgt) or
                    (is_numeric_dtype(tgt) and tgt.nunique(dropna=True) <= getattr(self.config, "classification_max_levels", 50))
                )
                if target_should_be_cat:
                    # Convert to string first, then to category to ensure proper handling
                    df_copy[target_column] = df_copy[target_column].astype(str).astype("category")

        # Build H2OFrame
        hf = h2o.H2OFrame(df_copy)

        # Ensure factor on target only for classification tasks
        if target_column and target_column in hf.columns:
            if task_type != 'regression':
                try:
                    hf[target_column] = hf[target_column].asfactor()
                    logger.info(f"✅ Target column '{target_column}' converted to factor")
                except Exception as e:
                    logger.warning(f"Target factor conversion warning: {e}")

        # Convert other categoricals to factors
        for col in df_copy.columns:
            if col == target_column:
                continue
            if df_copy[col].dtype.name in ("category", "object"):
                try:
                    hf[col] = hf[col].asfactor()
                except Exception as e:
                    logger.debug(f"Column '{col}' factor conversion failed: {e}")

        logger.info(f"✅ Converted to H2O frame: {hf.shape}")
        return hf

    def _prepare_automl_parameters(self, hyperparameter_results: Dict = None) -> Dict[str, Any]:
        params = self.config.get_automl_params()
        # (Optional) Store best hyperparameters per algo if you later run individual models
        if hyperparameter_results:
            self.best_hyperparameters = {}
            for algo, result in hyperparameter_results.items():
                if result and 'best_params' in result:
                    self.best_hyperparameters[algo] = result['best_params']
        logger.info(f"🎯 AutoML parameters prepared: {params}")
        return params

    def _execute_automl_training(
        self,
        train_frame,
        val_frame,
        leaderboard_frame,
        feature_columns: List[str],
        target_column: str,
        automl_params: Dict
    ):
        """Execute H2O AutoML training.

        We pass `leaderboard_frame` so that leaderboard metrics are scored on the
        same frame for every model (no apples vs oranges).
        """
        from h2o.automl import H2OAutoML

        # Ensure H2O connection is still active before training
        if not self._ensure_h2o_connection():
            raise RuntimeError("H2O cluster connection lost before training. Cannot proceed.")

        # Secondary health check; recover if needed
        if not self._cluster_health_check():
            logger.warning("⚠️ Cluster appears unhealthy; attempting recovery before AutoML …")
            if not self._attempt_cluster_recovery(hard_restart=getattr(self.config, 'hard_restart_on_unhealthy', False)):
                raise RuntimeError("Cluster recovery failed just before AutoML training.")

        aml = H2OAutoML(**automl_params)
        logger.info(f"🔧 Starting AutoML with {len(feature_columns)} features")
        
        try:
            aml = self._safe_automl_training(aml, train_frame, val_frame, leaderboard_frame, feature_columns, target_column)
            logger.info("✅ AutoML training completed")
            return aml
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            logger.error(f"❌ AutoML training execution failed: {err}")
            raise

    def _extract_training_results(
        self,
        aml,
        test_frame,
        feature_columns: List[str],
        target_column: str
    ) -> Dict[str, Any]:
        """Build a consistent view of training results & per-model metrics."""
        import h2o
        from h2o.automl import get_leaderboard

        logger.info("📊 Extracting training results...")

        # Rich leaderboard with timing columns
        self.leaderboard = get_leaderboard(aml, extra_columns="ALL")

        # Walk the leaderboard, fetch each model, compute metrics on test_frame
        self._extract_all_models(test_frame=test_frame)

        # MLflow: log leaderboard CSV and consolidated metrics as artifacts
        try:
            from ..tracking.mlflow_tracker import MLflowTracker
            if getattr(self.config, 'mlflow_enabled', False):
                t = MLflowTracker(self.config)
                # Log leaderboard CSV artifact if active run exists
                if hasattr(t, 'mlflow') and t.mlflow.active_run() is not None:
                    from ..tracking.performance_logger import PerformanceLogger
                    pl = PerformanceLogger(self.config)
                    csv_path = pl.export_leaderboard_to_csv(self.config.output_dir)
                    if csv_path:
                        t.log_model_artifact(csv_path, artifact_subdir='results')
                    consolidated = pl.export_consolidated_model_performance_to_csv(self.config.output_dir)
                    if consolidated:
                        t.log_model_artifact(consolidated, artifact_subdir='results')
        except Exception:
            pass

        results = {
            'leaderboard': self.leaderboard,        # H2OFrame
            'best_model': aml.leader,               # H2O model object
            'all_models': self.all_models,          # dict
            'total_models': len(self.all_models),
            'feature_columns': feature_columns,
            'target_column': target_column,
            'training_summary': self._generate_training_summary()
        }
        logger.info(f"✅ Extracted {results['total_models']} models with metrics")
        return results

    def _extract_all_models(self, test_frame):
        """Extract all models from AutoML and compute consistent metrics on test_frame."""
        import h2o
        
        logger.info("🔍 Extracting all models from AutoML...")
        
        # Ensure H2O connection is still active before model extraction
        if not self._ensure_h2o_connection():
            logger.error("❌ H2O cluster connection lost during model extraction. Cannot proceed.")
            return
        
        if not self.aml or not hasattr(self.aml, 'leaderboard'):
            logger.warning("⚠️ No AutoML object or leaderboard available")
            return
        
        try:
            # Get leaderboard as DataFrame for easier processing
            leaderboard_df = self.aml.leaderboard.as_data_frame()
            logger.info(f"📊 Found {len(leaderboard_df)} models in leaderboard")
            
            for idx, row in leaderboard_df.iterrows():
                try:
                    model_id = row['model_id']
                    logger.info(f"🔍 Processing model: {model_id}")
                    
                    # Get the actual H2O model object
                    model = h2o.get_model(model_id)
                    if model is None:
                        logger.warning(f"⚠️ Could not retrieve model: {model_id}")
                        continue
                    
                    # Score model on test frame
                    perf_obj, metrics_dict = self._score_model_on_frame(model, test_frame)
                    
                    # Determine task type
                    task_type = self._determine_task_type(model)
                    
                    # Extract metrics based on task type
                    if task_type in ['binary_classification', 'multiclass_classification']:
                        extracted_metrics = self._extract_classification_metrics(perf_obj, task_type)
                    else:
                        extracted_metrics = self._extract_regression_metrics(perf_obj)
                    
                    # Add common metrics
                    extracted_metrics.update({
                        'rank': idx + 1,
                        'task_type': task_type,
                        'training_time': row.get('training_time_ms', 0) / 1000.0,  # Convert to seconds
                        'model_id': model_id
                    })
                    
                    # Store model info
                    self.all_models[model_id] = {
                        'model': model,
                        'metrics': extracted_metrics,
                        'rank': idx + 1,
                        'algorithm': model_id.split('_')[0] if '_' in model_id else 'Unknown'
                    }
                    
                    # Log model performance if performance logger is available
                    if self.performance_logger:
                        self._log_model_performance(model_id, extracted_metrics)
                    
                    logger.info(f"✅ Model {model_id} processed successfully")
                    
                except Exception as e:
                    err = f"{type(e).__name__}: {e}"
                    logger.error(f"❌ Failed to process model {model_id}: {err}")
                    continue
            
            logger.info(f"✅ Successfully extracted {len(self.all_models)} models")
            
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            logger.error(f"❌ Failed to extract models: {err}")
            # Fallback: try to get at least the leader model
            try:
                if hasattr(self.aml, 'leader') and self.aml.leader:
                    leader_model = self.aml.leader
                    leader_id = leader_model.model_id
                    
                    perf_obj, metrics_dict = self._score_model_on_frame(leader_model, test_frame)
                    task_type = self._determine_task_type(leader_model)
                    
                    if task_type in ['binary_classification', 'multiclass_classification']:
                        extracted_metrics = self._extract_classification_metrics(perf_obj, task_type)
                    else:
                        extracted_metrics = self._extract_regression_metrics(perf_obj)
                    
                    extracted_metrics.update({
                        'rank': 1,
                        'task_type': task_type,
                        'training_time': 0,
                        'model_id': leader_id
                    })
                    
                    self.all_models[leader_id] = {
                        'model': leader_model,
                        'metrics': extracted_metrics,
                        'rank': 1,
                        'algorithm': leader_id.split('_')[0] if '_' in leader_id else 'Unknown'
                    }
                    
                    if self.performance_logger:
                        self._log_model_performance(leader_id, extracted_metrics)
                    
                    logger.info(f"✅ Fallback: Leader model {leader_id} extracted successfully")
                    
            except Exception as fallback_e:
                err = f"{type(fallback_e).__name__}: {fallback_e}"
                logger.error(f"❌ Fallback model extraction also failed: {err}")

    # -- metrics helpers -------------------------------------------------------

    def _score_model_on_frame(self, model, frame):
        """Score a model on a given frame and return (performance_object, metrics_dict).
        Gates metric extraction by model category to avoid calling regression-only metrics
        (e.g., mae/rmse) on classification models and vice versa.
        """
        try:
            import h2o
            fr = frame
            if isinstance(fr, pd.DataFrame):
                fr = h2o.H2OFrame(fr)

            # Guard: frame should include the response column; otherwise H2O returns no performance
            try:
                out = getattr(model, '_model_json', {}).get('output', {}) or {}
                response = out.get('response_column') or out.get('responseName') or None
                resp_name = response if isinstance(response, str) else None
                resp_name = resp_name or self._target_column_cache
                if resp_name and fr is not None:
                    names = []
                    if hasattr(fr, 'columns') and fr.columns is not None:
                        names = list(fr.columns)
                    elif hasattr(fr, 'names') and fr.names is not None:
                        names = list(fr.names)
                    if names and resp_name not in names:
                        logger.warning(f"Scoring frame missing response column '{resp_name}'; metrics may be unavailable")
            except Exception:
                pass

            perf = self._safe_model_performance(model, fr)
            if perf is None:
                logger.warning("⚠️ model_performance() returned None - frame may be missing response column or connection is down")
                return None, {}

            metrics = {}
            # Determine model category from model JSON
            out = getattr(model, '_model_json', {}).get('output', {}) or {}
            category = (out.get('model_category') or '').lower()

            # --- Binomial classification ---
            if category == 'binomial':
                # Scalars
                try:
                    if hasattr(perf, 'auc'):
                        val = perf.auc()
                        if val is not None: metrics['auc'] = float(val)
                except Exception:
                    pass
                try:
                    if hasattr(perf, 'aucpr'):
                        val = perf.aucpr()
                        if val is not None: metrics['aucpr'] = float(val)
                except Exception:
                    pass
                try:
                    if hasattr(perf, 'logloss'):
                        val = perf.logloss()
                        if val is not None: metrics['logloss'] = float(val)
                except Exception:
                    pass
                try:
                    if hasattr(perf, 'mean_per_class_error'):
                        val = perf.mean_per_class_error()
                        if val is not None: metrics['mean_per_class_error'] = float(val)
                except Exception:
                    pass
                try:
                    if hasattr(perf, 'gini'):
                        val = perf.gini()
                        if val is not None: metrics['gini'] = float(val)
                except Exception:
                    pass
                # Thresholded metrics → take best across thresholds (2nd column of rows)
                def _best(tbl):
                    try:
                        return max((row[1] for row in tbl if isinstance(row, (list, tuple)) and len(row) > 1), default=None)
                    except Exception:
                        return None
                for name in ('f1','accuracy','precision','recall','specificity','mcc'):
                    try:
                        if hasattr(perf, name):
                            tbl = getattr(perf, name)()
                            best = _best(tbl)
                            if best is not None:
                                metrics[name] = float(best)
                    except Exception:
                        continue

            # --- Multinomial classification ---
            elif category == 'multinomial':
                try:
                    if hasattr(perf, 'logloss'):
                        val = perf.logloss()
                        if val is not None: metrics['logloss'] = float(val)
                except Exception:
                    pass
                try:
                    if hasattr(perf, 'mean_per_class_error'):
                        val = perf.mean_per_class_error()
                        if val is not None: metrics['mean_per_class_error'] = float(val)
                except Exception:
                    pass
                # Optional: hit ratio top-1
                try:
                    if hasattr(perf, 'hit_ratio_table'):
                        hr = perf.hit_ratio_table()
                        # hr may be a TwoDimTable; best-effort extraction of top-1 if available
                        if hasattr(hr, 'as_data_frame'):
                            hr_df = hr.as_data_frame()
                        elif hasattr(hr, 'table') and hasattr(hr.table, 'as_data_frame'):
                            hr_df = hr.table.as_data_frame()
                        else:
                            hr_df = None
                        if isinstance(hr_df, pd.DataFrame) and not hr_df.empty:
                            # Try common column names
                            for col in ('Top-1', 'hit_ratio', 'Hit Ratio'):
                                if col in hr_df.columns:
                                    val = hr_df[col].iloc[0]
                                    if pd.notna(val):
                                        metrics['hit_ratio_top1'] = float(val)
                                        break
                except Exception:
                    pass

            # --- Regression ---
            else:
                # Treat unknown categories as regression to be conservative
                for name in ('rmse','mae','mse','r2','rmsle','mean_residual_deviance'):
                    try:
                        if hasattr(perf, name):
                            val = getattr(perf, name)()
                            if val is not None and not (isinstance(val, (list, tuple, dict))):
                                metrics[name] = float(val)
                    except Exception:
                        continue

            return perf, metrics

        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            logger.error(f"❌ Failed to score model on frame: {err}")
            return None, {}
    
    def _determine_task_type(self, model):
        """Determine the task type of a model."""
        try:
            # Check model type from H2O model JSON
            if hasattr(model, '_model_json') and model._model_json:
                model_type = model._model_json.get('output', {}).get('model_category', 'Unknown')
                
                if model_type == 'Binomial':
                    return 'binary_classification'
                elif model_type == 'Multinomial':
                    return 'multiclass_classification'
                elif model_type == 'Regression':
                    return 'regression'
                else:
                    return model_type.lower()
            
            # Fallback: check model class name
            model_class = model.__class__.__name__
            if 'Classifier' in model_class or 'Classification' in model_class:
                return 'classification'
            elif 'Regressor' in model_class or 'Regression' in model_class:
                return 'regression'
            else:
                return 'unknown'
                
        except Exception as e:
            logger.warning(f"⚠️ Could not determine task type: {e}")
            return 'unknown'
    
    def _extract_classification_metrics(self, perf_obj, task_type):
        """Extract classification metrics from performance object."""
        metrics = {}
        
        if perf_obj is None:
            logger.warning("No performance object available; skipping classification metric extraction")
            return {}
        
        try:
            if hasattr(perf_obj, 'auc') and perf_obj.auc() is not None:
                metrics['auc'] = perf_obj.auc()
            if hasattr(perf_obj, 'gini') and perf_obj.gini() is not None:
                metrics['gini'] = perf_obj.gini()
            if hasattr(perf_obj, 'f1') and perf_obj.f1() is not None:
                metrics['f1'] = perf_obj.f1()
            if hasattr(perf_obj, 'accuracy') and perf_obj.accuracy() is not None:
                metrics['accuracy'] = perf_obj.accuracy()
            if hasattr(perf_obj, 'mcc') and perf_obj.mcc() is not None:
                metrics['mcc'] = perf_obj.mcc()
            if hasattr(perf_obj, 'logloss') and perf_obj.logloss() is not None:
                metrics['logloss'] = perf_obj.logloss()
            if hasattr(perf_obj, 'mean_per_class_error') and perf_obj.mean_per_class_error() is not None:
                metrics['mean_per_class_error'] = perf_obj.mean_per_class_error()
            
            # Add task type
            metrics['task_type'] = task_type
            
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            logger.warning(f"⚠️ Failed to extract classification metrics: {err}")
        
        return metrics
    
    def _extract_regression_metrics(self, perf_obj):
        """Extract regression metrics from performance object."""
        metrics = {}
        
        if perf_obj is None:
            logger.warning("No performance object available; skipping regression metric extraction")
            return {}
        
        try:
            if hasattr(perf_obj, 'rmse') and perf_obj.rmse() is not None:
                metrics['rmse'] = perf_obj.rmse()
            if hasattr(perf_obj, 'mae') and perf_obj.mae() is not None:
                metrics['mae'] = perf_obj.mae()
            if hasattr(perf_obj, 'r2') and perf_obj.r2() is not None:
                metrics['r2'] = perf_obj.r2()
            
            # Add task type
            metrics['task_type'] = 'regression'
            
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            logger.warning(f"⚠️ Failed to extract regression metrics: {err}")
        
        return metrics

    # -- logging / printing ----------------------------------------------------

    def _log_model_performance(self, model_id, metrics):
        """Log model performance to the performance logger."""
        try:
            if self.performance_logger:
                self.performance_logger.log_model_performance(
                    model_id=model_id,
                    algorithm=metrics.get('algorithm', 'Unknown'),
                    metrics=metrics,
                    dataset_size=0,  # Will be updated later if available
                    training_time=metrics.get('training_time', 0)
                )
                logger.debug(f"✅ Logged performance for model {model_id}")
            # Also mirror metrics to MLflow at log-time so run-level metrics appear immediately
            try:
                if getattr(self.config, 'mlflow_enabled', False):
                    from ..tracking.mlflow_tracker import MLflowTracker
                    t = MLflowTracker(self.config)
                    if hasattr(t, 'mlflow') and t.mlflow.active_run() is not None:
                        # Derive algorithm if missing
                        algo = metrics.get('algorithm')
                        if not algo:
                            try:
                                algo = str(model_id).split('_', 1)[0]
                            except Exception:
                                algo = 'Unknown'
                        t.log_model_metrics(model_id=model_id, algorithm=algo, metrics=metrics)
            except Exception:
                pass
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            logger.warning(f"⚠️ Failed to log model performance for {model_id}: {err}")

    def _print_detailed_leaderboard(self, df_lb: pd.DataFrame):
        try:
            logger.info(f"\n{'='*120}\n📋 DETAILED MODEL PERFORMANCE LEADERBOARD\n{'='*120}")
            headers = ['Rank', 'Model ID', 'Algorithm', 'AUC', 'RMSE', 'MAE', 'Training Time (s)']
            header_line = " | ".join(f"{h:>15}" for h in headers)
            logger.info(header_line)
            logger.info("-" * len(header_line))

            for idx, row in enumerate(df_lb.itertuples(index=False), start=1):
                auc = getattr(row, 'auc', None)
                rmse = getattr(row, 'rmse', None)
                mae = getattr(row, 'mae', None)
                tr_ms = getattr(row, 'training_time_ms', None)
                row_data = [
                    f"{idx:>15}",
                    f"{getattr(row, 'model_id')[:15]:>15}",
                    f"{getattr(row, 'algo', 'Unknown')[:15]:>15}",
                    f"{auc:>15.4f}" if pd.notna(auc) else f"{'N/A':>15}",
                    f"{rmse:>15.4f}" if pd.notna(rmse) else f"{'N/A':>15}",
                    f"{mae:>15.4f}" if pd.notna(mae) else f"{'N/A':>15}",
                    f"{(tr_ms/1000.0):>15.2f}" if pd.notna(tr_ms) else f"{'N/A':>15}",
                ]
                logger.info(" | ".join(row_data))
            logger.info(f"{'='*120}\n")
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            logger.debug(f"Failed printing detailed leaderboard: {err}")

    # -- summary ---------------------------------------------------------------

    def _generate_training_summary(self) -> Dict[str, Any]:
        try:
            summary = {
                'total_models': len(self.all_models),
                'algorithms_used': sorted({m['algorithm'] for m in self.all_models.values() if 'algorithm' in m}),
                'best_model_id': None,
                'best_algorithm': None,
                'training_duration': (self.training_end_time - self.training_start_time) if (self.training_start_time and self.training_end_time) else 0,
                'average_training_time': 0
            }

            # Choose "best" by preferring AUC if present else negative RMSE/MAE
            def score(mi: Dict[str, Any]) -> float:
                s = 0.0
                if 'auc' in mi:
                    s += float(mi['auc'])              # higher better
                if 'rmse' in mi:
                    s -= float(mi['rmse'])             # lower better
                if 'mae' in mi:
                    s -= float(mi['mae'])              # lower better
                return s

            if self.all_models:
                best = max(self.all_models.values(), key=score)
                summary['best_model_id'] = best.get('model_id')
                summary['best_algorithm'] = best.get('algorithm')
                times = [m.get('training_time') for m in self.all_models.values() if m.get('training_time') is not None]
                if times:
                    summary['average_training_time'] = float(np.mean(times))

            return summary
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            logger.debug(f"Summary generation failed: {err}")
            return {}

    def _update_training_history(self, training_results: Dict[str, Any]):
        """Update training history with current results."""
        try:
            self.training_history.update({
                'last_run': training_results,
                'total_runs': self.training_history.get('total_runs', 0) + 1,
                'last_updated': time.strftime('%Y-%m-%d %H:%M:%S')
            })
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            logger.debug(f"Failed to update training history: {err}")

    # -- utils -----------------------------------------------------------------

    @staticmethod
    def _safe_getattr(obj, name, default=None, cast=None):
        try:
            val = getattr(obj, name)
            if pd.isna(val):
                return default
            return cast(val) if cast else val
        except Exception:
            return default 