#!/usr/bin/env python3
"""
MLflow Tracker Utility

- Wraps MLflow to log params, metrics, artifacts for AutoML runs
- Non-intrusive: complements existing filesystem artifacts

Docs:
- https://mlflow.org/docs/3.1.3/ml/
- H2O + MLflow tutorial inspiration:
  https://towardsdatascience.com/end-to-end-automl-train-and-serve-with-h2o-mlflow-fastapi-and-streamlit-5d36eedfe606/
"""

import logging
import json
from pathlib import Path
from typing import Dict, Any, List, Optional

logger = logging.getLogger(__name__)

class MLflowTracker:
    def __init__(self, config):
        self.config = config
        self.active = bool(getattr(config, 'mlflow_enabled', False))
        self.client = None
        self.run = None
        self.run_id = None
        self.experiment_id = None

        if not self.active:
            return

        try:
            import mlflow
            self.mlflow = mlflow
            tracking_uri = getattr(config, 'mlflow_tracking_uri', None)
            if tracking_uri:
                mlflow.set_tracking_uri(tracking_uri)
            exp_name = getattr(config, 'mlflow_experiment_name', 'TriAgent-AutoML')
            mlflow.set_experiment(exp_name)
            exp = mlflow.get_experiment_by_name(exp_name)
            self.experiment_id = exp.experiment_id if exp else None
            logger.info(f"✅ MLflow configured (experiment='{exp_name}', uri='{tracking_uri}')")
        except Exception as e:
            self.active = False
            logger.warning(f"MLflow not available or failed to initialize: {e}")

    # ---- lifecycle ----
    def start_run(self, run_name: Optional[str], tags: Optional[List[str]] = None):
        if not self.active:
            return
        try:
            # Prefer explicit run name
            rn = run_name or getattr(self.config, 'mlflow_run_name', None)
            self.run = self.mlflow.start_run(run_name=rn)
            self.run_id = self.run.info.run_id
            if tags:
                self.mlflow.set_tags({"tags": ",".join(tags)})
            # Log config snapshot as params (flatten a bit)
            cfg = getattr(self.config, '__dict__', {})
            for k, v in cfg.items():
                try:
                    if isinstance(v, (str, int, float, bool)) and len(str(v)) <= 250:
                        self.mlflow.log_param(k, v)
                except Exception:
                    pass
        except Exception as e:
            logger.debug(f"MLflow start_run failed: {e}")

    def end_run(self, status: str = "completed"):
        if not self.active:
            return
        try:
            self.mlflow.set_tag("final_status", status)
            self.mlflow.end_run(status="FINISHED" if status == "completed" else "FAILED")
        except Exception as e:
            logger.debug(f"MLflow end_run failed: {e}")

    # ---- logging ----
    def log_step(self, step_name: str, status: str, details: Dict[str, Any] = None, duration: float = None):
        if not self.active:
            return
        try:
            if duration is not None:
                self.mlflow.log_metric(f"step_{step_name}_duration_sec", float(duration))
            self.mlflow.set_tag(f"step_{step_name}_status", status)
            if details:
                # Store a compact json under artifacts/steps
                art_dir = Path(self.config.output_dir) / 'mlflow_artifacts' / 'steps'
                art_dir.mkdir(parents=True, exist_ok=True)
                fpath = art_dir / f"{step_name}.json"
                with open(fpath, 'w') as f:
                    json.dump(details, f, indent=2, default=str)
                self.mlflow.log_artifact(str(fpath), artifact_path=f"steps/{step_name}")
        except Exception as e:
            logger.debug(f"MLflow log_step failed: {e}")

    def log_model_metrics(self, model_id: str, algorithm: str, metrics: Dict[str, Any]):
        if not self.active:
            return
        try:
            self.mlflow.set_tag(f"model_{model_id}_algorithm", algorithm)
            # Promote important metrics to top-level and keep per-model namespaced ones
            promote = {
                'auc', 'gini', 'f1', 'accuracy', 'mcc', 'logloss',
                'r2', 'mse', 'rmse', 'mae', 'rmsle', 'mape', 'smape'
            }
            for mk, mv in metrics.items():
                if isinstance(mv, (int, float)):
                    # Namespaced per model
                    self.mlflow.log_metric(f"{model_id}.{mk}", float(mv))
                    # Also log promoted keys at top-level if match
                    if mk in promote:
                        self.mlflow.log_metric(mk, float(mv))
        except Exception as e:
            logger.debug(f"MLflow log_model_metrics failed: {e}")

    def log_predictions_artifact(self, df, name: str = "test_predictions.csv"):
        if not self.active:
            return
        try:
            import pandas as pd
            pred_dir = Path(self.config.output_dir) / 'mlflow_artifacts' / 'predictions'
            pred_dir.mkdir(parents=True, exist_ok=True)
            csv_path = pred_dir / name
            if hasattr(df, 'as_data_frame'):
                pdf = df.as_data_frame()
            elif isinstance(df, pd.DataFrame):
                pdf = df
            else:
                return
            pdf.to_csv(csv_path, index=False)
            self.mlflow.log_artifact(str(csv_path), artifact_path='predictions')
        except Exception as e:
            logger.debug(f"MLflow log_predictions_artifact failed: {e}")

    def log_model_artifact(self, local_path: str, artifact_subdir: str = 'models'):
        if not self.active:
            return
        try:
            self.mlflow.log_artifact(local_path, artifact_path=artifact_subdir)
        except Exception as e:
            logger.debug(f"MLflow log_model_artifact failed: {e}")

    def log_metrics(self, metrics: dict, step: int | None = None):
        """Log multiple numeric metrics to MLflow."""
        if not self.active:
            return
        try:
            for k, v in (metrics or {}).items():
                try:
                    if isinstance(v, (int, float)):
                        if step is None:
                            self.mlflow.log_metric(k, float(v))
                        else:
                            self.mlflow.log_metric(k, float(v), step=step)
                except Exception:
                    pass
        except Exception as e:
            logger.debug(f"MLflow log_metrics failed: {e}")

    def ui_url_hint(self) -> Optional[str]:
        if not self.active:
            return None
        try:
            uri = self.mlflow.get_tracking_uri()
            # If file backend, suggest running: mlflow ui --backend-store-uri <uri_path_without_file:>
            if uri and uri.startswith('file:'):
                return f"mlflow ui --backend-store-uri {uri}"
            return uri
        except Exception:
            return None

