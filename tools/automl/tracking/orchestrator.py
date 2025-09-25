#!/usr/bin/env python3
"""
Tracking Orchestrator

- Coordinates all tracking components (experiment, artifacts, performance)
- Provides unified interface for training pipeline integration
- Manages tracking lifecycle and data persistence
"""

import logging
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional
import uuid

from .experiment_tracker import ExperimentTracker
try:
    from .mlflow_tracker import MLflowTracker  # optional, created below
except Exception:
    MLflowTracker = None
from .model_artifact_manager import ModelArtifactManager
from .performance_logger import PerformanceLogger

logger = logging.getLogger(__name__)

class TrackingOrchestrator:
    """Main orchestrator for all tracking functionality"""
    
    def __init__(self, config):
        self.config = config
        
        # Initialize tracking components
        self.experiment_tracker = ExperimentTracker(config)
        self.model_artifact_manager = ModelArtifactManager(config)
        self.performance_logger = PerformanceLogger(config)
        self.mlflow_tracker = None
        try:
            if getattr(config, 'mlflow_enabled', False):
                # Lazy import and init; if module missing, continue without MLflow
                from .mlflow_tracker import MLflowTracker as _MLflowTracker
                self.mlflow_tracker = _MLflowTracker(config)
        except Exception as e:
            logger.debug(f"MLflow disabled or not available: {e}")
        
        # Tracking state
        self.current_run_id = None
        self.tracking_active = False
        self.tracking_results = {}
        
    def start_tracking(self, run_name: str = None, tags: List[str] = None) -> str:
        """Start comprehensive tracking for a new run"""
        try:
            # Generate run ID
            self.current_run_id = str(uuid.uuid4())
            
            # Start experiment tracking
            self.experiment_tracker.start_experiment(run_name, tags)
            # Start MLflow run if enabled
            if self.mlflow_tracker:
                self.mlflow_tracker.start_run(run_name, tags)
            
            # Start performance logging
            self.performance_logger.start_run_logging(self.current_run_id, run_name)
            
            # Mark tracking as active
            self.tracking_active = True
            
            logger.info(f"🚀 Started comprehensive tracking for run: {self.current_run_id}")
            return self.current_run_id
            
        except Exception as e:
            logger.error(f"Failed to start tracking: {e}")
            return ""
    
    def log_training_step(self, step_name: str, status: str = "completed", 
                          details: Dict[str, Any] = None, duration: float = None):
        """Log training step across all tracking components"""
        try:
            if not self.tracking_active:
                logger.warning("Tracking not active - cannot log step")
                return
            
            # Log to experiment tracker
            self.experiment_tracker.log_step(step_name, status, details, duration)
            # Log to MLflow
            if self.mlflow_tracker:
                self.mlflow_tracker.log_step(step_name, status, details, duration)
            
            # Log to performance logger
            if duration:
                self.performance_logger.log_training_step(step_name, duration, details)
            
            logger.debug(f"📝 Logged training step: {step_name} - {status}")
            
        except Exception as e:
            logger.error(f"Failed to log training step: {e}")
    
    def log_model_performance(self, model_id: str, algorithm: str, metrics: Dict[str, Any],
                             dataset_size: int = None, training_time: float = None):
        """Log model performance across tracking components"""
        try:
            if not self.tracking_active:
                return
            
            # Log to performance logger
            self.performance_logger.log_model_performance(
                model_id, algorithm, metrics, dataset_size, training_time
            )
            
            # Log to experiment tracker
            self.experiment_tracker.log_model_info(model_id, algorithm, metrics)
            # Log model metrics to MLflow
            if self.mlflow_tracker:
                self.mlflow_tracker.log_model_metrics(model_id, algorithm, metrics)
            
            # Log metric to experiment tracker
            for metric_name, value in metrics.items():
                if isinstance(value, (int, float)):
                    self.experiment_tracker.log_metric(metric_name, value, step="model_evaluation")
            
        except Exception as e:
            logger.error(f"Failed to log model performance: {e}")
    
    def log_leaderboard(self, leaderboard, top_n: int = 10):
        """Log leaderboard information"""
        try:
            if not self.tracking_active:
                return
            
            # Log to performance logger
            self.performance_logger.log_leaderboard_summary(leaderboard, top_n)
            
            # Extract top model info for experiment tracking
            lb_df = leaderboard.as_data_frame()
            top_models = lb_df.head(top_n)
            
            for _, row in top_models.iterrows():
                model_id = row['model_id']
                algorithm = row['algo']
                
                # Log top model metrics
                metrics = {}
                for col in ['auc', 'rmse', 'mae', 'r2']:
                    if col in row and not pd.isna(row[col]):
                        metrics[col] = float(row[col])
                
                if metrics:
                    self.experiment_tracker.log_model_info(model_id, algorithm, metrics)
                    if self.mlflow_tracker:
                        self.mlflow_tracker.log_model_metrics(model_id, algorithm, metrics)
            
        except Exception as e:
            logger.error(f"Failed to log leaderboard: {e}")
    
    def save_models(self, models: Any, output_dir: str) -> int:
        """Save all models using the model artifact manager"""
        try:
            if models is None:
                logger.warning("No models provided for saving")
                return 0
            
            # Handle different model input types
            if hasattr(models, 'leaderboard'):
                # AutoML object - extract actual H2O models
                logger.info("📦 Saving models from AutoML object...")
                result = self.model_artifact_manager.save_all_models(models, output_dir)
                if 'error' not in result:
                    saved_count = result.get('saved_models', 0)
                    logger.info(f"✅ Saved {saved_count} models from AutoML object")
                    return saved_count
                else:
                    logger.error(f"❌ Failed to save models: {result['error']}")
                    return 0
            
            elif isinstance(models, dict):
                # Dictionary of models
                logger.info("📦 Saving models from dictionary...")
                result = self.model_artifact_manager.save_all_models(models, output_dir)
                if 'error' not in result:
                    saved_count = result.get('saved_models', 0)
                    logger.info(f"✅ Saved {saved_count} models from dictionary")
                    return saved_count
                else:
                    logger.error(f"❌ Failed to save models: {result['error']}")
                    return 0
            
            elif isinstance(models, list):
                # List of models
                logger.info("📦 Saving models from list...")
                result = self.model_artifact_manager.save_all_models(models, output_dir)
                if 'error' not in result:
                    saved_count = result.get('saved_models', 0)
                    logger.info(f"✅ Saved {saved_count} models from list")
                    return saved_count
                else:
                    logger.error(f"❌ Failed to save models: {result['error']}")
                    return 0
            
            else:
                logger.warning(f"Unknown model type: {type(models)}")
                return 0
                
        except Exception as e:
            logger.error(f"Failed to save models: {e}")
            return 0
    
    def save_model_performance(self, model, test_frame, output_dir: str = None) -> str:
        """Save model performance using artifact manager"""
        try:
            if output_dir is None:
                output_dir = self.config.output_dir
            
            return self.model_artifact_manager.save_model_performance(model, test_frame, output_dir)
            
        except Exception as e:
            logger.error(f"Failed to save model performance: {e}")
            return ""
    
    def complete_tracking(self, run_id: str, final_status: str = "completed"):
        """Complete tracking for the current run"""
        try:
            # Complete performance logging
            self.performance_logger.complete_run_logging(run_id)
            
            # Complete experiment tracking
            self.experiment_tracker.complete_experiment(final_status)
            # Complete MLflow run
            if self.mlflow_tracker:
                self.mlflow_tracker.end_run(final_status)
            
            logger.info(f"✅ Completed tracking for run: {run_id}")
            
        except Exception as e:
            logger.error(f"Failed to complete tracking: {e}")
    
    def save_tracking_results(self, output_dir: str = None) -> Dict[str, str]:
        """Save all tracking results to files"""
        try:
            if output_dir is None:
                output_dir = self.config.output_dir
            
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            saved_files = {}
            
            # Save experiment tracking
            if self.experiment_tracker.current_run_id:
                exp_file = self.experiment_tracker.save_experiment(str(output_path))
                if exp_file:
                    saved_files['experiment_tracking'] = exp_file
            
            # Save performance report
            perf_report = self.performance_logger.generate_performance_report(str(output_path))
            if 'error' not in perf_report:
                saved_files['performance_report'] = str(output_path / "performance_report.json")
            
            # Save performance history
            perf_history = self.performance_logger.save_performance_history(str(output_path))
            if perf_history:
                saved_files['performance_history'] = perf_history
            
            # Export leaderboard CSV if available
            try:
                from ..train.model_trainer import ModelTrainer
                # We can't import trainer instance here; rely on pipeline to call export earlier.
                pass
            except Exception:
                pass

            # Save tracking summary
            tracking_summary = self._generate_tracking_summary()
            summary_file = output_path / "tracking_summary.json"
            
            with open(summary_file, 'w') as f:
                json.dump(tracking_summary, f, indent=2, default=str)
            
            saved_files['tracking_summary'] = str(summary_file)

            # Save a compact run_summary.json (top-level quick-glance)
            run_summary = {
                'run_id': self.current_run_id,
                'generated_at': datetime.now().isoformat(),
                'output_dir': str(output_path),
                'total_models': self.performance_logger.current_run_metrics.get('leaderboard_summary', {}).get('total_models') if self.performance_logger.current_run_metrics else None,
                'best_model': None,
                'top_models': self.performance_logger.current_run_metrics.get('top_models', []) if self.performance_logger.current_run_metrics else []
            }
            run_summary_file = output_path / 'run_summary.json'
            try:
                with open(run_summary_file, 'w') as f:
                    json.dump(run_summary, f, indent=2)
                saved_files['run_summary'] = str(run_summary_file)
            except Exception:
                pass
            
            logger.info(f"✅ Tracking results saved: {len(saved_files)} files")
            return saved_files
            
        except Exception as e:
            logger.error(f"Failed to save tracking results: {e}")
            return {}
    
    def load_tracking_results(self, output_dir: str):
        """Load tracking results from files"""
        try:
            output_path = Path(output_dir)
            
            # Load experiment tracking
            exp_file = output_path / "experiment_tracking.json"
            if exp_file.exists():
                self.experiment_tracker.load_experiment(str(exp_file))
                logger.info("✅ Experiment tracking loaded")
            
            # Load performance history
            perf_file = output_path / "performance_history.json"
            if perf_file.exists():
                self.performance_logger.load_performance_history(str(perf_file))
                logger.info("✅ Performance history loaded")
            
            # Load tracking summary
            summary_file = output_path / "tracking_summary.json"
            if summary_file.exists():
                with open(summary_file, 'r') as f:
                    self.tracking_results = json.load(f)
                logger.info("✅ Tracking summary loaded")
            
            logger.info("✅ All tracking results loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load tracking results: {e}")
    
    def get_tracking_summary(self) -> Dict[str, Any]:
        """Get comprehensive tracking summary"""
        try:
            summary = {
                'tracking_active': self.tracking_active,
                'current_run_id': self.current_run_id,
                'experiment_summary': self.experiment_tracker.get_experiment_summary(),
                'performance_summary': {
                    'total_runs': len(self.performance_logger.performance_history),
                    'current_run': self.performance_logger.current_run_metrics
                },
                'saved_models': self.model_artifact_manager.get_saved_models()
            }
            
            return summary
            
        except Exception as e:
            logger.error(f"Failed to get tracking summary: {e}")
            return {}
    
    def reset_tracking(self):
        """Reset all tracking state"""
        try:
            self.experiment_tracker.reset_experiment()
            self.performance_logger.performance_history = []
            self.performance_logger.current_run_metrics = {}
            self.performance_logger.metric_trends = {}
            
            self.current_run_id = None
            self.tracking_active = False
            self.tracking_results = {}
            
            logger.info("🔄 Tracking state reset")
            
        except Exception as e:
            logger.error(f"Failed to reset tracking: {e}")
    
    def cleanup_old_artifacts(self, output_dir: str = None, keep_recent: int = 5) -> List[str]:
        """Clean up old model artifacts"""
        try:
            if output_dir is None:
                output_dir = self.config.output_dir
            
            return self.model_artifact_manager.cleanup_old_models(output_dir, keep_recent)
            
        except Exception as e:
            logger.error(f"Failed to cleanup old artifacts: {e}")
            return []
    
    def _generate_tracking_summary(self) -> Dict[str, Any]:
        """Generate comprehensive tracking summary"""
        try:
            summary = {
                'generated_at': datetime.now().isoformat(),
                'run_id': self.current_run_id,
                'tracking_active': self.tracking_active,
                'experiment_summary': self.experiment_tracker.get_experiment_summary(),
                'performance_summary': {
                    'total_runs': len(self.performance_logger.performance_history),
                    'current_run_metrics': self.performance_logger.current_run_metrics
                },
                'artifact_summary': {
                    'saved_models': len(self.model_artifact_manager.saved_models),
                    'model_metadata': len(self.model_artifact_manager.model_metadata)
                }
            }
            
            return summary
            
        except Exception as e:
            logger.error(f"Failed to generate tracking summary: {e}")
            return {'error': str(e)}
    
    def get_experiment_tracker(self) -> ExperimentTracker:
        """Get experiment tracker instance"""
        return self.experiment_tracker
    
    def get_model_artifact_manager(self) -> ModelArtifactManager:
        """Get model artifact manager instance"""
        return self.model_artifact_manager
    
    def get_performance_logger(self) -> PerformanceLogger:
        """Get performance logger instance"""
        return self.performance_logger 