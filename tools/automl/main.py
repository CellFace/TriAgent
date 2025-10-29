#!/usr/bin/env python3
"""
Main AutoML Pipeline Orchestrator

This script provides a unified interface for the complete Enhanced AutoML pipeline:
- Data preparation and preprocessing
- Hyperparameter tuning
- Model training with cross-validation
- Model evaluation and verification
- Explainability and visualization
- Comprehensive tracking and artifact management

Usage:
    python main.py --data_path data.csv --target_column target --task_type classification
    python main.py --config config.yaml
"""

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Dict, Any, Optional, List
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

# Import all AutoML components
from .config import EnhancedAutoMLConfig
from .data.data import EnhancedDataPreprocessor
from .hyper.hyper import HyperparameterTuner
from .train.train import AutoMLTrainer
from .explain.orchestrator import ModelExplainer
from .plot.orchestrator import PlotManager
from .tracking.orchestrator import TrackingOrchestrator

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('automl_pipeline.log')
    ]
)
logger = logging.getLogger(__name__)

class AutoMLPipeline:
    """Main orchestrator for the complete AutoML pipeline"""
    
    def __init__(self, config_path: str = None, config: Optional[EnhancedAutoMLConfig] = None, **kwargs):
        """Initialize the AutoML pipeline"""
        try:
            # Load configuration
            if config is not None:
                # Use provided configuration object
                self.config = config
            elif config_path:
                # For now, we'll create a default config since from_file method doesn't exist
                logger.warning("⚠️ Config file loading not implemented, using default config")
                self.config = EnhancedAutoMLConfig(**kwargs)
            else:
                self.config = EnhancedAutoMLConfig(**kwargs)
            
            # Initialize all components
            self.data_preprocessor = EnhancedDataPreprocessor(self.config)
            self.hyper_tuner = HyperparameterTuner(self.config)
            self.tracker = TrackingOrchestrator(self.config)
            self.trainer = AutoMLTrainer(self.config, self.tracker.performance_logger)
            self.explainer = ModelExplainer(self.config)
            self.plot_manager = PlotManager(self.config)
            
            # Set modules in trainer
            self.trainer.set_explainer(self.explainer)
            self.trainer.set_plot_manager(self.plot_manager)
            
            logger.info("🚀 AutoML Pipeline initialized successfully")
            
        except Exception as e:
            logger.error(f"❌ Failed to initialize AutoML Pipeline: {e}")
            raise
    
    def run_complete_pipeline(self, data_path: str, target_column: str, 
                             task_type: str = "auto", run_name: str = None,
                             enable_tracking: bool = True, enable_explain: bool = True,
                             enable_plotting: bool = True, excluded_features: List[str] = None) -> Dict[str, Any]:
        """Execute the complete AutoML pipeline"""
        try:
            pipeline_start_time = time.time()
            
            # Start tracking if enabled
            if enable_tracking:
                run_name = run_name or f"automl_{task_type}_{int(time.time())}"
                self.tracker.start_tracking(run_name, [task_type])
                logger.info(f"📊 Started tracking for run: {run_name}")
                # Enable run-scoped file logging into output_dir/logs/pipeline.log
                try:
                    run_dir = Path(self.config.output_dir)
                    logs_dir = run_dir / 'logs'
                    logs_dir.mkdir(parents=True, exist_ok=True)
                    fh = logging.FileHandler(logs_dir / 'pipeline.log')
                    fh.setLevel(logging.INFO)
                    fh.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
                    logging.getLogger().addHandler(fh)
                    logger.info(f"📝 File logging enabled: {logs_dir / 'pipeline.log'}")
                except Exception as fh_e:
                    logger.warning(f"⚠️ Could not enable run-scoped file logging: {fh_e}")
            
            logger.info("=" * 100)
            logger.info("🚀 STARTING COMPLETE AUTOML PIPELINE")
            logger.info("=" * 100)
            
            # Step 1: Data Preparation
            logger.info("\n" + "=" * 80)
            logger.info("STEP 1: DATA PREPARATION")
            logger.info("=" * 80)
            
            if enable_tracking:
                self.tracker.log_training_step("data_preparation", "started")
            
            data_start_time = time.time()
            # Persist task_type into config so downstream converters honor it
            try:
                setattr(self.config, 'task_type', task_type)
            except Exception:
                pass
            data_results = self.data_preprocessor.prepare_data(data_path, target_column, task_type, excluded_features)
            
            # Unpack the tuple returned by prepare_data
            train_frame, val_frame, test_frame, feature_columns, target_column = data_results
            
            data_duration = time.time() - data_start_time
            logger.info(f"✅ Data preparation completed in {data_duration:.2f}s")
            
            if enable_tracking:
                # Get shape for tracking
                train_shape = train_frame.shape if hasattr(train_frame, 'shape') else [0, 0]
                self.tracker.log_training_step("data_preparation", "completed", 
                                            {"duration": data_duration, "rows": train_shape[0]})
            
            # Step 2: Hyperparameter Tuning
            logger.info("\n" + "=" * 80)
            logger.info("STEP 2: HYPERPARAMETER TUNING")
            logger.info("=" * 80)
            
            if enable_tracking:
                self.tracker.log_training_step("hyperparameter_tuning", "started")
            
            hyper_start_time = time.time()
            hyper_results = self.hyper_tuner.perform_hyperparameter_search(
                train_frame, 
                val_frame,
                feature_columns, 
                target_column
            )
            
            if 'error' in hyper_results:
                logger.warning(f"⚠️ Hyperparameter tuning failed: {hyper_results['error']}")
                hyper_results = {}  # Continue without hyperparameter tuning
            else:
                hyper_duration = time.time() - hyper_start_time
                logger.info(f"✅ Hyperparameter tuning completed in {hyper_duration:.2f}s")
                
                if enable_tracking:
                    self.tracker.log_training_step("hyperparameter_tuning", "completed", 
                                                {"duration": hyper_duration, "models_tuned": len(hyper_results.get('tuned_models', {}))})
            
            # Step 3: Model Training
            logger.info("\n" + "=" * 80)
            logger.info("STEP 3: MODEL TRAINING")
            logger.info("=" * 80)

            if enable_tracking:
                self.tracker.log_training_step("model_training", "started")

            # --- Cluster health gate before training (doc-aligned) ---
            try:
                mt = getattr(self.trainer, 'model_trainer', None)
                if mt and hasattr(mt, '_cluster_health_check'):
                    if not mt._cluster_health_check():
                        logger.warning("⚠️ Cluster appears unhealthy before training; attempting recovery …")
                        if hasattr(mt, '_attempt_cluster_recovery'):
                            ok = mt._attempt_cluster_recovery(hard_restart=getattr(self.config, 'hard_restart_on_unhealthy', False))
                            if not ok:
                                raise RuntimeError("Cluster recovery failed before training.")
            except Exception as hg_e:
                logger.warning(f"⚠️ Pre-training health gate warning: {type(hg_e).__name__}: {hg_e}")

            training_start_time = time.time()
            try:
                training_results = self.trainer.execute_training_pipeline(
                    train_frame,
                    val_frame,
                    test_frame,
                    feature_columns,
                    target_column,
                    hyperparameter_results=hyper_results,
                    enable_cv=True,
                    enable_verification=True,
                    enable_explain=enable_explain,
                    enable_plotting=enable_plotting
                )
            except Exception as e_tr:
                # Retry once after attempting cluster recovery for common H2O connection failures
                err_msg = str(e_tr)
                needs_recovery = any(s in err_msg for s in [
                    'H2OConnectionError', 'HTTPConnectionPool', 'Failed to establish a new connection', 'Max retries exceeded'
                ])
                mt = getattr(self.trainer, 'model_trainer', None)
                if needs_recovery and mt and hasattr(mt, '_attempt_cluster_recovery'):
                    logger.warning(f"🔁 Training error detected ({type(e_tr).__name__}); attempting cluster recovery and one retry …")
                    try:
                        ok = mt._attempt_cluster_recovery(hard_restart=getattr(self.config, 'hard_restart_on_unhealthy', False))
                        if ok:
                            training_results = self.trainer.execute_training_pipeline(
                                train_frame,
                                val_frame,
                                test_frame,
                                feature_columns,
                                target_column,
                                hyperparameter_results=hyper_results,
                                enable_cv=True,
                                enable_verification=True,
                                enable_explain=enable_explain,
                                enable_plotting=enable_plotting
                            )
                        else:
                            raise
                    except Exception as e_retry:
                        raise RuntimeError(f"Training failed after recovery attempt: {type(e_retry).__name__}: {e_retry}") from e_tr
                else:
                    raise
            
            if 'error' in training_results:
                logger.error(f"❌ Model training failed: {training_results['error']}")
                return {'error': f"Model training failed: {training_results['error']}"}
            
            training_duration = time.time() - training_start_time
            logger.info(f"✅ Model training completed in {training_duration:.2f}s")
            
            if enable_tracking:
                self.tracker.log_training_step("model_training", "completed", 
                                            {"duration": training_duration, "models_trained": training_results.get('pipeline_summary', {}).get('total_models_trained', 0)})
            
            # Step 4: Additional Explainability (if not done in training)
            if enable_explain and not training_results.get('explain_results'):
                logger.info("\n" + "=" * 80)
                logger.info("STEP 4: EXPLAINABILITY")
                logger.info("=" * 80)
                
                if enable_tracking:
                    self.tracker.log_training_step("explainability", "started")
                
                explain_start_time = time.time()
                best_model = self.trainer.get_best_model()
                
                if best_model:
                    explain_results = self.explainer.explain(
                        best_model, 
                        test_frame,
                        feature_columns, 
                        target_column
                    )
                    
                    explain_duration = time.time() - explain_start_time
                    logger.info(f"✅ Explainability completed in {explain_duration:.2f}s")
                    
                    if enable_tracking:
                        self.tracker.log_training_step("explainability", "completed", {"duration": explain_duration})
                else:
                    logger.warning("⚠️ No best model available for explainability")
            
            # Step 5: Additional Plotting (if not done in training)
            if enable_plotting and not training_results.get('plotting_results'):
                logger.info("\n" + "=" * 80)
                logger.info("STEP 5: PLOTTING")
                logger.info("=" * 80)
                
                if enable_tracking:
                    self.tracker.log_training_step("plotting", "started")
                
                plot_start_time = time.time()
                aml = self.trainer.model_trainer.aml
                leaderboard = self.trainer.get_leaderboard()
                best_model = self.trainer.get_best_model()
                
                if all([aml, leaderboard, best_model]):
                    plotting_results = self.plot_manager.plot_all(
                        aml, leaderboard, best_model,
                        data_results['test_frame'],
                        data_results['feature_columns'],
                        data_results['target_column'],
                        training_results.get('explain_results')
                    )
                    
                    plot_duration = time.time() - plot_start_time
                    logger.info(f"✅ Plotting completed in {plot_duration:.2f}s")
                    
                    if enable_tracking:
                        self.tracker.log_training_step("plotting", "completed", {"duration": plot_duration})
                else:
                    logger.warning("⚠️ Missing components for plotting")
            
            # Step 6: Save Models and Artifacts
            logger.info("\n" + "=" * 80)
            logger.info("STEP 6: SAVING MODELS AND ARTIFACTS")
            logger.info("=" * 80)
            
            if enable_tracking:
                self.tracker.log_training_step("artifact_saving", "started")
            
            save_start_time = time.time()
            
            # Save models using tracking system
            all_models = self.trainer.get_all_models()
            if all_models:
                save_results = self.tracker.save_models(all_models, self.config.output_dir)
                logger.info(f"✅ Models saved: {save_results} models")
            
            # Save tracking results
            if enable_tracking:
                tracking_files = self.tracker.save_tracking_results(self.config.output_dir)
                logger.info(f"✅ Tracking results saved: {len(tracking_files)} files")
            
            save_duration = time.time() - save_start_time
            logger.info(f"✅ Artifact saving completed in {save_duration:.2f}s")
            
            if enable_tracking:
                self.tracker.log_training_step("artifact_saving", "completed", {"duration": save_duration})
            
            # Export performance metrics to CSV BEFORE completing tracking
            if enable_tracking:
                try:
                    # 1) Export leaderboard to CSV first so downstream exporters can merge/fallback
                    if hasattr(self.trainer, 'aml') and self.trainer.aml is not None:
                        leaderboard_csv = self.tracker.performance_logger.export_leaderboard_to_csv(
                            self.trainer.aml.leaderboard, self.config.output_dir
                        )
                        if leaderboard_csv:
                            logger.info(f"✅ AutoML Leaderboard exported to CSV: {leaderboard_csv}")
                        else:
                            logger.warning("⚠️ Failed to export AutoML Leaderboard to CSV.")
                    else:
                        logger.warning("⚠️ AutoML object or leaderboard not available for CSV export.")

                    # 2) Export individual model performance metrics
                    csv_path = self.tracker.performance_logger.export_model_performance_to_csv(self.config.output_dir)
                    if csv_path:
                        logger.info(f"✅ Individual model performance exported to CSV: {csv_path}")
                    else:
                        logger.warning("⚠️ Failed to export individual model performance to CSV")

                    # 3) Export consolidated model performance CSV (can now fallback to leaderboard)
                    consolidated_csv = self.tracker.performance_logger.export_consolidated_model_performance_to_csv(
                        self.config.output_dir
                    )
                    if consolidated_csv:
                        logger.info(f"✅ Consolidated model performance exported: {consolidated_csv}")
                    else:
                        logger.warning("⚠️ Consolidated model performance CSV not created.")
                except Exception as e:
                    logger.error(f"❌ Error during CSV export of performance metrics: {e}")
            
            # Optional: export H2O native experiment assets
            try:
                aml_obj = getattr(self.trainer, 'aml', None)
                if aml_obj is not None:
                    native_dir = Path(self.config.output_dir) / 'h2o_native_experiment'
                    native_dir.mkdir(parents=True, exist_ok=True)
                    # Leaderboard CSV via pandas
                    try:
                        lb = aml_obj.leaderboard
                        if lb is not None and hasattr(lb, 'as_data_frame'):
                            lb.as_data_frame().to_csv(native_dir / 'leaderboard.csv', index=False)
                    except Exception as _e:
                        logger.debug(f"Leaderboard native export skipped: {_e}")
                    # Best model _model_json dump for auditability
                    try:
                        best = self.trainer.get_best_model()
                        if best is not None and hasattr(best, '_model_json'):
                            import json as _json
                            with open(native_dir / 'best_model_model_json.json', 'w') as f:
                                _json.dump(best._model_json, f, default=str, indent=2)
                    except Exception as _e:
                        logger.debug(f"Best model json export skipped: {_e}")
                    logger.info(f"📦 H2O native experiment assets exported to {native_dir}")
            except Exception as ne:
                logger.debug(f"Skipping H2O native experiment export: {ne}")

            # Log key metrics to MLflow before completing tracking
            if enable_tracking and getattr(self.tracker, 'mlflow_tracker', None):
                try:
                    # Best model metrics
                    best_model = self.trainer.get_best_model()
                    lb = self.trainer.get_leaderboard()
                    metrics_to_log = {}
                    # Leaderboard size
                    try:
                        if lb is not None and hasattr(lb, 'nrows'):
                            metrics_to_log['leaderboard_size'] = int(lb.nrows)
                    except Exception:
                        pass
                    # Pick task-aware primary metric from evaluation summary if possible
                    try:
                        eval_res = self.trainer.get_evaluation_results() or {}
                        perf_sum = eval_res.get('model_comparison', {}).get('performance_summary', {})
                        # Fallbacks handled below
                    except Exception:
                        perf_sum = {}
                    # Extract duration totals
                    try:
                        metrics_to_log['data_prep_seconds'] = float(data_duration)
                        metrics_to_log['hyperparam_seconds'] = float(hyper_duration if 'hyper_duration' in locals() else 0)
                        metrics_to_log['training_seconds'] = float(training_duration)
                        metrics_to_log['pipeline_seconds'] = float(time.time() - pipeline_start_time)
                    except Exception:
                        pass
                    # Attempt to read best model metric from consolidated CSV
                    try:
                        import pandas as _pd
                        perf_csv = self.tracker.performance_logger.export_consolidated_model_performance_to_csv(self.config.output_dir)
                        if perf_csv:
                            df = _pd.read_csv(perf_csv)
                            if not df.empty:
                                # Prefer RMSE, else AUC, else R2
                                if 'rmse' in df.columns and df['rmse'].notna().any():
                                    metrics_to_log['best_rmse'] = float(df['rmse'].min())
                                if 'auc' in df.columns and df['auc'].notna().any():
                                    metrics_to_log['best_auc'] = float(df['auc'].max())
                                if 'r2' in df.columns and df['r2'].notna().any():
                                    metrics_to_log['best_r2'] = float(df['r2'].max())
                    except Exception:
                        pass
                    # Log metrics to MLflow
                    self.tracker.mlflow_tracker.log_metrics(metrics_to_log)
                except Exception:
                    pass

            # Complete tracking (ensure correct arg order: run_id, final_status)
            if enable_tracking:
                self.tracker.complete_tracking(self.tracker.current_run_id, "completed")
            
            # Generate final summary
            pipeline_duration = time.time() - pipeline_start_time
            final_summary = {
                'pipeline_status': 'completed',
                'total_duration': pipeline_duration,
                'data_preparation': {
                    'duration': data_duration,
                    'final_shape': [len(train_frame), len(feature_columns)] if 'train_frame' in locals() and 'feature_columns' in locals() else [0, 0],
                    'features': len(feature_columns) if 'feature_columns' in locals() else 0,
                    'target_column': target_column if 'target_column' in locals() else 'Unknown'
                },
                'hyperparameter_tuning': {
                    'duration': hyper_duration if 'hyper_duration' in locals() else 0,
                    'models_tuned': len(hyper_results.get('tuned_models', {})) if hyper_results else 0
                },
                'model_training': {
                    'duration': training_duration,
                    'models_trained': training_results.get('pipeline_summary', {}).get('total_models_trained', 0) if isinstance(training_results, dict) else 0,
                    'best_model': training_results.get('pipeline_summary', {}).get('best_model_id', 'Unknown') if isinstance(training_results, dict) else 'Unknown',
                    'best_algorithm': training_results.get('pipeline_summary', {}).get('best_algorithm', 'Unknown') if isinstance(training_results, dict) else 'Unknown'
                },
                'output_directory': self.config.output_dir,
                'run_name': run_name if enable_tracking else None
            }
            
            logger.info("\n" + "=" * 100)
            logger.info("🎉 AUTOML PIPELINE COMPLETED SUCCESSFULLY!")
            logger.info("=" * 100)
            logger.info(f"⏱️ Total Pipeline Duration: {pipeline_duration:.2f} seconds")
            logger.info(f"📊 Models Trained: {final_summary['model_training']['models_trained']}")
            logger.info(f"🏆 Best Model: {final_summary['model_training']['best_model']}")
            logger.info(f"🔧 Best Algorithm: {final_summary['model_training']['best_algorithm']}")
            logger.info(f"📁 Output Directory: {self.config.output_dir}")
            
            # Cleanly shutdown local H2O cluster if running (successful path)
            try:
                import h2o
                try:
                    h2o.cluster().shutdown()
                except Exception:
                    h2o.shutdown(prompt=False)
            except Exception:
                pass
            return final_summary
            
        except Exception as e:
            logger.error(f"❌ Pipeline execution failed: {e}")
            
            if enable_tracking:
                # Mark run as failed with correct arg order
                self.tracker.complete_tracking(self.tracker.current_run_id, "failed")
            
            try:
                import h2o
                # Prefer cluster API when available
                try:
                    h2o.cluster().shutdown()
                except Exception:
                    h2o.shutdown(prompt=False)
            except Exception:
                pass
            return {'error': str(e)}
    
    def run_data_preparation_only(self, data_path: str, target_column: str, 
                                 task_type: str = "auto") -> Dict[str, Any]:
        """Run only the data preparation step"""
        try:
            logger.info("🔧 Running data preparation only...")
            return self.data_preprocessor.prepare_data(data_path, target_column, task_type)
        except Exception as e:
            logger.error(f"❌ Data preparation failed: {e}")
            return {'error': str(e)}
    
    def run_hyperparameter_tuning_only(self, data_path: str, target_column: str,
                                      task_type: str = "auto") -> Dict[str, Any]:
        """Run only the hyperparameter tuning step"""
        try:
            logger.info("🔧 Running hyperparameter tuning only...")
            
            # Prepare data first
            data_results = self.data_preprocessor.prepare_data(data_path, target_column, task_type)
            if 'error' in data_results:
                return data_results
            
            # Run hyperparameter tuning
            return self.hyper_tuner.tune_hyperparameters(
                data_results['train_frame'],
                data_results['val_frame'],
                data_results['feature_columns'],
                data_results['target_column']
            )
        except Exception as e:
            logger.error(f"❌ Hyperparameter tuning failed: {e}")
            return {'error': str(e)}
    
    def run_training_only(self, data_path: str, target_column: str,
                         task_type: str = "auto", hyperparameter_results: Dict = None) -> Dict[str, Any]:
        """Run only the model training step"""
        try:
            logger.info("🔧 Running model training only...")
            
            # Prepare data first
            data_results = self.data_preprocessor.prepare_data(data_path, target_column, task_type)
            if 'error' in data_results:
                return data_results
            
            # Run training
            return self.trainer.execute_training_pipeline(
                data_results['train_frame'],
                data_results['val_frame'],
                data_results['test_frame'],
                data_results['feature_columns'],
                data_results['target_column'],
                hyperparameter_results=hyperparameter_results
            )
        except Exception as e:
            logger.error(f"❌ Model training failed: {e}")
            return {'error': str(e)}
    
    def get_pipeline_status(self) -> Dict[str, Any]:
        """Get current pipeline status"""
        return {
            'config': self.config.__dict__ if hasattr(self.config, '__dict__') else str(self.config),
            'tracking_active': self.tracker.tracking_active if hasattr(self.tracker, 'tracking_active') else False,
            'current_run_id': getattr(self.tracker, 'current_run_id', None)
        }

def main():
    """Main entry point for the AutoML pipeline"""
    parser = argparse.ArgumentParser(description="Enhanced AutoML Pipeline")
    
    # Data arguments
    parser.add_argument("--data_path", required=True, help="Path to input data file")
    parser.add_argument("--target_column", required=True, help="Name of target column")
    parser.add_argument("--task_type", default="auto", choices=["auto", "classification", "regression"], 
                       help="Type of machine learning task")
    
    # Configuration arguments
    parser.add_argument("--config", help="Path to configuration file")
    parser.add_argument("--output_dir", help="Output directory for results")
    parser.add_argument("--run_name", help="Name for this experiment run")
    
    # Pipeline control arguments
    parser.add_argument("--data_only", action="store_true", help="Run only data preparation")
    parser.add_argument("--hyper_only", action="store_true", help="Run only hyperparameter tuning")
    parser.add_argument("--train_only", action="store_true", help="Run only model training")
    
    # Feature flags
    parser.add_argument("--no_tracking", action="store_true", help="Disable experiment tracking")
    parser.add_argument("--no_explain", action="store_true", help="Disable model explainability")
    parser.add_argument("--no_plotting", action="store_true", help="Disable plotting and visualization")
    
    args = parser.parse_args()
    
    try:
        # Initialize pipeline
        pipeline = AutoMLPipeline(config_path=args.config, output_dir=args.output_dir)
        
        # Run appropriate pipeline mode
        if args.data_only:
            results = pipeline.run_data_preparation_only(args.data_path, args.target_column, args.task_type)
        elif args.hyper_only:
            results = pipeline.run_hyperparameter_tuning_only(args.data_path, args.target_column, args.task_type)
        elif args.train_only:
            results = pipeline.run_training_only(args.data_path, args.target_column, args.task_type)
        else:
            # Run complete pipeline
            results = pipeline.run_complete_pipeline(
                data_path=args.data_path,
                target_column=args.target_column,
                task_type=args.task_type,
                run_name=args.run_name,
                enable_tracking=not args.no_tracking,
                enable_explain=not args.no_explain,
                enable_plotting=not args.no_plotting
            )
        
        # Print results
        if 'error' in results:
            logger.error(f"❌ Pipeline failed: {results['error']}")
            sys.exit(1)
        else:
            logger.info("✅ Pipeline completed successfully!")
            logger.info(f"📁 Results saved to: {pipeline.config.output_dir}")
            
    except Exception as e:
        logger.error(f"❌ Pipeline initialization failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main() 