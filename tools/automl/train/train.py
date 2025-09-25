#!/usr/bin/env python3
"""
Main Training Module for Enhanced AutoML

This module orchestrates all training functionality including:
- Model training with H2O AutoML
- Cross-validation execution
- Model evaluation and comparison
- Model verification and validation
- Training pipeline management
- Results aggregation and reporting
"""

import logging
import time
import warnings
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
import json

# Import specialized training modules
from .model_trainer import ModelTrainer
from .cross_validation import CrossValidator
from .model_evaluator import ModelEvaluator
from .model_verifier import ModelVerifier
# Note: These imports will be handled by the main orchestrator
# from ..explain.orchestrator import ModelExplainer
# from ..plot.orchestrator import PlotManager

# Suppress warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

class AutoMLTrainer:
    """Main orchestrator for AutoML training pipeline"""
    
    def __init__(self, config, performance_logger=None):
        self.config = config
        self.performance_logger = performance_logger
        
        # Initialize specialized components
        self.model_trainer = ModelTrainer(config, performance_logger)
        self.cross_validator = CrossValidator(config)
        self.model_evaluator = ModelEvaluator(config)
        self.model_verifier = ModelVerifier(config)
        # Note: explain and plot modules will be initialized by main orchestrator
        self.model_explainer = None
        self.plot_manager = None
        
        # Training state
        self.training_completed = False
        self.training_results = {}
        self.cv_results = {}
        self.evaluation_results = {}
        self.verification_results = {}
        self.explain_results = {}
        self.plotting_results = {}
        self.pipeline_start_time = None
        self.pipeline_end_time = None
        
        # Expose underlying H2O AutoML and leaderboard for external consumers
        # (forwarders to ModelTrainer holdings)
        # Note: also provided as @property accessors below
        # to avoid state desync across lifecycle.
        
    def execute_training_pipeline(self, train_frame, val_frame, test_frame, 
                                 feature_columns: List[str], target_column: str,
                                 hyperparameter_results: Dict = None,
                                 enable_cv: bool = True,
                                 cv_strategy: str = 'stratified',
                                 enable_verification: bool = True,
                                 enable_explain: bool = True,
                                 enable_plotting: bool = True) -> Dict[str, Any]:
        """Execute complete training pipeline"""
        try:
            logger.info("🚀 Starting complete AutoML training pipeline...")
            self.pipeline_start_time = time.time()
            
            # Step 1: Model Training
            logger.info("=" * 80)
            logger.info("STEP 1: MODEL TRAINING")
            logger.info("=" * 80)

            # --- Cluster health gate before training (doc-aligned) ---
            try:
                mt = self.model_trainer
                if hasattr(mt, '_cluster_health_check') and not mt._cluster_health_check():
                    logger.warning("⚠️ Cluster appears unhealthy before training; attempting recovery …")
                    if hasattr(mt, '_attempt_cluster_recovery'):
                        ok = mt._attempt_cluster_recovery(hard_restart=getattr(self.config, 'hard_restart_on_unhealthy', False))
                        if not ok:
                            raise RuntimeError("Cluster recovery failed before training.")
            except Exception as hg_e:
                logger.warning(f"⚠️ Pre-training health gate warning: {type(hg_e).__name__}: {hg_e}")

            try:
                training_results = self.model_trainer.train_automl(
                    train_frame, val_frame, test_frame, feature_columns, target_column, hyperparameter_results
                )
            except Exception as e_tr:
                # Retry once after attempting cluster recovery for common H2O connection failures
                err_msg = str(e_tr)
                needs_recovery = any(s in err_msg for s in [
                    'H2OConnectionError', 'HTTPConnectionPool', 'Failed to establish a new connection', 'Max retries exceeded'
                ])
                mt = self.model_trainer
                if needs_recovery and hasattr(mt, '_attempt_cluster_recovery'):
                    logger.warning(f"🔁 Training error detected ({type(e_tr).__name__}); attempting cluster recovery and one retry …")
                    try:
                        ok = mt._attempt_cluster_recovery(hard_restart=getattr(self.config, 'hard_restart_on_unhealthy', False))
                        if ok:
                            training_results = self.model_trainer.train_automl(
                                train_frame, val_frame, test_frame, feature_columns, target_column, hyperparameter_results
                            )
                        else:
                            raise
                    except Exception as e_retry:
                        raise RuntimeError(f"Training failed after recovery attempt: {type(e_retry).__name__}: {e_retry}") from e_tr
                else:
                    raise

            if 'error' in training_results:
                logger.error(f"❌ Training failed: {training_results['error']}")
                return {'error': f"Training failed: {training_results['error']}"}
            
            self.training_results = training_results
            logger.info("✅ Model training completed successfully")
            
            # Step 2: Cross-Validation (if enabled)
            if enable_cv:
                logger.info("=" * 80)
                logger.info("STEP 2: CROSS-VALIDATION")
                logger.info("=" * 80)
                
                cv_results = self._execute_cross_validation(
                    train_frame, feature_columns, target_column, cv_strategy
                )
                
                if 'error' not in cv_results:
                    self.cv_results = cv_results
                    logger.info("✅ Cross-validation completed successfully")
                else:
                    logger.warning(f"⚠️ Cross-validation failed: {cv_results['error']}")
            
            # Step 3: Model Evaluation
            logger.info("=" * 80)
            logger.info("STEP 3: MODEL EVALUATION")
            logger.info("=" * 80)
            
            evaluation_results = self._execute_model_evaluation(
                training_results, test_frame, feature_columns, target_column
            )
            
            if 'error' not in evaluation_results:
                self.evaluation_results = evaluation_results
                logger.info("✅ Model evaluation completed successfully")
                # MLflow: log per-model metrics and write test predictions artifact if available
                try:
                    if getattr(self.config, 'mlflow_enabled', False):
                        from ..tracking.mlflow_tracker import MLflowTracker
                        t = MLflowTracker(self.config)
                        if hasattr(t, 'mlflow') and t.mlflow.active_run() is not None:
                            # Log performance metrics already captured in performance_logger via tracker
                            # Optionally log prediction outputs for the best model
                            best = training_results.get('best_model')
                            if best is not None and test_frame is not None:
                                # Try to generate predictions frame and log as artifact
                                try:
                                    preds = best.predict(test_frame)
                                    t.log_predictions_artifact(preds.as_data_frame(), name='test_predictions.csv')
                                except Exception:
                                    pass
                except Exception:
                    pass
            else:
                logger.warning(f"⚠️ Model evaluation failed: {evaluation_results['error']}")
            
            # Step 4: Model Verification (if enabled)
            if enable_verification:
                logger.info("=" * 80)
                logger.info("STEP 4: MODEL VERIFICATION")
                logger.info("=" * 80)
                
                verification_results = self._execute_model_verification(
                    training_results, test_frame, feature_columns, target_column
                )
                
                if 'error' not in verification_results:
                    self.verification_results = verification_results
                    logger.info("✅ Model verification completed successfully")
                else:
                    logger.warning(f"⚠️ Model verification failed: {verification_results['error']}")
            
            # Step 5: Explainability (if enabled)
            if enable_explain:
                logger.info("=" * 80)
                logger.info("STEP 5: EXPLAINABILITY")
                logger.info("=" * 80)
                
                explain_results = self._execute_explainability(
                    training_results, test_frame, feature_columns, target_column
                )
                
                if 'error' not in explain_results:
                    self.explain_results = explain_results
                    logger.info("✅ Explainability completed successfully")
                else:
                    logger.warning(f"⚠️ Explainability failed: {explain_results['error']}")
            
            # Step 6: Plotting (if enabled)
            if enable_plotting:
                logger.info("=" * 80)
                logger.info("STEP 6: PLOTTING")
                logger.info("=" * 80)
                
                plotting_results = self._execute_plotting(
                    training_results, test_frame, feature_columns, target_column
                )
                
                if 'error' not in plotting_results:
                    self.plotting_results = plotting_results
                    logger.info("✅ Plotting completed successfully")
                else:
                    logger.warning(f"⚠️ Plotting failed: {plotting_results['error']}")
            
            # Step 7: Generate Final Report
            logger.info("=" * 80)
            logger.info("STEP 7: GENERATING FINAL REPORT")
            logger.info("=" * 80)
            
            # Mark training as completed BEFORE generating report so recommendations are correct
            self.training_completed = True

            final_report = self._generate_final_report()
            
            self.pipeline_end_time = time.time()
            final_report['pipeline_execution_time'] = self.pipeline_end_time - self.pipeline_start_time
            
            logger.info("🎉 Complete training pipeline executed successfully!")
            logger.info(f"⏱️ Total execution time: {final_report['pipeline_execution_time']:.2f} seconds")
            
            return final_report
            
        except Exception as e:
            logger.error(f"❌ Training pipeline failed: {e}")
            return {'error': str(e)}
    
    def _execute_cross_validation(self, train_frame, feature_columns: List[str], 
                                 target_column: str, cv_strategy: str) -> Dict[str, Any]:
        """Execute cross-validation for the best model"""
        try:
            logger.info(f"🔄 Executing cross-validation with strategy: {cv_strategy}")
            
            # Get the best model from training results
            best_model = self.training_results.get('best_model')
            if best_model is None:
                logger.warning("⚠️ No best model available for cross-validation")
                return {'error': 'No best model available'}
            
            # Avoid using StackedEnsemble directly in CV folds (requires base models)
            try:
                algo_name = getattr(best_model, 'algo', '') or ''
                if isinstance(algo_name, str) and algo_name.lower() == 'stackedensemble':
                    logger.info("ℹ️ Best model is StackedEnsemble; selecting a non-ensemble model for CV")
                    # Prefer a strong single estimator from trained models
                    preferred_order = ['GBM', 'DRF', 'GLM', 'XRT', 'DeepLearning']
                    all_models: Dict[str, Any] = self.training_results.get('all_models', {})
                    chosen = None
                    # First pass: use stored model objects with algorithm metadata
                    for pref in preferred_order:
                        for mid, mi in all_models.items():
                            alg = str(mi.get('algorithm', '')).lower()
                            if alg == pref.lower():
                                mobj = mi.get('model')
                                if mobj is not None:
                                    chosen = mobj
                                    break
                        if chosen is not None:
                            break
                    # Fallback: keep the best non-ensemble from leaderboard via h2o.get_model if needed
                    if chosen is None:
                        try:
                            import h2o
                            lb = self.model_trainer.leaderboard
                            if lb is not None:
                                df = lb.as_data_frame()
                                for _, row in df.iterrows():
                                    mid = row.get('model_id')
                                    algo = str(row.get('algo', '')).lower()
                                    if algo != 'stackedensemble':
                                        chosen = h2o.get_model(mid)
                                        if chosen is not None:
                                            break
                        except Exception:
                            pass
                    if chosen is not None:
                        best_model = chosen
                        logger.info(f"✅ Using {getattr(best_model, 'algo', 'unknown')} for cross-validation")
            except Exception:
                # If any detection fails, proceed with the best_model as-is
                pass

            # Execute cross-validation
            cv_results = self.cross_validator.perform_cross_validation(
                best_model, train_frame, feature_columns, target_column, cv_strategy
            )
            
            return cv_results
            
        except Exception as e:
            logger.error(f"❌ Cross-validation execution failed: {e}")
            return {'error': str(e)}
    
    def _execute_model_evaluation(self, training_results: Dict[str, Any], test_frame, 
                                 feature_columns: List[str], target_column: str) -> Dict[str, Any]:
        """Execute comprehensive model evaluation"""
        try:
            logger.info("📊 Executing comprehensive model evaluation...")
            
            # Get all models from training results
            all_models = training_results.get('all_models', {})
            
            if not all_models:
                logger.warning("⚠️ No models available for evaluation")
                return {'error': 'No models available for evaluation'}
            
            # Evaluate all models
            evaluation_results = self.model_evaluator.evaluate_multiple_models(
                all_models, test_frame, feature_columns, target_column
            )
            
            return evaluation_results
            
        except Exception as e:
            logger.error(f"❌ Model evaluation execution failed: {e}")
            return {'error': str(e)}
    
    def _execute_model_verification(self, training_results: Dict[str, Any], test_frame, 
                                   feature_columns: List[str], target_column: str) -> Dict[str, Any]:
        """Execute comprehensive model verification"""
        try:
            logger.info("🔍 Executing comprehensive model verification...")
            
            # Get all models from training results
            all_models = training_results.get('all_models', {})
            
            if not all_models:
                logger.warning("⚠️ No models available for verification")
                return {'error': 'No models available for verification'}
            
            # Verify all models
            verification_results = self.model_verifier.verify_model_training(
                all_models, test_frame, feature_columns, target_column
            )
            
            return verification_results
            
        except Exception as e:
            logger.error(f"❌ Model verification execution failed: {e}")
            return {'error': str(e)}
    
    def _execute_explainability(self, training_results: Dict[str, Any], test_frame, 
                                feature_columns: List[str], target_column: str) -> Dict[str, Any]:
        """Execute model explainability for the best model and save report"""
        try:
            logger.info("🔬 Executing explainability on best model...")
            
            if self.model_explainer is None:
                logger.warning("⚠️ Explainability module not initialized")
                return {'error': 'Explainability module not available'}
            
            best_model = training_results.get('best_model')
            if best_model is None:
                logger.warning("⚠️ No best model available for explainability")
                return {'error': 'No best model available'}
            
            explain_report = self.model_explainer.explain(best_model, test_frame, feature_columns, target_column)
            # Save explain report under run directory
            try:
                self.model_explainer.save_report(self.config.output_dir)
            except Exception as e:
                logger.debug(f"Failed to save explain report: {e}")
            
            return explain_report
            
        except Exception as e:
            logger.error(f"❌ Explainability execution failed: {e}")
            return {'error': str(e)}

    def _execute_plotting(self, training_results: Dict[str, Any], test_frame,
                          feature_columns: List[str], target_column: str) -> Dict[str, Any]:
        """Execute plotting using PlotManager and return artifact paths"""
        try:
            logger.info("🖼️ Generating plots...")
            
            if self.plot_manager is None:
                logger.warning("⚠️ Plotting module not initialized")
                return {'error': 'Plotting module not available'}
            
            # Gather required artifacts
            aml = self.model_trainer.aml
            leaderboard = self.model_trainer.leaderboard
            best_model = training_results.get('best_model')
            if best_model is None or leaderboard is None:
                return {'error': 'Missing model or leaderboard for plotting'}
            artifacts = self.plot_manager.plot_all(
                aml, leaderboard, best_model, test_frame, feature_columns, target_column, self.explain_results or None
            )
            return artifacts
        except Exception as e:
            logger.error(f"❌ Plotting execution failed: {e}")
            return {'error': str(e)}
    
    def _generate_final_report(self) -> Dict[str, Any]:
        """Generate comprehensive final training report"""
        try:
            logger.info("📋 Generating comprehensive final report...")
            
            report = {
                'pipeline_summary': {
                    'training_completed': self.training_completed,
                    'total_models_trained': len(self.training_results.get('all_models', {})),
                    'best_model_id': self._get_best_model_id(),
                    'best_algorithm': self._get_best_algorithm(),
                    'feature_count': len(self.training_results.get('feature_columns', [])),
                    'target_column': self.training_results.get('target_column', 'Unknown')
                },
                'training_results': self._summarize_training_results(),
                'cross_validation_results': self._summarize_cv_results(),
                'evaluation_results': self._summarize_evaluation_results(),
                'verification_results': self._summarize_verification_results(),
                'explain_results': self._summarize_explain_results(),
                'plotting_results': self._summarize_plotting_results(),
                'model_performance_summary': self._generate_performance_summary(),
                'recommendations': self._generate_recommendations()
            }
            
            logger.info("✅ Final report generated successfully")
            return report
            
        except Exception as e:
            logger.error(f"❌ Failed to generate final report: {e}")
            return {'error': str(e)}
    
    def _get_best_model_id(self) -> str:
        """Get the best model ID"""
        try:
            best_model = self.training_results.get('best_model')
            if best_model:
                return getattr(best_model, 'model_id', str(best_model))
            return 'Unknown'
        except Exception as e:
            logger.debug(f"Could not get best model ID: {e}")
            return 'Unknown'
    
    def _get_best_algorithm(self) -> str:
        """Get the best algorithm"""
        try:
            best_model = self.training_results.get('best_model')
            if best_model:
                return getattr(best_model, 'algo', 'Unknown')
            return 'Unknown'
        except Exception as e:
            logger.debug(f"Could not get best algorithm: {e}")
            return 'Unknown'
    
    def _summarize_training_results(self) -> Dict[str, Any]:
        """Summarize training results"""
        try:
            training_summary = self.training_results.get('training_summary', {})
            
            summary = {
                'total_models': training_summary.get('total_models', 0),
                'algorithms_used': training_summary.get('algorithms_used', []),
                'best_model_id': training_summary.get('best_model_id', 'Unknown'),
                'best_algorithm': training_summary.get('best_algorithm', 'Unknown'),
                'training_duration': training_summary.get('training_duration', 0),
                'average_training_time': training_summary.get('average_training_time', 0)
            }
            
            return summary
            
        except Exception as e:
            logger.debug(f"Could not summarize training results: {e}")
            return {}
    
    def _summarize_cv_results(self) -> Dict[str, Any]:
        """Summarize cross-validation results"""
        try:
            if not self.cv_results:
                return {'status': 'not_executed'}
            
            cv_summary = self.cross_validator.get_cv_summary()
            
            summary = {
                'status': 'completed',
                'total_strategies': cv_summary.get('total_strategies', 0),
                'strategies': cv_summary.get('strategies', []),
                'total_folds': cv_summary.get('total_folds', 0),
                'successful_folds': cv_summary.get('successful_folds', 0),
                'metrics_available': cv_summary.get('metrics_available', [])
            }
            
            return summary
            
        except Exception as e:
            logger.debug(f"Could not summarize CV results: {e}")
            return {'status': 'error', 'error': str(e)}
    
    def _summarize_evaluation_results(self) -> Dict[str, Any]:
        """Summarize evaluation results"""
        try:
            if not self.evaluation_results:
                return {'status': 'not_executed'}
            
            evaluation_summary = self.evaluation_results.get('model_comparison', {}).get('performance_summary', {})
            
            summary = {
                'status': 'completed',
                'total_models': evaluation_summary.get('total_models', 0),
                'classification_models': evaluation_summary.get('classification_models', 0),
                'regression_models': evaluation_summary.get('regression_models', 0),
                'successful_evaluations': evaluation_summary.get('successful_evaluations', 0),
                'failed_evaluations': evaluation_summary.get('failed_evaluations', 0),
                'available_metrics': evaluation_summary.get('available_metrics', [])
            }
            
            return summary
            
        except Exception as e:
            logger.debug(f"Could not summarize evaluation results: {e}")
            return {'status': 'error', 'error': str(e)}
    
    def _summarize_verification_results(self) -> Dict[str, Any]:
        """Summarize verification results"""
        try:
            if not self.verification_results:
                return {'status': 'not_executed'}
            
            verification_summary = self.verification_results.get('summary', {})
            
            summary = {
                'status': 'completed',
                'total_models': verification_summary.get('total_models', 0),
                'verified_models': verification_summary.get('verified_models', 0),
                'verification_rate': verification_summary.get('verification_rate_percentage', 0),
                'status_distribution': verification_summary.get('status_distribution', {}),
                'algorithm_distribution': verification_summary.get('algorithm_distribution', {})
            }
            
            return summary
            
        except Exception as e:
            logger.debug(f"Could not summarize verification results: {e}")
            return {'status': 'error', 'error': str(e)}
    
    def _summarize_explain_results(self) -> Dict[str, Any]:
        """Summarize explainability results"""
        try:
            if not self.explain_results:
                return {'status': 'not_executed'}
            
            summary = {
                'status': 'completed',
                'global_available': bool(self.explain_results.get('global_explain', {}).get('available', False)),
                'shap_available': bool(self.explain_results.get('predict_contributions', {}).get('available', False)),
                'permutation_available': bool(self.explain_results.get('permutation_importance', {}).get('available', False)),
                'pdp_available': bool(self.explain_results.get('pdp', {}).get('available', False))
            }
            return summary
        
        except Exception as e:
            logger.debug(f"Could not summarize explain results: {e}")
            return {'status': 'error', 'error': str(e)}

    def _summarize_plotting_results(self) -> Dict[str, Any]:
        """Summarize plotting artifacts"""
        try:
            if not self.plotting_results:
                return {'status': 'not_executed'}
            
            summary = {'status': 'completed'}
            # Count artifacts per category
            if 'leaderboard' in self.plotting_results and self.plotting_results['leaderboard']:
                summary['leaderboard_plot'] = True
            if 'classification' in self.plotting_results:
                summary['classification_plots'] = len(self.plotting_results['classification'])
            if 'regression' in self.plotting_results:
                summary['regression_plots'] = len(self.plotting_results['regression'])
            if 'importance' in self.plotting_results:
                summary['importance_plots'] = len(self.plotting_results['importance'])
            return summary
        except Exception as e:
            logger.debug(f"Could not summarize plotting results: {e}")
            return {'status': 'error', 'error': str(e)}
    
    def _generate_performance_summary(self) -> Dict[str, Any]:
        """Generate performance summary across all models"""
        try:
            performance_summary = {}
            
            # Get best models by task type
            if self.evaluation_results:
                best_classification = self.model_evaluator.get_best_model_by_task('classification')
                best_regression = self.model_evaluator.get_best_model_by_task('regression')
                
                if best_classification:
                    class_metrics = self.model_evaluator.get_evaluation_results(best_classification)
                    performance_summary['best_classification'] = {
                        'model_id': best_classification,
                        'metrics': class_metrics.get('performance_metrics', {})
                    }
                
                if best_regression:
                    reg_metrics = self.model_evaluator.get_evaluation_results(best_regression)
                    performance_summary['best_regression'] = {
                        'model_id': best_regression,
                        'metrics': reg_metrics.get('performance_metrics', {})
                    }
            
            return performance_summary
            
        except Exception as e:
            logger.debug(f"Could not generate performance summary: {e}")
            return {}
    
    def _generate_recommendations(self) -> List[str]:
        """Generate recommendations based on training results"""
        try:
            recommendations = []
            
            # Check training success
            if self.training_completed:
                recommendations.append("✅ Training pipeline completed successfully")
                
                # Check model count
                total_models = len(self.training_results.get('all_models', {}))
                if total_models > 0:
                    recommendations.append(f"🎯 {total_models} models trained successfully")
                
                # Check cross-validation
                if self.cv_results:
                    recommendations.append("🔄 Cross-validation completed successfully")
                else:
                    recommendations.append("⚠️ Consider enabling cross-validation for better model validation")
                
                # Check evaluation
                if self.evaluation_results:
                    recommendations.append("📊 Model evaluation completed successfully")
                else:
                    recommendations.append("⚠️ Model evaluation failed - check for issues")
                
                # Check verification
                if self.verification_results:
                    verification_rate = self.model_verifier.get_verification_rate()
                    if verification_rate >= 80:
                        recommendations.append(f"✅ Model verification completed successfully ({verification_rate}% pass rate)")
                    else:
                        recommendations.append(f"⚠️ Model verification completed but {verification_rate}% pass rate - investigate failed models")
                else:
                    recommendations.append("⚠️ Consider enabling model verification for quality assurance")
                
                # Explainability
                if self.explain_results:
                    rec_bits = []
                    if self.explain_results.get('predict_contributions', {}).get('available', False):
                        rec_bits.append('SHAP')
                    if self.explain_results.get('permutation_importance', {}).get('available', False):
                        rec_bits.append('Permutation Importance')
                    if self.explain_results.get('pdp', {}).get('available', False):
                        rec_bits.append('PDP')
                    if rec_bits:
                        recommendations.append("🧠 Explainability artifacts available: " + ", ".join(rec_bits))
                    else:
                        recommendations.append("⚠️ Explainability attempted but no artifacts available")
                else:
                    recommendations.append("💡 Enable explainability to generate SHAP/PDP insights")
                
                # Plotting
                if self.plotting_results:
                    recommendations.append("🖼️ Plots generated for leaderboard/metrics/importance")
                else:
                    recommendations.append("💡 Enable plotting to visualize results")
                
                # Performance recommendations
                if self.evaluation_results:
                    best_classification = self.model_evaluator.get_best_model_by_task('classification')
                    best_regression = self.model_evaluator.get_best_model_by_task('regression')
                    
                    if best_classification:
                        recommendations.append(f"🏆 Best classification model: {best_classification}")
                    
                    if best_regression:
                        recommendations.append(f"🏆 Best regression model: {best_regression}")
            else:
                recommendations.append("❌ Training pipeline failed - check logs for errors")
            
            return recommendations
            
        except Exception as e:
            logger.debug(f"Could not generate recommendations: {e}")
            return ["⚠️ Could not generate recommendations due to error"]
    
    def get_training_results(self) -> Dict[str, Any]:
        """Get training results"""
        return self.training_results.copy()
    
    def get_cv_results(self) -> Dict[str, Any]:
        """Get cross-validation results"""
        return self.cv_results.copy()
    
    def get_evaluation_results(self) -> Dict[str, Any]:
        """Get evaluation results"""
        return self.evaluation_results.copy()
    
    def get_verification_results(self) -> Dict[str, Any]:
        """Get verification results"""
        return self.verification_results.copy()

    def get_explain_results(self) -> Dict[str, Any]:
        """Get explainability results"""
        return self.explain_results.copy()

    def get_plotting_results(self) -> Dict[str, Any]:
        """Get plotting results"""
        return self.plotting_results.copy()
    
    def set_explainer(self, explainer):
        """Set the explainability module from main orchestrator"""
        self.model_explainer = explainer
    
    def set_plot_manager(self, plot_manager):
        """Set the plotting module from main orchestrator"""
        self.plot_manager = plot_manager
    
    def get_best_model(self):
        """Get the best model"""
        return self.model_trainer.get_best_model()
    
    def get_leaderboard(self):
        """Get the leaderboard"""
        return self.model_trainer.get_leaderboard()
    
    def get_all_models(self) -> Dict[str, Any]:
        """Get all trained models"""
        return self.model_trainer.get_all_models()
    
    def get_model_performance(self, model_id: str) -> Dict[str, Any]:
        """Get performance metrics for a specific model"""
        return self.model_evaluator.get_evaluation_results(model_id)
    
    def get_model_verification_status(self, model_id: str) -> str:
        """Get verification status for a specific model"""
        return self.model_verifier.get_verification_status(model_id)
    
    def save_training_pipeline_results(self, output_dir: str) -> Dict[str, str]:
        """Save all training pipeline results"""
        try:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            saved_files = {}
            
            # Save training results
            if self.training_results:
                training_file = self.model_trainer.save_training_results(str(output_path))
                if training_file:
                    saved_files['training_results'] = training_file
            
            # Save cross-validation results
            if self.cv_results:
                cv_file = self.cross_validator.save_cv_results(str(output_path))
                if cv_file:
                    saved_files['cv_results'] = cv_file
            
            # Save evaluation results
            if self.evaluation_results:
                eval_file = self.model_evaluator.save_evaluation_results(str(output_path))
                if eval_file:
                    saved_files['evaluation_results'] = eval_file
            
            # Save verification results
            if self.verification_results:
                ver_file = self.model_verifier.save_verification_results(str(output_path))
                if ver_file:
                    saved_files['verification_results'] = ver_file
            
            # Save explain report
            if self.explain_results:
                explain_file = self.model_explainer.save_report(str(output_path))
                if explain_file:
                    saved_files['explain_report'] = explain_file
            
            # Plots are already saved during plotting step under output_dir/plots
            if self.plotting_results:
                saved_files['plots_dir'] = str(Path(output_dir) / 'plots')
            
            # Save final report
            if self.training_completed:
                final_report = self._generate_final_report()
                report_file = output_path / "final_training_report.json"
                
                with open(report_file, 'w') as f:
                    json.dump(final_report, f, indent=2, default=str)
                
                saved_files['final_report'] = str(report_file)
            
            logger.info(f"✅ Training pipeline results saved: {len(saved_files)} files")
            return saved_files
            
        except Exception as e:
            logger.error(f"❌ Failed to save training pipeline results: {e}")
            return {}
    
    def load_training_pipeline_results(self, output_dir: str):
        """Load training pipeline results from files"""
        try:
            output_path = Path(output_dir)
            
            # Load training results
            training_file = output_path / "training_results.json"
            if training_file.exists():
                self.model_trainer.load_training_results(str(training_file))
                logger.info("✅ Training results loaded")
            
            # Load CV results
            cv_files = list(output_path.glob("cv_results_*.json"))
            for cv_file in cv_files:
                self.cross_validator.load_cv_results(str(cv_file))
                logger.info(f"✅ CV results loaded from {cv_file.name}")
            
            # Load evaluation results
            eval_file = output_path / "evaluation_results.json"
            if eval_file.exists():
                self.model_evaluator.load_evaluation_results(str(eval_file))
                logger.info("✅ Evaluation results loaded")
            
            # Load verification results
            ver_file = output_path / "model_verification.json"
            if ver_file.exists():
                self.model_verifier.load_verification_results(str(ver_file))
                logger.info("✅ Verification results loaded")
            
            # Load explain report
            explain_file = output_path / "explain" / "explain_report.json"
            if explain_file.exists():
                try:
                    with open(explain_file, 'r') as f:
                        self.explain_results = json.load(f)
                    logger.info("✅ Explain report loaded")
                except Exception as e:
                    logger.debug(f"Failed to load explain report: {e}")
            
            # Plot artifacts directory reference
            plots_dir = output_path / 'plots'
            if plots_dir.exists():
                self.plotting_results = {'plots_dir': str(plots_dir)}
                logger.info("✅ Plot artifacts directory recognized")
            
            # Load final report
            report_file = output_path / "final_training_report.json"
            if report_file.exists():
                with open(report_file, 'r') as f:
                    final_report = json.load(f)
                
                # Restore pipeline state
                if 'pipeline_execution_time' in final_report:
                    self.training_completed = True
                    logger.info("✅ Training pipeline state restored")
            
            logger.info("✅ All training pipeline results loaded successfully")
            
        except Exception as e:
            logger.error(f"❌ Failed to load training pipeline results: {e}")
    
    def reset_training_pipeline(self):
        """Reset all training pipeline results"""
        self.model_trainer.reset_training_results()
        self.cross_validator.reset_cv_results()
        self.model_evaluator.reset_evaluation_results()
        self.model_verifier.reset_verification_results()
        
        self.training_completed = False
        self.training_results = {}
        self.cv_results = {}
        self.evaluation_results = {}
        self.verification_results = {}
        self.explain_results = {}
        self.plotting_results = {}
        self.pipeline_start_time = None
        self.pipeline_end_time = None
        
        logger.info("🔄 Training pipeline reset")
    
    def get_pipeline_status(self) -> Dict[str, Any]:
        """Get current pipeline status"""
        return {
            'training_completed': self.training_completed,
            'training_results_available': bool(self.training_results),
            'cv_results_available': bool(self.cv_results),
            'evaluation_results_available': bool(self.evaluation_results),
            'verification_results_available': bool(self.verification_results),
            'explain_results_available': bool(self.explain_results),
            'plotting_results_available': bool(self.plotting_results),
            'pipeline_start_time': self.pipeline_start_time,
            'pipeline_end_time': self.pipeline_end_time,
            'total_execution_time': (self.pipeline_end_time - self.pipeline_start_time) if self.pipeline_start_time and self.pipeline_end_time else None
        }
    
    def print_training_summary(self):
        """Print a comprehensive training summary"""
        try:
            if not self.training_completed:
                logger.info("⚠️ Training pipeline not completed yet")
                return
            
            logger.info("\n" + "=" * 100)
            logger.info("🎉 AUTOML TRAINING PIPELINE SUMMARY")
            logger.info("=" * 100)
            
            # Pipeline overview
            pipeline_status = self.get_pipeline_status()
            logger.info(f"Pipeline Status: {'✅ COMPLETED' if pipeline_status['training_completed'] else '❌ FAILED'}")
            logger.info(f"Total Execution Time: {pipeline_status['total_execution_time']:.2f} seconds")
            
            # Training summary
            if self.training_results:
                training_summary = self._summarize_training_results()
                logger.info(f"\n📊 Training Summary:")
                logger.info(f"  Total Models Trained: {training_summary.get('total_models', 0)}")
                logger.info(f"  Best Model ID: {training_summary.get('best_model_id', 'Unknown')}")
                logger.info(f"  Best Algorithm: {training_summary.get('best_algorithm', 'Unknown')}")
                logger.info(f"  Training Duration: {training_summary.get('training_duration', 0):.2f} seconds")
            
            # CV summary
            if self.cv_results:
                cv_summary = self._summarize_cv_results()
                logger.info(f"\n🔄 Cross-Validation Summary:")
                logger.info(f"  Status: {cv_summary.get('status', 'Unknown')}")
                logger.info(f"  Total Folds: {cv_summary.get('total_folds', 0)}")
                logger.info(f"  Successful Folds: {cv_summary.get('successful_folds', 0)}")
            
            # Evaluation summary
            if self.evaluation_results:
                eval_summary = self._summarize_evaluation_results()
                logger.info(f"\n📈 Evaluation Summary:")
                logger.info(f"  Total Models Evaluated: {eval_summary.get('total_models', 0)}")
                logger.info(f"  Classification Models: {eval_summary.get('classification_models', 0)}")
                logger.info(f"  Regression Models: {eval_summary.get('regression_models', 0)}")
            
            # Verification summary
            if self.verification_results:
                ver_summary = self._summarize_verification_results()
                logger.info(f"\n🔍 Verification Summary:")
                logger.info(f"  Status: {ver_summary.get('status', 'Unknown')}")
                logger.info(f"  Total Models: {ver_summary.get('total_models', 0)}")
                logger.info(f"  Verified Models: {ver_summary.get('verified_models', 0)}")
                logger.info(f"  Verification Rate: {ver_summary.get('verification_rate', 0)}%")

            # Explainability summary
            if self.explain_results:
                exp_summary = self._summarize_explain_results()
                logger.info(f"\n🧠 Explainability Summary:")
                logger.info(f"  Status: {exp_summary.get('status', 'Unknown')}")
                logger.info(f"  Global Explain: {exp_summary.get('global_available', False)}")
                logger.info(f"  SHAP: {exp_summary.get('shap_available', False)}")
                logger.info(f"  Permutation: {exp_summary.get('permutation_available', False)}")
                logger.info(f"  PDP: {exp_summary.get('pdp_available', False)}")

            # Plotting summary
            if self.plotting_results:
                plot_summary = self._summarize_plotting_results()
                logger.info(f"\n🖼️ Plotting Summary:")
                logger.info(f"  Status: {plot_summary.get('status', 'Unknown')}")
                logger.info(f"  Leaderboard Plot: {plot_summary.get('leaderboard_plot', False)}")
                logger.info(f"  Classification Plots: {plot_summary.get('classification_plots', 0)}")
                logger.info(f"  Regression Plots: {plot_summary.get('regression_plots', 0)}")
                logger.info(f"  Importance Plots: {plot_summary.get('importance_plots', 0)}")
            
            # Recommendations
            recommendations = self._generate_recommendations()
            if recommendations:
                logger.info(f"\n💡 Recommendations:")
                for rec in recommendations:
                    logger.info(f"  {rec}")
            
            logger.info("=" * 100 + "\n")
            
        except Exception as e:
            logger.error(f"❌ Failed to print training summary: {e}") 

    @property
    def aml(self):
        """Expose underlying H2O AutoML object from ModelTrainer (read-only)."""
        try:
            return getattr(self.model_trainer, 'aml', None)
        except Exception:
            return None

    @property
    def leaderboard(self):
        """Expose underlying H2O leaderboard from ModelTrainer (read-only)."""
        try:
            return getattr(self.model_trainer, 'leaderboard', None)
        except Exception:
            return None