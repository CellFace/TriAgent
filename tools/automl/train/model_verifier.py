#!/usr/bin/env python3
"""
Model Verifier Module for Enhanced AutoML

This module handles comprehensive model verification including:
- Model training verification and validation
- Model testing capability verification
- Feature importance verification
- Overall verification status determination
- Verification results logging and reporting
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
import json
import warnings
from datetime import datetime

# Suppress warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

class ModelVerifier:
    """Comprehensive model verification and validation functionality"""
    
    def __init__(self, config):
        self.config = config
        self.verification_results = {}
        self.verification_history = {}
        self.verification_summaries = {}
    
    def _to_h2o(self, fr):
        """Convert pandas DataFrame to H2OFrame if needed"""
        import h2o
        if isinstance(fr, pd.DataFrame):
            return h2o.H2OFrame(fr)
        return fr
        
    def verify_model_training(self, all_models: Dict[str, Any], test_frame, 
                             feature_columns: List[str], target_column: str) -> Dict[str, Any]:
        """Verify that all models are properly trained and tested"""
        try:
            logger.info(f"\n🔍 Verifying model training and testing for {len(all_models)} models...")
            
            verification_results = {
                'total_models': len(all_models),
                'verified_models': 0,
                'verification_failures': 0,
                'model_details': {},
                'summary': {},
                'verification_timestamp': datetime.now().isoformat()
            }
            
            for model_id, model_info in all_models.items():
                try:
                    logger.info(f"🔍 Verifying model: {model_id}")
                    
                    model_verification = {
                        'model_id': model_id,
                        'algorithm': model_info.get('algorithm', 'Unknown'),
                        'rank': model_info.get('rank', 'Unknown'),
                        'verification_status': 'PENDING',
                        'training_verification': {},
                        'testing_verification': {},
                        'feature_importance_verification': {},
                        'overall_status': 'UNKNOWN',
                        'verification_timestamp': datetime.now().isoformat()
                    }
                    
                    # 1. Verify model object
                    model = model_info.get('model')
                    if model is None:
                        model_verification['verification_status'] = 'FAILED'
                        model_verification['overall_status'] = 'FAILED'
                        model_verification['error'] = 'Model object is None'
                        verification_results['verification_failures'] += 1
                        verification_results['model_details'][model_id] = model_verification
                        continue
                    
                    # 2. Verify training completion
                    training_verification = self._verify_model_training(model, test_frame, feature_columns, target_column)
                    model_verification['training_verification'] = training_verification
                    
                    # 3. Verify testing capability
                    testing_verification = self._verify_model_testing(model, test_frame)
                    model_verification['testing_verification'] = testing_verification
                    
                    # 4. Verify feature importance
                    feature_importance_verification = self._verify_feature_importance(model)
                    model_verification['feature_importance_verification'] = feature_importance_verification
                    
                    # 5. Determine overall status
                    overall_status = self._determine_overall_verification_status(
                        training_verification, testing_verification, feature_importance_verification
                    )
                    model_verification['overall_status'] = overall_status
                    
                    if overall_status == 'PASSED':
                        model_verification['verification_status'] = 'PASSED'
                        verification_results['verified_models'] += 1
                    else:
                        verification_results['verification_failures'] += 1
                    
                    verification_results['model_details'][model_id] = model_verification
                    
                    logger.info(f"✅ Model verification completed for {model_id}: {overall_status}")
                    
                except Exception as e:
                    logger.error(f"❌ Model verification failed for {model_id}: {e}")
                    model_verification = {
                        'model_id': model_id,
                        'verification_status': 'ERROR',
                        'overall_status': 'ERROR',
                        'error': str(e),
                        'verification_timestamp': datetime.now().isoformat()
                    }
                    verification_results['model_details'][model_id] = model_verification
                    verification_results['verification_failures'] += 1
            
            # Create verification summary
            verification_results['summary'] = self._create_verification_summary(verification_results)
            
            # Log verification results
            self._log_verification_results(verification_results)
            
            # Store results
            self.verification_results = verification_results
            
            logger.info(f"✅ Model verification completed!")
            logger.info(f"📊 Verification Summary: {verification_results['verified_models']}/{verification_results['total_models']} models verified")
            
            return verification_results
            
        except Exception as e:
            logger.error(f"❌ Model verification process failed: {e}")
            return {
                'total_models': 0,
                'verified_models': 0,
                'verification_failures': 0,
                'error': str(e),
                'model_details': {},
                'summary': {},
                'verification_timestamp': datetime.now().isoformat()
            }
    
    def _verify_model_training(self, model, test_frame, feature_columns: List[str], target_column: str) -> Dict[str, Any]:
        """Verify that a model is properly trained"""
        verification = {'status': 'UNKNOWN', 'details': {}, 'passed': False}
        
        try:
            # Check if model has required attributes
            required_attrs = ['model_id', 'algo']
            missing_attrs = [attr for attr in required_attrs if not hasattr(model, attr)]
            
            if missing_attrs:
                verification['status'] = 'FAILED'
                verification['details']['missing_attributes'] = missing_attrs
                return verification
            
            # Check if model has training parameters
            if hasattr(model, 'params'):
                verification['details']['has_params'] = True
                verification['details']['param_count'] = len(model.params)
            else:
                verification['details']['has_params'] = False
            
            # Check if model has training history
            if hasattr(model, 'scoring_history'):
                try:
                    history = model.scoring_history()
                    if history is not None:
                        if hasattr(history, "nrows"):
                            has_hist = history.nrows > 0
                            hist_len = int(history.nrows)
                        else:
                            # pandas or list-like
                            has_hist = len(history) > 0
                            hist_len = len(history)
                        verification['details']['has_training_history'] = bool(has_hist)
                        verification['details']['history_length'] = int(hist_len)
                    else:
                        verification['details']['has_training_history'] = False
                except Exception as e:
                    verification['details']['has_training_history'] = False
                    verification['details']['history_error'] = str(e)
            else:
                verification['details']['has_training_history'] = False
            
            # Check if model can make predictions (basic training verification)
            try:
                import h2o
                # Prefer using the provided test_frame (and convert if it is pandas)
                fr = test_frame
                if isinstance(fr, pd.DataFrame):
                    fr = h2o.H2OFrame(fr)
                # As a last resort, take a single row from model training columns if accessible
                # (Optional) names = model._model_json['output']['names'] if you want to align columns

                # Use a small head to reduce cost
                if hasattr(fr, 'head'):
                    fr_small = fr.head(5) if hasattr(fr, 'nrows') and fr.nrows >= 5 else fr
                else:
                    fr_small = fr

                prediction = model.predict(fr_small)
                verification['details']['can_predict'] = prediction is not None
                if prediction is not None and hasattr(prediction, 'nrows'):
                    verification['details']['prediction_rows'] = int(prediction.nrows)
            except Exception as pred_e:
                verification['details']['can_predict'] = False
                verification['details']['prediction_error'] = str(pred_e)
            
            # Determine if training verification passed
            if (verification['details'].get('has_params', False) and 
                verification['details'].get('can_predict', False)):
                verification['status'] = 'PASSED'
                verification['passed'] = True
            else:
                verification['status'] = 'FAILED'
            
        except Exception as e:
            verification['status'] = 'ERROR'
            verification['details']['error'] = str(e)
        
        return verification
    
    def _verify_model_testing(self, model, test_frame) -> Dict[str, Any]:
        """Verify that a model can be tested properly"""
        verification = {'status': 'UNKNOWN', 'details': {}, 'passed': False}
        
        try:
            # Ensure test_frame is H2OFrame
            test_frame = self._to_h2o(test_frame)
            
            # Check if model can get performance metrics
            if hasattr(model, 'model_performance'):
                try:
                    perf = model.model_performance(test_frame)
                    verification['details']['has_performance_object'] = perf is not None
                    available_metrics = []

                    if perf is not None:
                        mc = (getattr(getattr(model, "_model_json", {}), "get", lambda *_: None)("output", {}) or {}).get("model_category", "")
                        mc = (mc or "").lower()
                        try:
                            if mc == "binomial":
                                # AUC
                                try:
                                    auc = getattr(perf, "auc")()  # perf.auc()
                                    if auc is not None and not np.isnan(auc):
                                        available_metrics.append("auc")
                                except Exception:
                                    pass
                                # Logloss
                                try:
                                    ll = getattr(perf, "logloss")()
                                    if ll is not None and not np.isnan(ll):
                                        available_metrics.append("logloss")
                                except Exception:
                                    pass
                                # Accuracy at best threshold
                                try:
                                    acc_tbl = perf.accuracy()  # list of (threshold, accuracy)
                                    if acc_tbl:
                                        best_acc = max(row[1] for row in acc_tbl if len(row) > 1)
                                        available_metrics.append("accuracy")
                                        verification['details']['best_accuracy'] = float(best_acc)
                                except Exception:
                                    pass

                            elif mc == "multinomial":
                                # Logloss
                                try:
                                    ll = getattr(perf, "logloss")()
                                    if ll is not None and not np.isnan(ll):
                                        available_metrics.append("logloss")
                                except Exception:
                                    pass
                                # Hit ratio top-1 (acts like accuracy)
                                try:
                                    hr = perf.hit_ratio_table()
                                    # hr is an H2OTwoDimTable; you can extract top-1 if needed
                                    available_metrics.append("hit_ratio_table")
                                except Exception:
                                    pass

                            elif mc == "regression":
                                for m in ("rmse", "mae", "mse"):
                                    try:
                                        val = getattr(perf, m)()
                                        if val is not None and not np.isnan(val):
                                            available_metrics.append(m)
                                    except Exception:
                                        pass
                            else:
                                # fallback: attempt commonly available ones
                                for m in ("logloss", "rmse", "mae"):
                                    try:
                                        val = getattr(perf, m)()
                                        if val is not None and not np.isnan(val):
                                            available_metrics.append(m)
                                    except Exception:
                                        pass
                        except Exception as e:
                            verification['details']['metrics_gate_error'] = str(e)

                    verification['details']['available_metrics'] = available_metrics
                    verification['details']['metric_count'] = len(available_metrics)
                    verification['status'] = 'PASSED' if len(available_metrics) > 0 else 'FAILED'
                    verification['passed'] = verification['status'] == 'PASSED'
                        
                except Exception as perf_e:
                    verification['details']['performance_error'] = str(perf_e)
                    verification['status'] = 'FAILED'
            else:
                verification['details']['has_performance_object'] = False
                verification['status'] = 'FAILED'
            
        except Exception as e:
            verification['status'] = 'ERROR'
            verification['details']['error'] = str(e)
        
        return verification
    
    def _verify_feature_importance(self, model) -> Dict[str, Any]:
        """Verify that a model can provide feature importance"""
        verification = {'status': 'UNKNOWN', 'details': {}, 'passed': False}
        
        try:
            # Check if model has feature importance methods
            has_varimp = hasattr(model, 'varimp')
            has_coef = hasattr(model, 'coef')
            verification['details'].update({'has_varimp': has_varimp, 'has_coef': has_coef})

            # Prefer pandas-friendly varimp
            if has_varimp:
                try:
                    df = model.varimp(use_pandas=True)  # pandas DataFrame
                    if isinstance(df, pd.DataFrame) and not df.empty:
                        # Normalize expected columns just in case
                        if 'Relative Importance' not in df.columns and 'relative_importance' in df.columns:
                            df = df.rename(columns={'relative_importance': 'Relative Importance'})
                        if 'Variable' not in df.columns and 'variable' in df.columns:
                            df = df.rename(columns={'variable': 'Variable'})
                        verification['details']['varimp_working'] = True
                        verification['details']['varimp_feature_count'] = int(len(df))
                    else:
                        verification['details']['varimp_working'] = False
                except Exception as e:
                    # Fallback to list form
                    try:
                        lst = model.varimp(use_pandas=False)  # list
                        verification['details']['varimp_working'] = bool(lst)
                        verification['details']['varimp_feature_count'] = len(lst[0]) if lst and len(lst) > 0 else 0
                    except Exception as e2:
                        verification['details']['varimp_working'] = False
                        verification['details']['varimp_error'] = f"{e}; fallback: {e2}"

            # GLM coefficients (if present)
            if has_coef:
                try:
                    coef_data = model.coef()
                    verification['details']['coef_working'] = coef_data is not None
                    verification['details']['coef_available'] = coef_data is not None
                except Exception as e:
                    verification['details']['coef_working'] = False
                    verification['details']['coef_error'] = str(e)

            verification['passed'] = verification['details'].get('varimp_working', False) or verification['details'].get('coef_working', False)
            verification['status'] = 'PASSED' if verification['passed'] else 'FAILED'
            
        except Exception as e:
            verification['status'] = 'ERROR'
            verification['details']['error'] = str(e)
        
        return verification
    
    def _determine_overall_verification_status(self, training_verification: Dict, 
                                            testing_verification: Dict, 
                                            feature_importance_verification: Dict) -> str:
        """Determine overall verification status based on individual verifications"""
        try:
            # Count passed verifications
            passed_count = 0
            total_count = 3
            
            if training_verification.get('passed', False):
                passed_count += 1
            if testing_verification.get('passed', False):
                passed_count += 1
            if feature_importance_verification.get('passed', False):
                passed_count += 1
            
            # Determine status based on passed count
            if passed_count == total_count:
                return 'PASSED'
            elif passed_count >= 2:
                return 'PARTIALLY_PASSED'
            elif passed_count >= 1:
                return 'MINIMALLY_PASSED'
            else:
                return 'FAILED'
                
        except Exception as e:
            return 'ERROR'
    
    def _create_verification_summary(self, verification_results: Dict) -> Dict[str, Any]:
        """Create a summary of verification results"""
        try:
            total_models = verification_results['total_models']
            verified_models = verification_results['verified_models']
            failed_models = verification_results['verification_failures']
            
            # Count models by overall status
            status_counts = {}
            for model_id, model_detail in verification_results['model_details'].items():
                status = model_detail.get('overall_status', 'UNKNOWN')
                status_counts[status] = status_counts.get(status, 0) + 1
            
            # Calculate verification rates
            verification_rate = (verified_models / total_models * 100) if total_models > 0 else 0
            
            # Count models by algorithm
            algorithm_counts = {}
            for model_id, model_detail in verification_results['model_details'].items():
                algorithm = model_detail.get('algorithm', 'Unknown')
                algorithm_counts[algorithm] = algorithm_counts.get(algorithm, 0) + 1
            
            summary = {
                'total_models': total_models,
                'verified_models': verified_models,
                'failed_models': failed_models,
                'verification_rate_percentage': round(verification_rate, 2),
                'status_distribution': status_counts,
                'algorithm_distribution': algorithm_counts,
                'verification_timestamp': verification_results.get('verification_timestamp', datetime.now().isoformat())
            }
            
            return summary
            
        except Exception as e:
            return {'error': str(e)}
    
    def _log_verification_results(self, verification_results: Dict):
        """Log verification results in a structured way"""
        try:
            logger.info(f"\n{'='*80}")
            logger.info("🔍 MODEL VERIFICATION RESULTS SUMMARY")
            logger.info(f"{'='*80}")
            
            summary = verification_results['summary']
            logger.info(f"Total Models: {summary['total_models']}")
            logger.info(f"Verified Models: {summary['verified_models']}")
            logger.info(f"Failed Models: {summary['failed_models']}")
            logger.info(f"Verification Rate: {summary['verification_rate_percentage']}%")
            
            logger.info(f"\nStatus Distribution:")
            for status, count in summary['status_distribution'].items():
                logger.info(f"  {status}: {count} model(s)")
            
            logger.info(f"\nAlgorithm Distribution:")
            for algorithm, count in summary['algorithm_distribution'].items():
                logger.info(f"  {algorithm}: {count} model(s)")
            
            logger.info(f"\nDetailed Results:")
            for model_id, model_detail in verification_results['model_details'].items():
                status = model_detail.get('overall_status', 'UNKNOWN')
                algorithm = model_detail.get('algorithm', 'Unknown')
                logger.info(f"  {model_id} ({algorithm}): {status}")
            
            logger.info(f"{'='*80}\n")
            
        except Exception as e:
            logger.error(f"Could not log verification results: {e}")
    
    def verify_single_model(self, model, model_id: str, test_frame, 
                           feature_columns: List[str], target_column: str) -> Dict[str, Any]:
        """Verify a single model comprehensively"""
        try:
            logger.info(f"🔍 Verifying single model: {model_id}")
            
            # Create model info structure
            model_info = {
                'model_id': model_id,
                'algorithm': getattr(model, 'algo', 'Unknown'),
                'rank': 'Unknown',
                'model': model
            }
            
            # Perform verification
            verification_results = self.verify_model_training(
                {model_id: model_info}, test_frame, feature_columns, target_column
            )
            
            return verification_results
            
        except Exception as e:
            logger.error(f"❌ Single model verification failed: {e}")
            return {'error': str(e)}
    
    def get_verification_results(self, model_id: str = None) -> Dict[str, Any]:
        """Get verification results"""
        if model_id:
            return self.verification_results.get('model_details', {}).get(model_id, {})
        return self.verification_results
    
    def get_verification_summary(self) -> Dict[str, Any]:
        """Get verification summary"""
        return self.verification_results.get('summary', {})
    
    def get_verification_status(self, model_id: str) -> str:
        """Get verification status for a specific model"""
        model_detail = self.verification_results.get('model_details', {}).get(model_id, {})
        return model_detail.get('overall_status', 'UNKNOWN')
    
    def get_verification_rate(self) -> float:
        """Get overall verification rate"""
        summary = self.get_verification_summary()
        return summary.get('verification_rate_percentage', 0.0)
    
    def get_failed_models(self) -> List[str]:
        """Get list of models that failed verification"""
        failed_models = []
        for model_id, model_detail in self.verification_results.get('model_details', {}).items():
            if model_detail.get('overall_status') == 'FAILED':
                failed_models.append(model_id)
        return failed_models
    
    def get_passed_models(self) -> List[str]:
        """Get list of models that passed verification"""
        passed_models = []
        for model_id, model_detail in self.verification_results.get('model_details', {}).items():
            if model_detail.get('overall_status') == 'PASSED':
                passed_models.append(model_id)
        return passed_models
    
    def save_verification_results(self, output_dir: str) -> str:
        """Save verification results to file"""
        try:
            output_path = Path(output_dir) / "model_verification.json"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Prepare results for JSON serialization
            save_data = {
                'verification_results': self.verification_results,
                'verification_history': self.verification_history,
                'generated_at': datetime.now().isoformat()
            }
            
            with open(output_path, 'w') as f:
                json.dump(save_data, f, indent=2, default=str)
            
            logger.info(f"✅ Verification results saved to: {output_path}")
            return str(output_path)
            
        except Exception as e:
            logger.error(f"❌ Failed to save verification results: {e}")
            return ""
    
    def load_verification_results(self, file_path: str):
        """Load verification results from file"""
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            
            # Restore verification results
            self.verification_results = data.get('verification_results', {})
            self.verification_history = data.get('verification_history', {})
            
            logger.info(f"✅ Verification results loaded from: {file_path}")
            
        except Exception as e:
            logger.error(f"❌ Failed to load verification results: {e}")
    
    def reset_verification_results(self):
        """Reset all verification results"""
        self.verification_results = {}
        self.verification_history = {}
        self.verification_summaries = {}
        logger.info("🔄 Verification results reset")
    
    def add_verification_to_history(self, verification_results: Dict[str, Any]):
        """Add verification results to history"""
        try:
            timestamp = datetime.now().isoformat()
            self.verification_history[timestamp] = {
                'total_models': verification_results.get('total_models', 0),
                'verified_models': verification_results.get('verified_models', 0),
                'verification_rate': verification_results.get('summary', {}).get('verification_rate_percentage', 0),
                'verification_results': verification_results
            }
            
            logger.debug(f"Verification added to history: {len(self.verification_history)} entries")
            
        except Exception as e:
            logger.warning(f"Failed to add verification to history: {e}")
    
    def get_verification_history(self) -> Dict[str, Any]:
        """Get verification history"""
        return self.verification_history.copy()
    
    def generate_verification_report(self) -> Dict[str, Any]:
        """Generate comprehensive verification report"""
        try:
            if not self.verification_results:
                return {'error': 'No verification results available'}
            
            report = {
                'verification_summary': self.get_verification_summary(),
                'verification_details': self.verification_results.get('model_details', {}),
                'verification_history': self.verification_history,
                'recommendations': self._generate_verification_recommendations(),
                'generated_at': datetime.now().isoformat()
            }
            
            return report
            
        except Exception as e:
            logger.error(f"❌ Failed to generate verification report: {e}")
            return {'error': str(e)}
    
    def _generate_verification_recommendations(self) -> List[str]:
        """Generate recommendations based on verification results"""
        try:
            recommendations = []
            
            if not self.verification_results:
                return ["⚠️ No verification results available"]
            
            summary = self.get_verification_summary()
            total_models = summary.get('total_models', 0)
            verified_models = summary.get('verified_models', 0)
            verification_rate = summary.get('verification_rate_percentage', 0)
            
            if verification_rate == 100:
                recommendations.append("🎉 All models passed verification successfully!")
            elif verification_rate >= 80:
                recommendations.append(f"✅ Good verification rate: {verification_rate}% - Most models are working correctly")
            elif verification_rate >= 50:
                recommendations.append(f"⚠️ Moderate verification rate: {verification_rate}% - Some models may have issues")
            else:
                recommendations.append(f"❌ Low verification rate: {verification_rate}% - Many models have issues")
            
            # Check for specific issues
            failed_models = self.get_failed_models()
            if failed_models:
                recommendations.append(f"🔍 {len(failed_models)} models failed verification - investigate these models")
            
            # Check algorithm distribution
            algorithm_dist = summary.get('algorithm_distribution', {})
            if algorithm_dist:
                recommendations.append(f"📊 Models tested across {len(algorithm_dist)} different algorithms")
            
            return recommendations
            
        except Exception as e:
            logger.debug(f"Could not generate verification recommendations: {e}")
            return ["⚠️ Could not generate recommendations due to error"] 