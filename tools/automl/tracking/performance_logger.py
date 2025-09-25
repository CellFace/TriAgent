#!/usr/bin/env python3
"""
Performance Logger

- Tracks training metrics and model performance over time
- Generates performance reports and trend analysis
- Manages performance history and comparisons
"""

import logging
import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, List, Optional
import pandas as pd

logger = logging.getLogger(__name__)

class PerformanceLogger:
    """Logs and analyzes AutoML performance metrics"""
    
    def __init__(self, config):
        self.config = config
        self.performance_history = []
        self.current_run_metrics = {}
        self.metric_trends = {}
        
    def start_run_logging(self, run_id: str, run_name: str = None):
        """Start logging for a new run"""
        try:
            self.current_run_metrics = {
                'run_id': run_id,
                'run_name': run_name or f"run_{run_id[:8]}",
                'start_time': datetime.now().isoformat(),
                'metrics': {},
                'model_performance': {},
                'training_steps': []
            }
            
            logger.info(f"📊 Started performance logging for run: {run_id}")
            
        except Exception as e:
            logger.error(f"Failed to start run logging: {e}")
    
    def log_training_step(self, step_name: str, duration: float, metrics: Dict[str, Any] = None):
        """Log training step performance"""
        try:
            if not self.current_run_metrics:
                logger.warning("No active run for logging training step")
                return
            
            step_log = {
                'step': step_name,
                'duration': duration,
                'timestamp': datetime.now().isoformat(),
                'metrics': metrics or {}
            }
            
            self.current_run_metrics['training_steps'].append(step_log)
            
            # Update overall metrics
            if 'total_training_time' not in self.current_run_metrics['metrics']:
                self.current_run_metrics['metrics']['total_training_time'] = 0
            self.current_run_metrics['metrics']['total_training_time'] += duration
            
            logger.debug(f"📝 Logged training step: {step_name} ({duration:.2f}s)")
            
        except Exception as e:
            logger.error(f"Failed to log training step: {e}")
    
    def log_model_performance(self, model_id: str, algorithm: str, metrics: Dict[str, Any], 
                             dataset_size: int = None, training_time: float = None):
        """Log individual model performance"""
        try:
            if not self.current_run_metrics:
                logger.warning("No active run for logging model performance")
                return
            
            model_perf = {
                'model_id': model_id,
                'algorithm': algorithm,
                'metrics': metrics,
                'dataset_size': dataset_size,
                'training_time': training_time,
                'logged_at': datetime.now().isoformat()
            }
            
            self.current_run_metrics['model_performance'][model_id] = model_perf
            
            # Update trend data
            self._update_metric_trends(algorithm, metrics)
            
            logger.debug(f"📊 Logged model performance: {model_id} ({algorithm})")
            
        except Exception as e:
            logger.error(f"Failed to log model performance: {e}")
    
    def log_leaderboard_summary(self, leaderboard, top_n: int = 10):
        """Log leaderboard summary statistics"""
        try:
            if not self.current_run_metrics:
                logger.warning("No active run for logging leaderboard")
                return
            
            # Handle both pandas DataFrame and H2O frame
            if hasattr(leaderboard, 'as_data_frame'):
                # H2O frame - convert to pandas
                leaderboard_df = leaderboard.as_data_frame()
            elif hasattr(leaderboard, 'to_pandas'):
                # H2O frame - convert to pandas
                leaderboard_df = leaderboard.to_pandas()
            else:
                # Already pandas DataFrame
                leaderboard_df = leaderboard
            
            # Take top N models
            top_models = leaderboard_df.head(top_n)
            
            # Calculate summary statistics
            summary_stats = {
                'total_models': len(leaderboard_df),
                'top_n_models': len(top_models),
                'best_rmse': float(top_models['rmse'].min()) if 'rmse' in top_models.columns else None,
                'best_mae': float(top_models['mae'].min()) if 'mae' in top_models.columns else None,
                'best_auc': float(top_models['auc'].max()) if 'auc' in top_models.columns else None,
                'avg_training_time': float(top_models['training_time_ms'].mean()) if 'training_time_ms' in top_models.columns else None
            }
            
            # Update current run metrics
            self.current_run_metrics['leaderboard_summary'] = summary_stats
            self.current_run_metrics['top_models'] = top_models.to_dict('records')
            
            logger.info(f"📊 Leaderboard summary logged: {len(top_models)} top models")
            
        except Exception as e:
            logger.error(f"Failed to log leaderboard summary: {e}")
    
    def generate_run_report(self) -> Dict[str, Any]:
        """Generate comprehensive run report"""
        try:
            if not self.current_run_metrics:
                return {'error': 'No active run data'}
            
            # Calculate execution time
            start_time = self.current_run_metrics.get('start_time')
            if start_time:
                from datetime import datetime
                start_dt = datetime.fromisoformat(start_time)
                end_dt = datetime.now()
                execution_time = (end_dt - start_dt).total_seconds()
            else:
                execution_time = 0
            
            # Generate comprehensive report
            report = {
                'run_id': self.current_run_metrics.get('run_id'),
                'run_name': self.current_run_metrics.get('run_name'),
                'start_time': start_time,
                'end_time': datetime.now().isoformat(),
                'execution_time_seconds': execution_time,
                'training_steps': self.current_run_metrics.get('training_steps', []),
                'model_performance': self.current_run_metrics.get('model_performance', {}),
                'leaderboard_summary': self.current_run_metrics.get('leaderboard_summary', {}),
                'top_models': self.current_run_metrics.get('top_models', []),
                'metrics_summary': self.current_run_metrics.get('metrics', {}),
                'generated_at': datetime.now().isoformat()
            }
            
            return report
            
        except Exception as e:
            logger.error(f"Failed to generate run report: {e}")
            return {'error': str(e)}
    
    def complete_run_logging(self, run_id: str = None):
        """Complete logging for the current run"""
        try:
            if not self.current_run_metrics:
                logger.warning("No active run to complete")
                return
            
            # Generate final report
            final_report = self.generate_run_report()
            # Persist a compact run_summary.json for quick access
            try:
                output_dir = Path(self.config.output_dir)
                output_dir.mkdir(parents=True, exist_ok=True)
                with open(output_dir / 'run_summary.json', 'w') as f:
                    json.dump(final_report, f, indent=2, default=str)
            except Exception as e:
                logger.debug(f"Could not save run_summary.json: {e}")
            
            # Save to performance history
            self.performance_history.append(final_report)
            
            # Clear current run
            self.current_run_metrics = {}
            
            logger.info(f"📊 Completed performance logging for run: {run_id or 'unknown'}")
            
        except Exception as e:
            logger.error(f"Failed to complete run logging: {e}")
    
    def generate_performance_report(self, output_dir: str = None) -> Dict[str, Any]:
        """Generate comprehensive performance report"""
        try:
            if output_dir is None:
                output_dir = self.config.output_dir
            
            report = {
                'generated_at': datetime.now().isoformat(),
                'total_runs': len(self.performance_history),
                'run_summaries': [],
                'algorithm_performance': {},
                'trend_analysis': self._analyze_trends(),
                'recommendations': self._generate_recommendations()
            }
            
            # Generate run summaries
            for run in self.performance_history:
                run_summary = {
                    'run_id': run.get('run_id'),
                    'run_name': run.get('run_name'),
                    'status': run.get('status'),
                    'duration': run.get('total_duration', 0),
                    'models_trained': len(run.get('model_performance', {})),
                    'best_algorithm': self._get_best_algorithm_from_run(run)
                }
                report['run_summaries'].append(run_summary)
            
            # Analyze algorithm performance
            report['algorithm_performance'] = self._analyze_algorithm_performance()
            
            # Save report
            if output_dir:
                report_path = Path(output_dir) / "performance_report.json"
                report_path.parent.mkdir(parents=True, exist_ok=True)
                
                with open(report_path, 'w') as f:
                    json.dump(report, f, indent=2, default=str)
                
                logger.info(f"✅ Performance report saved to: {report_path}")
            
            return report
            
        except Exception as e:
            logger.error(f"Failed to generate performance report: {e}")
            return {'error': str(e)}
    
    def save_performance_history(self, output_dir: str) -> str:
        """Save complete performance history to file"""
        try:
            output_path = Path(output_dir) / "performance_history.json"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            history_data = {
                'performance_history': self.performance_history,
                'metric_trends': self.metric_trends,
                'exported_at': datetime.now().isoformat()
            }
            
            with open(output_path, 'w') as f:
                json.dump(history_data, f, indent=2, default=str)
            
            logger.info(f"✅ Performance history saved to: {output_path}")
            return str(output_path)
            
        except Exception as e:
            logger.error(f"Failed to save performance history: {e}")
            return ""
    
    def load_performance_history(self, file_path: str):
        """Load performance history from file"""
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            
            self.performance_history = data.get('performance_history', [])
            self.metric_trends = data.get('metric_trends', {})
            
            logger.info(f"✅ Performance history loaded from: {file_path}")
            
        except Exception as e:
            logger.error(f"Failed to load performance history: {e}")
    
    def _update_metric_trends(self, algorithm: str, metrics: Dict[str, Any]):
        """Update metric trends for algorithm analysis"""
        try:
            if algorithm not in self.metric_trends:
                self.metric_trends[algorithm] = {}
            
            for metric_name, value in metrics.items():
                if metric_name not in self.metric_trends[algorithm]:
                    self.metric_trends[algorithm][metric_name] = []
                
                if isinstance(value, (int, float)) and not pd.isna(value):
                    self.metric_trends[algorithm][metric_name].append({
                        'value': float(value),
                        'timestamp': datetime.now().isoformat()
                    })
                    
        except Exception as e:
            logger.debug(f"Failed to update metric trends: {e}")
    
    def _analyze_trends(self) -> Dict[str, Any]:
        """Analyze performance trends over time"""
        try:
            trends = {}
            
            for algorithm, metrics in self.metric_trends.items():
                trends[algorithm] = {}
                
                for metric_name, values in metrics.items():
                    if len(values) > 1:
                        # Calculate trend statistics
                        metric_values = [v['value'] for v in values]
                        trends[algorithm][metric_name] = {
                            'count': len(metric_values),
                            'mean': sum(metric_values) / len(metric_values),
                            'min': min(metric_values),
                            'max': max(metric_values),
                            'trend': 'improving' if metric_values[-1] > metric_values[0] else 'declining'
                        }
            
            return trends
            
        except Exception as e:
            logger.debug(f"Failed to analyze trends: {e}")
            return {}
    
    def _analyze_algorithm_performance(self) -> Dict[str, Any]:
        """Analyze overall algorithm performance across runs"""
        try:
            algo_perf = {}
            
            for run in self.performance_history:
                for model_id, perf in run.get('model_performance', {}).items():
                    algorithm = perf.get('algorithm', 'Unknown')
                    
                    if algorithm not in algo_perf:
                        algo_perf[algorithm] = {
                            'total_models': 0,
                            'best_metrics': {},
                            'avg_training_time': 0,
                            'total_training_time': 0
                        }
                    
                    algo_perf[algorithm]['total_models'] += 1
                    
                    # Track best metrics
                    for metric_name, value in perf.get('metrics', {}).items():
                        if isinstance(value, (int, float)) and not pd.isna(value):
                            if metric_name not in algo_perf[algorithm]['best_metrics']:
                                algo_perf[algorithm]['best_metrics'][metric_name] = value
                            else:
                                # For metrics where higher is better (AUC, R²), keep max
                                if metric_name in ['auc', 'r2', 'accuracy', 'precision', 'recall', 'f1']:
                                    algo_perf[algorithm]['best_metrics'][metric_name] = max(
                                        algo_perf[algorithm]['best_metrics'][metric_name], value
                                    )
                                # For metrics where lower is better (RMSE, MAE), keep min
                                elif metric_name in ['rmse', 'mae', 'logloss']:
                                    algo_perf[algorithm]['best_metrics'][metric_name] = min(
                                        algo_perf[algorithm]['best_metrics'][metric_name], value
                                    )
                    
                    # Track training time
                    training_time = perf.get('training_time', 0)
                    if training_time:
                        algo_perf[algorithm]['total_training_time'] += training_time
            
            # Calculate averages
            for algorithm in algo_perf:
                if algo_perf[algorithm]['total_models'] > 0:
                    algo_perf[algorithm]['avg_training_time'] = (
                        algo_perf[algorithm]['total_training_time'] / algo_perf[algorithm]['total_models']
                    )
            
            return algo_perf
            
        except Exception as e:
            logger.debug(f"Failed to analyze algorithm performance: {e}")
            return {}
    
    def _get_best_algorithm_from_run(self, run: Dict[str, Any]) -> str:
        """Get the best performing algorithm from a run"""
        try:
            best_algo = None
            best_score = float('-inf')
            
            for model_id, perf in run.get('model_performance', {}).items():
                metrics = perf.get('metrics', {})
                
                # Calculate composite score
                score = 0
                if 'auc' in metrics:
                    score += metrics['auc'] * 0.4
                if 'r2' in metrics:
                    score += metrics['r2'] * 0.4
                if 'accuracy' in metrics:
                    score += metrics['accuracy'] * 0.2
                
                if score > best_score:
                    best_score = score
                    best_algo = perf.get('algorithm', 'Unknown')
            
            return best_algo or 'Unknown'
            
        except Exception:
            return 'Unknown'
    
    def _generate_recommendations(self) -> List[str]:
        """Generate performance-based recommendations"""
        try:
            recommendations = []
            
            if not self.performance_history:
                return ["No performance data available for recommendations"]
            
            # Analyze recent performance
            recent_runs = [run for run in self.performance_history if run.get('status') == 'completed']
            
            if recent_runs:
                # Check for performance improvements
                if len(recent_runs) > 1:
                    recent_duration = recent_runs[-1].get('total_duration', 0)
                    prev_duration = recent_runs[-2].get('total_duration', 0)
                    
                    if recent_duration < prev_duration:
                        recommendations.append("✅ Recent run shows improved training efficiency")
                    elif recent_duration > prev_duration * 1.2:
                        recommendations.append("⚠️ Recent run took significantly longer - investigate performance")
                
                # Algorithm recommendations
                algo_perf = self._analyze_algorithm_performance()
                if algo_perf:
                    best_algo = max(algo_perf.keys(), 
                                  key=lambda x: algo_perf[x].get('total_models', 0))
                    recommendations.append(f"🏆 {best_algo} appears most frequently in successful runs")
            
            return recommendations
            
        except Exception as e:
            logger.debug(f"Failed to generate recommendations: {e}")
            return ["Could not generate recommendations"] 

    def export_model_performance_to_csv(self, output_dir: str = None) -> str:
        """Export individual model performance metrics to CSV"""
        try:
            if output_dir is None:
                output_dir = self.config.output_dir
            
            # Create individual_model_metrics directory
            metrics_dir = Path(output_dir) / "individual_model_metrics"
            metrics_dir.mkdir(parents=True, exist_ok=True)
            
            # Prepare data for CSV export
            csv_data = []
            
            for model_id, model_perf in self.current_run_metrics.get('model_performance', {}).items():
                row = {
                    'model_id': model_id,
                    'algorithm': model_perf.get('algorithm', 'Unknown'),
                    'dataset_size': model_perf.get('dataset_size', 'Unknown'),
                    'training_time': model_perf.get('training_time', 0),
                    'logged_at': model_perf.get('logged_at', 'Unknown'),
                    'metric_rank': model_perf.get('metrics', {}).get('rank', 'Unknown'),
                    'metric_rmse': model_perf.get('metrics', {}).get('rmse', 'Unknown'),
                    'metric_mae': model_perf.get('metrics', {}).get('mae', 'Unknown'),
                    'metric_training_time': model_perf.get('metrics', {}).get('training_time', 0),
                    'metric_task_type': model_perf.get('metrics', {}).get('task_type', 'Unknown'),
                    'metric_mean_per_class_error': model_perf.get('metrics', {}).get('mean_per_class_error', 'Unknown')
                }
                
                # Add classification metrics if available
                metrics = model_perf.get('metrics', {})
                
                # For multinomial classification, some metrics might not be available
                task_type = metrics.get('task_type', 'unknown')
                
                if task_type == 'multinomial':
                    # Multinomial classification metrics
                    classification_metrics = {
                        'metric_auc': 'N/A (multinomial)',
                        'metric_gini': 'N/A (multinomial)',
                        'metric_f1': metrics.get('f1', 'Unknown'),
                        'metric_accuracy': metrics.get('accuracy', 'Unknown'),
                        'metric_mcc': metrics.get('mcc', 'Unknown'),
                        'metric_logloss': metrics.get('logloss', 'Unknown'),
                        'metric_mean_per_class_error': metrics.get('mean_per_class_error', 'Unknown')
                    }
                else:
                    # Binomial classification or regression metrics
                    # Try different possible metric keys
                    classification_metrics = {
                        'metric_auc': metrics.get('auc', metrics.get('classification_auc', 'Unknown')),
                        'metric_gini': metrics.get('gini', metrics.get('classification_gini', 'Unknown')),
                        'metric_f1': metrics.get('f1', metrics.get('classification_f1', 'Unknown')),
                        'metric_accuracy': metrics.get('accuracy', metrics.get('classification_accuracy', 'Unknown')),
                        'metric_mcc': metrics.get('mcc', metrics.get('classification_mcc', 'Unknown')),
                        'metric_logloss': metrics.get('logloss', metrics.get('classification_logloss', 'Unknown'))
                    }
                
                # Add classification metrics to row
                row.update(classification_metrics)
                
                csv_data.append(row)
            
            # Create CSV file
            csv_path = metrics_dir / "individual_model_performance.csv"
            
            if csv_data:
                # Convert to DataFrame for easier CSV export
                import pandas as pd
                df = pd.DataFrame(csv_data)
                df.to_csv(csv_path, index=False)
                
                logger.info(f"✅ Exported {len(csv_data)} model performance records to CSV: {csv_path}")
                return str(csv_path)
            else:
                logger.warning("⚠️ No model performance data to export")
                return ""
                
        except Exception as e:
            logger.error(f"❌ Failed to export model performance to CSV: {e}")
            return ""
    
    def export_leaderboard_to_csv(self, leaderboard, output_dir: str = None) -> str:
        """Export leaderboard to CSV format"""
        try:
            if output_dir is None:
                output_dir = self.config.output_dir
            
            # Create results directory
            results_dir = Path(output_dir) / "results"
            results_dir.mkdir(parents=True, exist_ok=True)
            
            # Convert leaderboard to DataFrame if it's not already
            if hasattr(leaderboard, 'as_data_frame'):
                df = leaderboard.as_data_frame()
            elif isinstance(leaderboard, pd.DataFrame):
                df = leaderboard
            else:
                logger.warning("⚠️ Leaderboard format not recognized for CSV export")
                return ""
            
            # Save to CSV
            csv_path = results_dir / "model_leaderboard.csv"
            df.to_csv(csv_path, index=False)
            
            logger.info(f"✅ Leaderboard exported to CSV: {csv_path}")
            return str(csv_path)
            
        except Exception as e:
            logger.error(f"❌ Failed to export leaderboard to CSV: {e}")
            return "" 

    def export_consolidated_model_performance_to_csv(self, output_dir: str = None) -> str:
        """Export consolidated best metrics per model to a single CSV for quick consumption.

        Creates results/model_performance.csv containing one row per model with
        core metrics across classification/regression.
        """
        try:
            if output_dir is None:
                output_dir = self.config.output_dir

            results_dir = Path(output_dir) / "results"
            results_dir.mkdir(parents=True, exist_ok=True)

            rows = []
            leaderboard_df = None
            models = self.current_run_metrics.get('model_performance', {}) if self.current_run_metrics else {}

            # Try to load leaderboard CSV for fallback metrics (e.g., logloss, rmse for multinomial)
            try:
                lb_path = Path(output_dir) / 'results' / 'model_leaderboard.csv'
                if lb_path.exists():
                    leaderboard_df = pd.read_csv(lb_path)
                else:
                    leaderboard_df = None
            except Exception:
                leaderboard_df = None

            for model_id, model_perf in models.items():
                metrics = model_perf.get('metrics', {}) or {}

                # Basic fields
                row = {
                    'model_id': model_id,
                    'algorithm': model_perf.get('algorithm', 'Unknown'),
                    'task_type': metrics.get('task_type', 'unknown'),
                    'training_time': model_perf.get('training_time', None),
                    'dataset_size': model_perf.get('dataset_size', None),
                    'logged_at': model_perf.get('logged_at', '')
                }

                # Classification metrics
                auc_val = metrics.get('auc', metrics.get('classification_auc'))
                gini_val = metrics.get('gini', metrics.get('classification_gini'))
                # Derive Gini if missing and AUC available
                try:
                    if gini_val is None and isinstance(auc_val, (int, float)):
                        gini_val = 2 * float(auc_val) - 1.0
                except Exception:
                    pass

                # Prepare defaults
                f1_val = metrics.get('f1', metrics.get('classification_f1'))
                acc_val = metrics.get('accuracy', metrics.get('classification_accuracy'))
                mcc_val = metrics.get('mcc', metrics.get('classification_mcc'))
                logloss_val = metrics.get('logloss', metrics.get('classification_logloss'))
                mpce_val = metrics.get('mean_per_class_error')

                # Fallback to leaderboard for missing common metrics (notably multiclass)
                if leaderboard_df is not None:
                    try:
                        lb_row = leaderboard_df[leaderboard_df['model_id'] == model_id]
                        if not lb_row.empty:
                            if pd.isna(logloss_val) or logloss_val is None:
                                if 'logloss' in lb_row.columns:
                                    lv = lb_row['logloss'].iloc[0]
                                    if pd.notna(lv):
                                        logloss_val = float(lv)
                            if pd.isna(mpce_val) or mpce_val is None:
                                if 'mean_per_class_error' in lb_row.columns:
                                    mv = lb_row['mean_per_class_error'].iloc[0]
                                    if pd.notna(mv):
                                        mpce_val = float(mv)
                    except Exception:
                        pass

                row.update({
                    'auc': auc_val,
                    'gini': gini_val,
                    'f1': f1_val,
                    'accuracy': acc_val,
                    'mcc': mcc_val,
                    'logloss': logloss_val,
                    'mean_per_class_error': mpce_val
                })

                # Regression metrics
                rmse_val = metrics.get('rmse')
                mae_val = metrics.get('mae')
                mse_val = metrics.get('mse')
                r2_val = metrics.get('r2')

                # Fallbacks from leaderboard for regression-like numeric summaries
                if leaderboard_df is not None:
                    try:
                        lb_row = leaderboard_df[leaderboard_df['model_id'] == model_id]
                        if not lb_row.empty:
                            if (pd.isna(rmse_val) or rmse_val is None) and 'rmse' in lb_row.columns:
                                rv = lb_row['rmse'].iloc[0]
                                if pd.notna(rv):
                                    rmse_val = float(rv)
                            if (pd.isna(mse_val) or mse_val is None) and 'mse' in lb_row.columns:
                                mv = lb_row['mse'].iloc[0]
                                if pd.notna(mv):
                                    mse_val = float(mv)
                    except Exception:
                        pass

                row.update({
                    'rmse': rmse_val,
                    'mae': mae_val,
                    'mse': mse_val,
                    'r2': r2_val
                })

                rows.append(row)

            csv_path = results_dir / "model_performance.csv"

            if rows:
                df = pd.DataFrame(rows)
                df.to_csv(csv_path, index=False)
                logger.info(f"✅ Consolidated model performance exported to CSV: {csv_path}")
                return str(csv_path)
            else:
                logger.warning("⚠️ No model performance logged; consolidated CSV not created")
                return ""

        except Exception as e:
            logger.error(f"❌ Failed to export consolidated model performance: {e}")
            return ""