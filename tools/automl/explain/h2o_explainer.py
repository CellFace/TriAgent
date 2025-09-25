#!/usr/bin/env python3
"""
H2O Native Explainability Implementation

This module implements comprehensive model explainability using H2O's native
explainability features as documented in the H2O documentation.
"""

import logging
import warnings
from typing import Dict, Any, List, Optional, Union
import pandas as pd
import numpy as np
from pathlib import Path
import json
import matplotlib.pyplot as plt
import h2o
from h2o.exceptions import H2OError

# Suppress warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

class H2OExplainer:
    """Comprehensive H2O model explainability using native H2O features"""
    
    def __init__(self, config):
        self.config = config
        self.explanation_results = {}
        # Ensure plots directory to persist figures drawn by H2O plotting APIs
        try:
            from pathlib import Path
            import matplotlib.pyplot as plt  # noqa: F401  (ensure backend ready)
            base = getattr(self.config, 'output_dir', None) or getattr(self.config, 'run_output_dir', None) or '.'
            self.plots_dir = Path(base) / 'plots'
            self.plots_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            # Fallback to CWD to avoid crashing explain
            self.plots_dir = Path('.')

    def _sanitize_name(self, name: str) -> str:
        try:
            safe = ''.join(ch if (ch.isalnum() or ch in ('-', '_', '.')) else '_' for ch in str(name))
            return safe[:120]
        except Exception:
            return 'feature'

    def _save_current_fig(self, filename: str) -> None:
        path = self.plots_dir / filename
        try:
            plt.gcf().savefig(path, dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"Saved plot to {path}")
        except Exception as e:
            logger.debug(f"Failed saving figure {path}: {e}")
    
    def _to_h2o_frame(self, frame):
        """Return an H2OFrame (convert from pandas if needed)."""
        if frame is not None and hasattr(frame, "nrows"):  # H2OFrame
            return frame
        if isinstance(frame, (pd.DataFrame, pd.Series)):
            return h2o.H2OFrame(frame)
        raise ValueError("Frame is not an H2OFrame or pandas DataFrame/Series")

    def _num_rows(self, frame) -> int:
        """Get number of rows from H2O frame or pandas DataFrame."""
        if frame is None:
            return 0
        if hasattr(frame, "nrows"):
            return int(frame.nrows)
        if hasattr(frame, "shape"):
            return int(frame.shape[0])
        return 0
        
    def global_explain(self, model, frame) -> Dict[str, Any]:
        """Generate global model explanations using H2O's explain() method"""
        try:
            logger.info("🔍 Generating global model explanations (h2o.explain)...")
            fr = self._to_h2o_frame(frame)
            explanations = h2o.explain(model, fr)  # functional API
            logger.info("✅ Global explanations generated via h2o.explain()")
            return {
                'available': True, 
                'method': 'h2o.explain',
                'explanations_count': len(explanations) if explanations is not None else 0
            }
        except Exception as e:
            logger.error(f"Failed to generate global explanations: {e}")
            return {'available': False, 'error': str(e)}
    
    def variable_importance(self, model, frame, top_n: int = 20) -> Dict[str, Any]:
        """Extract variable importance from H2O model"""
        try:
            logger.info("📊 Extracting variable importance...")
            if hasattr(model, 'varimp'):
                varimp_df = model.varimp(use_pandas=True)
                if isinstance(varimp_df, pd.DataFrame) and not varimp_df.empty:
                    # Handle different column name conventions
                    if 'Relative Importance' not in varimp_df.columns and 'relative_importance' in varimp_df.columns:
                        varimp_df = varimp_df.rename(columns={'relative_importance': 'Relative Importance'})
                    if 'Variable' not in varimp_df.columns and 'variable' in varimp_df.columns:
                        varimp_df = varimp_df.rename(columns={'variable': 'Variable'})
                    
                    varimp_df = varimp_df.sort_values('Relative Importance', ascending=False)
                    top_features = varimp_df.head(top_n)
                    return {
                        'available': True,
                        'method': 'model.varimp(use_pandas=True)',
                        'top_features': top_features.to_dict('records'),
                        'total_features': int(len(varimp_df)),
                        'top_n': int(top_n)
                    }
            logger.warning("Model does not provide variable importance")
            return {'available': False, 'error': 'Variable importance not available for this model'}
        except Exception as e:
            logger.error(f"Failed to extract variable importance: {e}")
            return {'available': False, 'error': str(e)}
    
    def shap_summary(self, model, frame, top_n: int = 20) -> Dict[str, Any]:
        """Generate SHAP summary plot and values"""
        try:
            logger.info("🔬 Generating SHAP summary...")
            fr = self._to_h2o_frame(frame)
            
            # Gate SHAP calls by model family + algo support
            model_category = getattr(getattr(model, "_model_json", {}), "get", lambda *_: None)("output", {}).get("model_category")
            algo = (model._model_json["algo"] if hasattr(model, "_model_json") else "").lower()
            
            is_tree = any(a in algo for a in ["gbm", "xgboost", "drf"])
            if (model_category or "").lower() == "multinomial" or not is_tree:
                msg = "SHAP not supported for this model (multinomial or non-tree). Falling back to PD/ICE."
                logger.warning(msg)
                return {'available': False, 'skipped': True, 'reason': msg}
            
            plot_generated = False
            try:
                h2o.shap_summary_plot(model, fr, top_n_features=top_n)
                plot_generated = True
            except Exception:
                if hasattr(model, 'shap_summary_plot'):
                    model.shap_summary_plot(fr)
                    plot_generated = True

            # Persist SHAP summary image if drawn
            try:
                model_id = getattr(model, 'model_id', None)
                suffix = f"_{model_id}" if model_id else ""
                self._save_current_fig(f"shap_summary{suffix}.png")
            except Exception:
                pass
            
            # Numeric contributions (faster to test than plotting)
            shap_values = None
            if hasattr(model, "predict_contributions"):
                try:
                    contrib = model.predict_contributions(fr.head(200))  # H2OFrame
                    shap_values = f"Contributions calculated for {contrib.nrows} rows"
                except Exception as e:
                    logger.debug(f"SHAP contributions failed: {e}")
            
            sample_rows = min(5, self._num_rows(fr))
            shap_rows = []
            if hasattr(model, 'shap_explain_row_plot') and sample_rows > 0:
                for i in range(sample_rows):
                    try:
                        model.shap_explain_row_plot(fr, row_index=i)
                        # Persist local explanation image per sampled row
                        try:
                            model_id = getattr(model, 'model_id', None)
                            suffix = f"_{model_id}" if model_id else ""
                            self._save_current_fig(f"shap_local_row{i}{suffix}.png")
                        except Exception:
                            pass
                        shap_rows.append(i)
                    except Exception:
                        pass
            
            logger.info("✅ SHAP summary generated successfully")
            return {
                'available': True, 
                'method': 'h2o.shap_summary_plot',
                'plot_generated': bool(plot_generated),
                'shap_values': shap_values,
                'sampled_rows': shap_rows, 
                'top_n_features': int(top_n)
            }
        except Exception as e:
            logger.error(f"Failed to generate SHAP summary: {e}")
            return {'available': False, 'error': str(e)}
    
    def partial_dependence(self, model, frame, features: List[str] = None, 
                          top_n: int = 5) -> Dict[str, Any]:
        """Generate partial dependence plots"""
        try:
            logger.info("📈 Generating partial dependence plots...")
            fr = self._to_h2o_frame(frame)
            
            if not features:
                # Get top features from variable importance
                varimp_result = self.variable_importance(model, fr, top_n=top_n)
                if varimp_result.get('available', False):
                    features = [f.get('Variable') or f.get('variable')
                              for f in varimp_result.get('top_features', [])[:top_n]]
                    features = [f for f in features if f]
                else:
                    # Fallback to frame names
                    if hasattr(fr, 'names'):
                        features = list(fr.names)[:min(top_n, len(fr.names))]
                    else:
                        features = []
            
            pd_results = {}
            for feature in features:
                try:
                    h2o.pd_plot(model, fr, column=feature)
                    # save figure for this feature
                    try:
                        self._save_current_fig(f"pd_{self._sanitize_name(feature)}.png")
                    except Exception:
                        pass
                    pd_results[feature] = {
                        'available': True,
                        'plot_generated': True
                    }
                except Exception as e:
                    pd_results[feature] = {
                        'available': False,
                        'error': str(e)
                    }
            
            logger.info(f"✅ Partial dependence plots generated for {len(features)} features")
            return {
                'available': True,
                'method': 'h2o.pd_plot',
                'features_processed': len(features),
                'results': pd_results
            }
            
        except Exception as e:
            logger.error(f"Failed to generate partial dependence plots: {e}")
            return {'available': False, 'error': str(e)}
    
    def ice_plots(self, model, frame, features: List[str] = None, 
                  top_n: int = 5) -> Dict[str, Any]:
        """Generate Individual Conditional Expectation (ICE) plots"""
        try:
            logger.info("🧊 Generating ICE plots...")
            fr = self._to_h2o_frame(frame)
            
            if not features:
                # Get top features from variable importance
                varimp_result = self.variable_importance(model, fr, top_n=top_n)
                if varimp_result.get('available', False):
                    features = [f.get('Variable') or f.get('variable')
                              for f in varimp_result.get('top_features', [])[:top_n]]
                    features = [f for f in features if f]
                else:
                    # Fallback to frame names
                    if hasattr(fr, 'names'):
                        features = list(fr.names)[:min(top_n, len(fr.names))]
                    else:
                        features = []
            
            ice_results = {}
            for feature in features:
                try:
                    h2o.ice_plot(model, fr, column=feature)
                    # save figure for this feature
                    try:
                        self._save_current_fig(f"ice_{self._sanitize_name(feature)}.png")
                    except Exception:
                        pass
                    ice_results[feature] = {
                        'available': True,
                        'plot_generated': True
                    }
                except Exception as e:
                    ice_results[feature] = {
                        'available': False,
                        'error': str(e)
                    }
            
            logger.info(f"✅ ICE plots generated for {len(features)} features")
            return {
                'available': True,
                'method': 'h2o.ice_plot',
                'features_processed': len(features),
                'results': ice_results
            }
            
        except Exception as e:
            logger.error(f"Failed to generate ICE plots: {e}")
            return {'available': False, 'error': str(e)}
    
    def model_correlation(self, models: List, frame) -> Dict[str, Any]:
        """Generate model correlation heatmap"""
        try:
            logger.info("🔄 Generating model correlation heatmap...")
            fr = self._to_h2o_frame(frame)
            h2o.model_correlation_heatmap(models, fr)
            logger.info("✅ Model correlation heatmap generated")
            return {
                'available': True,
                'method': 'h2o.model_correlation_heatmap',
                'plot_generated': True
            }
        except Exception as e:
            logger.error(f"Failed to generate model correlation: {e}")
            return {'available': False, 'error': str(e)}
    
    def residual_analysis(self, model, frame) -> Dict[str, Any]:
        """Generate residual analysis plots"""
        try:
            logger.info("📊 Generating residual analysis...")
            fr = self._to_h2o_frame(frame)

            model_category = getattr(getattr(model, "_model_json", {}), "get", lambda *_: None)("output", {}).get("model_category")
            if (model_category or "").lower() != "regression":
                msg = "Residual analysis is only available for regression models."
                logger.info(msg)
                return {'available': False, 'skipped': True, 'reason': msg}

            model.residual_analysis_plot(fr)  # <- Python method for single model
            try:
                self._save_current_fig("residual_analysis.png")
            except Exception:
                pass
            logger.info("✅ Residual analysis generated")
            return {'available': True, 'method': 'model.residual_analysis_plot', 'plot_generated': True}
        except Exception as e:
            logger.error(f"Failed to generate residual analysis: {e}")
            return {'available': False, 'error': str(e)}
    
    def confusion_matrix(self, model, frame) -> Dict[str, Any]:
        """Generate confusion matrix for classification models only"""
        try:
            logger.info("📋 Generating confusion matrix...")
            fr = self._to_h2o_frame(frame)
            # Gate by model category: only for binomial/multinomial
            model_category = getattr(getattr(model, "_model_json", {}), "get", lambda *_: None)("output", {}).get("model_category")
            if (model_category or "").lower() not in ("binomial", "multinomial"):
                msg = "Confusion matrix is only available for classification models."
                logger.info(msg)
                return {'available': False, 'skipped': True, 'reason': msg}

            perf = model.model_performance(test_data=fr)
            cm = perf.confusion_matrix()
            cm_df = None
            try:
                cm_df = cm.as_data_frame()
            except Exception:
                pass
            logger.info("✅ Confusion matrix generated")
            return {
                'available': True,
                'method': 'model.model_performance().confusion_matrix()',
                'matrix_generated': True,
                'matrix': cm_df.to_dict('list') if isinstance(cm_df, pd.DataFrame) else None
            }
        except Exception as e:
            logger.error(f"Failed to generate confusion matrix: {e}")
            return {'available': False, 'error': str(e)}
    
    def comprehensive_explain(self, model, frame, output_dir: str = None) -> Dict[str, Any]:
        """Generate comprehensive model explanations"""
        try:
            logger.info("🔍 Generating comprehensive model explanations...")
            
            explanations = {}
            
            # 1. Variable importance
            explanations['variable_importance'] = self.variable_importance(model, frame)
            
            # 2. Variable importance plot
            explanations['variable_importance_plot'] = self.variable_importance_plot(model, frame)
            
            # 3. SHAP summary
            explanations['shap_summary'] = self.shap_summary(model, frame)
            
            # 4. Partial dependence plots
            explanations['partial_dependence'] = self.partial_dependence(model, frame)
            
            # 5. ICE plots
            explanations['ice_plots'] = self.ice_plots(model, frame)
            
            # 6. Residual analysis (for regression)
            explanations['residual_analysis'] = self.residual_analysis(model, frame)
            
            # 7. Confusion matrix (only for classification)
            explanations['confusion_matrix'] = self.confusion_matrix(model, frame)
            
            # Save explanations if output directory provided
            if output_dir:
                self._save_explanations(explanations, output_dir)
            
            logger.info("✅ Comprehensive explanations generated")
            return explanations
            
        except Exception as e:
            logger.error(f"Failed to generate comprehensive explanations: {e}")
            return {'error': str(e)}
    
    def _save_explanations(self, explanations: Dict[str, Any], output_dir: str):
        """Save explanation results to files"""
        try:
            output_path = Path(output_dir)
            
            # Save variable importance as CSV
            if explanations.get('variable_importance', {}).get('available', False):
                varimp_dir = output_path / 'feature_importance'
                varimp_dir.mkdir(parents=True, exist_ok=True)
                
                varimp_data = explanations['variable_importance']['top_features']
                varimp_df = pd.DataFrame(varimp_data)
                varimp_df.to_csv(varimp_dir / 'variable_importance.csv', index=False)
                
                # Create variable importance plot
                self._create_varimp_plot(varimp_df, varimp_dir)
            
            # Save explanation summary
            summary_path = output_path / 'explanations'
            summary_path.mkdir(parents=True, exist_ok=True)
            
            with open(summary_path / 'explanation_summary.json', 'w') as f:
                json.dump(explanations, f, indent=2, default=str)
                
            logger.info(f"✅ Explanations saved to {output_dir}")
            
        except Exception as e:
            logger.error(f"Failed to save explanations: {e}")
    
    def _create_varimp_plot(self, varimp_df: pd.DataFrame, output_dir: Path):
        """Create variable importance visualization"""
        try:
            plt.figure(figsize=(12, 8))
            
            # Sort by importance
            varimp_df = varimp_df.sort_values('Relative_Importance', ascending=True)
            
            # Create horizontal bar plot
            plt.barh(range(len(varimp_df)), varimp_df['Relative_Importance'])
            plt.yticks(range(len(varimp_df)), varimp_df['Variable'])
            plt.xlabel('Relative Importance')
            plt.title('Feature Importance Ranking')
            plt.tight_layout()
            
            # Save plot
            plt.savefig(output_dir / 'variable_importance_plot.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info("✅ Variable importance plot created")
            
        except Exception as e:
            logger.error(f"Failed to create variable importance plot: {e}")
    
    def variable_importance_plot(self, model, frame, output_dir: str = None) -> Dict[str, Any]:
        """Generate variable importance plot using H2O's native method"""
        try:
            logger.info("📊 Generating variable importance plot...")
            
            if hasattr(model, 'varimp_plot'):
                # Use H2O's native variable importance plot (no frame parameter needed)
                model.varimp_plot()
                logger.info("✅ Variable importance plot generated using H2O native method")
                return {
                    'available': True,
                    'method': 'model.varimp_plot',
                    'plot_generated': True
                }
            else:
                logger.warning("Model does not support variable importance plotting")
                return {'available': False, 'error': 'Variable importance plotting not supported'}
                
        except Exception as e:
            logger.error(f"Failed to generate variable importance plot: {e}")
            return {'available': False, 'error': str(e)}
    
    def predict_contributions(self, model, frame) -> Dict[str, Any]:
        """Get prediction contributions (SHAP values) for individual predictions"""
        try:
            logger.info("🔍 Getting prediction contributions...")
            fr = self._to_h2o_frame(frame)
            
            if hasattr(model, 'shap_explain_row_plot'):
                sample_rows = min(10, self._num_rows(fr))
                contributions = []
                
                for i in range(sample_rows):
                    try:
                        row_plot = model.shap_explain_row_plot(fr, row_index=i)
                        contributions.append(f"Row {i} contributions generated")
                    except Exception as e:
                        logger.debug(f"Row {i} contribution failed: {e}")
                
                logger.info(f"✅ Prediction contributions generated for {len(contributions)} rows")
                return {
                    'available': True,
                    'method': 'model.shap_explain_row_plot',
                    'rows_processed': len(contributions),
                    'contributions': contributions
                }
            else:
                logger.warning("Model does not support prediction contributions")
                return {'available': False, 'error': 'Prediction contributions not supported'}
                
        except Exception as e:
            logger.error(f"Failed to get prediction contributions: {e}")
            return {'available': False, 'error': str(e)}
    
    def permutation_importance(self, model, frame, y: str = None) -> Dict[str, Any]:
        """Calculate permutation importance"""
        try:
            logger.info("🔄 Calculating permutation importance (table + optional plot)...")
            fr = self._to_h2o_frame(frame)

            # 1) Table for JSON (pandas if possible)
            table = model.permutation_importance(
                fr, use_pandas=True,  # <-- correct place for use_pandas
                n_samples=10000, n_repeats=1, metric="AUTO"
            )

            # 2) Try plotting (optional)
            try:
                result = model.permutation_importance_plot(
                    fr, n_samples=10000, n_repeats=1, metric="AUTO", num_of_features=10, server=True
                )
                # result.figure() is available if you want to save it
                plot_generated = True
            except Exception as pe:
                logger.debug(f"Permutation importance plot skipped: {pe}")
                plot_generated = False

            logger.info("✅ Permutation importance calculated using model.permutation_importance")
            return {
                'available': True,
                'method': 'model.permutation_importance (+ _plot)',
                'importance_calculated': True,
                'plot_generated': plot_generated,
                'table': table.to_dict('records') if isinstance(table, pd.DataFrame) else None
            }
        except Exception as e:
            logger.error(f"Failed to calculate permutation importance: {e}")
            return {'available': False, 'error': str(e)}