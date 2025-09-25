#!/usr/bin/env python3
"""
Plot Orchestrator

- Generates plots from leaderboard, model performance, and explain reports
- Saves under <run>/plots
"""

import logging
from typing import Dict, Any, List
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import h2o

from .leaderboard_plotter import LeaderboardPlotter
from .metrics_plotter import MetricsPlotter
from .importance_plotter import ImportancePlotter

logger = logging.getLogger(__name__)

class PlotManager:
    def __init__(self, config):
        self.config = config
        self.leaderboard_plotter = LeaderboardPlotter(config)
        self.metrics_plotter = MetricsPlotter(config)
        self.importance_plotter = ImportancePlotter(config)

    def plot_all(self, aml, leaderboard, best_model, test_frame, feature_columns: List[str], target_column: str, explain_report: Dict[str, Any] = None) -> Dict[str, Any]:
        artifacts: Dict[str, Any] = {
            'leaderboard': None,
            'classification': {},
            'regression': {},
            'importance': {}
        }
        plots_dir = Path(self.config.output_dir) / 'plots'
        plots_dir.mkdir(parents=True, exist_ok=True)
        # Leaderboard
        try:
            artifacts['leaderboard'] = self.leaderboard_plotter.plot(leaderboard)
        except Exception as e:
            logger.debug(f"Leaderboard plotting failed: {e}")
        
        # Determine task type
        is_classification = True
        try:
            if hasattr(test_frame[target_column], 'nlevels'):
                is_classification = True
            else:
                # try to infer from evaluation/explain if needed
                pass
        except Exception:
            pass
        
        # Metrics plots
        try:
            if is_classification:
                artifacts['classification'] = self.metrics_plotter.plot_classification(best_model, test_frame, target_column)
            else:
                artifacts['regression'] = self.metrics_plotter.plot_regression(best_model, test_frame, target_column)
        except Exception as e:
            logger.debug(f"Metrics plotting failed: {e}")
        
        # Importance plots
        try:
            varimp_path = self.importance_plotter.plot_h2o_varimp(best_model)
            if varimp_path:
                artifacts['importance']['varimp'] = varimp_path
        except Exception as e:
            logger.debug(f"Varimp plotting failed: {e}")
        
        if explain_report:
            try:
                perm_path = self.importance_plotter.plot_permutation_from_report(explain_report)
                if perm_path:
                    artifacts['importance']['permutation'] = perm_path
            except Exception as e:
                logger.debug(f"Permutation plotting failed: {e}")

        # Additional H2O-native plots saved to plots/
        try:
            self._plot_varimp_heatmap(aml, test_frame, plots_dir)
        except Exception as e:
            logger.debug(f"varimp_heatmap plotting failed: {e}")
        try:
            self._plot_model_correlation_heatmap(aml, test_frame, plots_dir)
        except Exception as e:
            logger.debug(f"model_correlation_heatmap plotting failed: {e}")
        try:
            self._plot_learning_curve(best_model, plots_dir)
        except Exception as e:
            logger.debug(f"learning_curve plotting failed: {e}")
        try:
            self._plot_pareto_front(aml, plots_dir, test_frame)
        except Exception as e:
            logger.debug(f"pareto_front plotting failed: {e}")
        try:
            # Prefer PD/ICE on a tree-based model if available (better curves), otherwise use best_model
            pd_model = self._get_first_tree_model(aml) or best_model
            self._plot_pd_ice(aml, pd_model, test_frame, plots_dir)
        except Exception as e:
            logger.debug(f"pd/ice plotting failed: {e}")
        try:
            # Prefer SHAP on a tree-based model; fall back if needed
            shap_model = self._get_first_tree_model(aml) or best_model
            self._plot_shap(shap_model, test_frame, plots_dir)
        except Exception as e:
            logger.debug(f"shap plotting failed: {e}")
        try:
            self._plot_residual_analysis_if_regression(best_model, test_frame, plots_dir)
        except Exception as e:
            logger.debug(f"residual_analysis plotting failed: {e}")
        
        return artifacts

    def _save_current_fig(self, path: Path):
        try:
            plt.gcf().savefig(path, dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"Saved plot to {path}")
        except Exception as e:
            logger.debug(f"Failed saving figure {path}: {e}")

    def _save_plot_obj(self, plot_obj: Any, path: Path):
        try:
            # If H2O drew directly to the current figure and returned None
            if plot_obj is None:
                self._save_current_fig(path)
                return
            fig = None
            if hasattr(plot_obj, 'figure'):
                try:
                    fig_attr = getattr(plot_obj, 'figure')
                    fig = fig_attr() if callable(fig_attr) else fig_attr
                except Exception:
                    fig = None
            if fig is None and hasattr(plot_obj, 'savefig'):
                try:
                    plot_obj.savefig(path, dpi=300, bbox_inches='tight')
                    logger.info(f"Saved plot to {path}")
                    plt.close('all')
                    return
                except Exception:
                    fig = None
            if fig is not None:
                try:
                    fig.savefig(path, dpi=300, bbox_inches='tight')
                    logger.info(f"Saved plot to {path}")
                    plt.close(fig)
                    return
                except Exception:
                    pass
            # Fallback to current fig
            self._save_current_fig(path)
        except Exception as e:
            logger.debug(f"Failed saving plot object {path}: {e}")

    def _sanitize_name(self, name: str) -> str:
        try:
            safe = ''.join(ch if ch.isalnum() or ch in ('-', '_', '.') else '_' for ch in str(name))
            return safe[:120]
        except Exception:
            return 'feature'

    def _plot_varimp_heatmap(self, aml, test_frame, plots_dir: Path):
        if aml is None:
            return
        path = plots_dir / 'varimp_heatmap.png'
        try:
            plot_obj = None
            # Prefer AML method if available
            if hasattr(aml, 'varimp_heatmap'):
                plot_obj = aml.varimp_heatmap(test_frame)
            else:
                # Fallback to functional API using leaderboard
                plot_obj = h2o.varimp_heatmap(aml.leaderboard, test_frame)
            self._save_plot_obj(plot_obj, path)
        except Exception:
            # Try a small subset of leaderboard if full fails
            try:
                lb = aml.leaderboard
                metric = None
                try:
                    df = lb.as_data_frame()
                    cols = [c.lower() for c in df.columns]
                    for cand in ['mae', 'rmse', 'auc', 'logloss', 'mean_per_class_error', 'training_time_ms']:
                        if cand in cols:
                            metric = cand
                            break
                except Exception:
                    pass
                if hasattr(lb, 'sort') and metric:
                    sub = lb.sort(metric).head(10)
                    plot_obj = h2o.varimp_heatmap(sub, test_frame)
                    self._save_plot_obj(plot_obj, path)
            except Exception as e2:
                logger.debug(f"varimp_heatmap all attempts failed: {e2}")

    def _plot_model_correlation_heatmap(self, aml, test_frame, plots_dir: Path):
        if aml is None:
            return
        path = plots_dir / 'model_correlation_heatmap.png'
        try:
            plot_obj = None
            if hasattr(aml, 'model_correlation_heatmap'):
                plot_obj = aml.model_correlation_heatmap(test_frame)
            else:
                plot_obj = h2o.model_correlation_heatmap(aml.leaderboard, test_frame)
            self._save_plot_obj(plot_obj, path)
        except Exception:
            # Try subset
            try:
                lb = aml.leaderboard
                metric = None
                try:
                    df = lb.as_data_frame()
                    cols = [c.lower() for c in df.columns]
                    for cand in ['mae', 'rmse', 'auc', 'logloss', 'mean_per_class_error', 'training_time_ms']:
                        if cand in cols:
                            metric = cand
                            break
                except Exception:
                    pass
                if hasattr(lb, 'sort') and metric:
                    sub = lb.sort(metric).head(10)
                    plot_obj = h2o.model_correlation_heatmap(sub, test_frame)
                    self._save_plot_obj(plot_obj, path)
            except Exception as e2:
                # Try extended leaderboard API
                try:
                    ext_lb = h2o.automl.get_leaderboard(aml, extra_columns="training_time_ms")
                    plot_obj = h2o.model_correlation_heatmap(ext_lb.sort("training_time_ms").head(10), test_frame)
                    self._save_plot_obj(plot_obj, path)
                except Exception as e3:
                    # Try union of fastest + stacked ensembles
                    try:
                        lb_ext = h2o.automl.get_leaderboard(aml, extra_columns="training_time_ms").sort("training_time_ms")
                        fastest5 = lb_ext.head(5)
                        se_mask = lb_ext["model_id"].grep("StackedEnsemble", output_logical=True)
                        se_rows = lb_ext[se_mask]
                        union = fastest5.rbind(se_rows)
                        plot_obj = h2o.model_correlation_heatmap(union, test_frame)
                        self._save_plot_obj(plot_obj, path)
                    except Exception as e4:
                        logger.debug(f"model_correlation_heatmap all attempts failed: {e2}; ext: {e3}; union: {e4}")

    def _plot_learning_curve(self, model, plots_dir: Path):
        if model is None or not hasattr(model, 'learning_curve_plot'):
            return
        path = plots_dir / 'learning_curve.png'
        plot_obj = model.learning_curve_plot()
        self._save_plot_obj(plot_obj, path)

    def _plot_pareto_front(self, aml, plots_dir: Path, test_frame=None):
        if aml is None:
            return
        path = plots_dir / 'pareto_front.png'
        try:
            pf = aml.pareto_front()
            try:
                fig = pf.figure() if hasattr(pf, 'figure') else None
                if fig is not None:
                    fig.savefig(path, dpi=300, bbox_inches='tight')
                else:
                    self._save_current_fig(path)
            except Exception:
                self._save_current_fig(path)
        except Exception as e:
            logger.debug(f"pareto_front failed: {e}")

    def _top_feature(self, model) -> str:
        try:
            if hasattr(model, 'varimp'):
                df = model.varimp(use_pandas=True)
                if isinstance(df, pd.DataFrame) and not df.empty:
                    name_col = 'Variable' if 'Variable' in df.columns else ('variable' if 'variable' in df.columns else None)
                    if not name_col:
                        # heuristic: first column is name
                        name_col = df.columns[0]
                    # choose importance column
                    imp_col = None
                    for c in df.columns:
                        cl = c.lower()
                        if 'importance' in cl and 'scaled' not in cl and 'percentage' not in cl:
                            imp_col = c
                            break
                    if imp_col is None and len(df.columns) > 1:
                        imp_col = df.columns[1]
                    if name_col and imp_col:
                        return str(df.sort_values(imp_col, ascending=False).iloc[0][name_col])
        except Exception:
            pass
        return None

    def _plot_pd_ice(self, aml, model, test_frame, plots_dir: Path):
        if model is None:
            return
        feature = self._top_feature(model)
        if feature is None:
            return
        safe_feature = self._sanitize_name(feature)
        # PD multi-model
        try:
            if aml is not None and hasattr(aml, 'pd_multi_plot'):
                plot_obj = aml.pd_multi_plot(test_frame, feature)
                self._save_plot_obj(plot_obj, plots_dir / f'pd_multi_{safe_feature}.png')
            else:
                # Functional API fallback if available
                try:
                    plot_obj = h2o.pd_multi_plot(aml.leaderboard, test_frame, feature)
                    self._save_plot_obj(plot_obj, plots_dir / f'pd_multi_{safe_feature}.png')
                except Exception:
                    pass
        except Exception as e:
            logger.debug(f"pd_multi_plot failed: {e}")
        # PD single-model
        try:
            if hasattr(model, 'pd_plot'):
                plot_obj = model.pd_plot(test_frame, feature)
                out_path = plots_dir / f'pd_{safe_feature}.png'
                try:
                    plt.gcf().savefig(out_path, dpi=300, bbox_inches='tight')
                    logger.info(f"Saved plot to {out_path}")
                except Exception:
                    self._save_plot_obj(plot_obj, out_path)
            else:
                plot_obj = h2o.pd_plot(model, test_frame, column=feature)
                out_path = plots_dir / f'pd_{safe_feature}.png'
                try:
                    plt.gcf().savefig(out_path, dpi=300, bbox_inches='tight')
                    logger.info(f"Saved plot to {out_path}")
                except Exception:
                    self._save_plot_obj(plot_obj, out_path)
        except Exception as e:
            logger.debug(f"pd_plot failed: {e}")
        # ICE
        try:
            if hasattr(model, 'ice_plot'):
                plot_obj = model.ice_plot(test_frame, feature)
                out_path = plots_dir / f'ice_{safe_feature}.png'
                try:
                    plt.gcf().savefig(out_path, dpi=300, bbox_inches='tight')
                    logger.info(f"Saved plot to {out_path}")
                except Exception:
                    self._save_plot_obj(plot_obj, out_path)
            else:
                plot_obj = h2o.ice_plot(model, test_frame, column=feature)
                out_path = plots_dir / f'ice_{safe_feature}.png'
                try:
                    plt.gcf().savefig(out_path, dpi=300, bbox_inches='tight')
                    logger.info(f"Saved plot to {out_path}")
                except Exception:
                    self._save_plot_obj(plot_obj, out_path)
        except Exception as e:
            logger.debug(f"ice_plot failed: {e}")

    def _plot_shap(self, model, test_frame, plots_dir: Path):
        if model is None:
            return
        # Prefer to attempt; if unsupported, H2O will raise and we'll skip
        # SHAP summary
        try:
            plot_obj = None
            if hasattr(model, 'shap_summary_plot'):
                plot_obj = model.shap_summary_plot(test_frame)
            else:
                plot_obj = h2o.shap_summary_plot(model, test_frame)
            model_id = getattr(model, 'model_id', None)
            suffix = f"_{model_id}" if model_id else ""
            out_path = plots_dir / f'shap_summary{suffix}.png'
            try:
                plt.gcf().savefig(out_path, dpi=300, bbox_inches='tight')
                logger.info(f"Saved plot to {out_path}")
            except Exception:
                self._save_plot_obj(plot_obj, out_path)
        except Exception as e:
            logger.debug(f"shap_summary_plot failed: {e}")
        # SHAP local
        try:
            if hasattr(model, 'shap_explain_row_plot'):
                plot_obj = model.shap_explain_row_plot(test_frame, row_index=0)
                model_id = getattr(model, 'model_id', None)
                suffix = f"_{model_id}" if model_id else ""
                out_path = plots_dir / f'shap_local_row0{suffix}.png'
                try:
                    plt.gcf().savefig(out_path, dpi=300, bbox_inches='tight')
                    logger.info(f"Saved plot to {out_path}")
                except Exception:
                    self._save_plot_obj(plot_obj, out_path)
        except Exception as e:
            logger.debug(f"shap_explain_row_plot failed: {e}")

    def _plot_residual_analysis_if_regression(self, model, test_frame, plots_dir: Path):
        if model is None:
            return
        try:
            plot_obj = model.residual_analysis_plot(test_frame)
            self._save_plot_obj(plot_obj, plots_dir / 'residual_analysis.png')
        except Exception as e:
            logger.debug(f"residual_analysis_plot failed: {e}")

    def _get_first_tree_model(self, aml):
        try:
            if aml is None or not hasattr(aml, 'leaderboard'):
                return None
            lb = aml.leaderboard
            if lb is None:
                return None
            # Get up to top 10 model ids and return first tree-based
            df = lb.head(10).as_data_frame()
            if 'model_id' not in df.columns:
                return None
            model_ids = list(df['model_id'])
            # Prefer GBM/XGBoost for SHAP; then DRF
            preferred_order = ["gbm", "xgboost", "drf"]
            for algo_pref in preferred_order:
                for mid in model_ids:
                    try:
                        m = h2o.get_model(mid)
                        algo = (m._model_json["algo"] if hasattr(m, "_model_json") else "").lower()
                        if algo_pref in algo:
                            return m
                    except Exception:
                        continue
        except Exception:
            return None
        return None