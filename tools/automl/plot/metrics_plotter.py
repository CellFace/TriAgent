#!/usr/bin/env python3
"""
Metrics Plotter

- Classification: ROC, PR, Confusion Matrix
- Regression: Residuals, Pred vs Actual
"""

import logging
from typing import Optional
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import h2o

logger = logging.getLogger(__name__)

class MetricsPlotter:
    def __init__(self, config):
        self.config = config

    def _to_h2o_frame(self, frame):
        """Return an H2OFrame (convert from pandas if needed)."""
        if frame is not None and hasattr(frame, "nrows"):
            return frame
        if isinstance(frame, (pd.DataFrame, pd.Series)):
            return h2o.H2OFrame(frame)
        return frame

    def plot_classification(self, model, frame, target_col: str, prefix: str = 'classification') -> dict:
        out = {}
        try:
            # Ensure H2OFrame for metrics
            fr = self._to_h2o_frame(frame)
            if hasattr(model, 'model_performance'):
                perf = model.model_performance(fr)
                # Determine model category to gate plots (ROC/PR for binomial only)
                model_category = (getattr(getattr(model, "_model_json", {}), "get", lambda *_: None)("output", {}) or {}).get("model_category", "")
                model_category = (model_category or "").lower()

                # --- ROC (binomial only) ---
                if model_category == 'binomial':
                    try:
                        # H2O Python API: for binomial metrics, use fprs/tprs from the performance object
                        fprs = getattr(perf, 'fprs', None)
                        tprs = getattr(perf, 'tprs', None)
                        if callable(fprs):
                            fprs = fprs()
                        if callable(tprs):
                            tprs = tprs()
                        if fprs is not None and tprs is not None and len(fprs) > 1 and len(tprs) > 1:
                            fig, ax = plt.subplots(figsize=(6, 5))
                            ax.plot(fprs, tprs)
                            ax.plot([0, 1], [0, 1], 'k--', alpha=0.4)
                            ax.set_xlabel('FPR')
                            ax.set_ylabel('TPR')
                            ax.set_title('ROC Curve')
                            path = self._save(fig, f'{prefix}_roc.png')
                            out['roc'] = path
                    except Exception as e:
                        logger.debug(f"ROC plot failed: {e}")

                    # --- Precision-Recall (binomial only) ---
                    try:
                        # Use metrics API to get precision/recall across all thresholds
                        # metric('precision', thresholds='all') returns metrics aligned to all stored thresholds
                        prec = None
                        rec = None
                        if hasattr(perf, 'metric'):
                            try:
                                prec = perf.metric('precision', thresholds='all')
                                rec = perf.metric('recall', thresholds='all')
                            except Exception:
                                prec = None
                                rec = None
                        if prec is None or rec is None:
                            # fall back to direct methods without explicit thresholds
                            try:
                                prec = perf.precision()
                                rec = perf.recall()
                            except Exception:
                                prec = None
                                rec = None
                        # Normalize to 1-D numpy arrays
                        if prec is not None and rec is not None:
                            p = np.array(list(prec), dtype=float).ravel()
                            r = np.array(list(rec), dtype=float).ravel()
                            if p.size > 1 and r.size > 1:
                                # Some H2O versions may return dict-like or nested; attempt to coerce if lengths mismatch
                                if p.size != r.size:
                                    try:
                                        # If returned as (thresholds, values)
                                        if isinstance(prec, (list, tuple)) and len(prec) == 2:
                                            p = np.array(prec[1], dtype=float).ravel()
                                        if isinstance(rec, (list, tuple)) and len(rec) == 2:
                                            r = np.array(rec[1], dtype=float).ravel()
                                    except Exception:
                                        pass
                            if p.size > 1 and r.size > 1 and p.size == r.size:
                                fig, ax = plt.subplots(figsize=(6, 5))
                                ax.plot(r, p)
                                ax.set_xlabel('Recall')
                                ax.set_ylabel('Precision')
                                ax.set_title('Precision-Recall Curve')
                                path = self._save(fig, f'{prefix}_pr.png')
                                out['pr'] = path
                    except Exception as e:
                        logger.debug(f"PR plot failed: {e}")

                # --- Confusion Matrix (available for binomial & multinomial) ---
                try:
                    cm = perf.confusion_matrix()
                    df = None
                    # H2O can return either an object with as_data_frame() or an object with .table.as_data_frame()
                    if hasattr(cm, 'as_data_frame'):
                        df = cm.as_data_frame(use_pandas=True)
                    elif hasattr(cm, 'table') and hasattr(cm.table, 'as_data_frame'):
                        df = cm.table.as_data_frame()
                    if isinstance(df, pd.DataFrame) and not df.empty:
                        grid = df.select_dtypes(include=[np.number]).values
                        if grid.size > 0:
                            fig, ax = plt.subplots(figsize=(5, 4))
                            sns.heatmap(grid, annot=True, fmt='.0f', cmap='Blues', ax=ax)
                            ax.set_title('Confusion Matrix')
                            path = self._save(fig, f'{prefix}_confusion.png')
                            out['confusion'] = path
                except Exception as e:
                    logger.debug(f"Confusion plot failed: {e}")
        except Exception as e:
            logger.error(f"Classification metrics plotting failed: {e}")
        return out

    def plot_regression(self, model, frame, target_col: str, prefix: str = 'regression') -> dict:
        out = {}
        try:
            fr = self._to_h2o_frame(frame)
            preds = model.predict(fr)
            y_true = fr[target_col].as_data_frame(use_pandas=True)[target_col].astype(float).values
            y_pred = preds.as_data_frame(use_pandas=True).iloc[:, 0].astype(float).values
            residuals = y_true - y_pred
            
            # Residuals histogram
            try:
                fig, ax = plt.subplots(figsize=(6, 4))
                sns.histplot(residuals, bins=30, kde=True, ax=ax)
                ax.set_title('Residuals Distribution')
                path = self._save(fig, f'{prefix}_residuals.png')
                out['residuals_hist'] = path
            except Exception as e:
                logger.debug(f"Residuals hist failed: {e}")
            
            # Pred vs Actual
            try:
                fig, ax = plt.subplots(figsize=(6, 6))
                ax.scatter(y_true, y_pred, s=8, alpha=0.6)
                lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
                ax.plot(lims, lims, 'r--', alpha=0.5)
                ax.set_xlabel('Actual')
                ax.set_ylabel('Predicted')
                ax.set_title('Predicted vs Actual')
                path = self._save(fig, f'{prefix}_pred_vs_actual.png')
                out['pred_vs_actual'] = path
            except Exception as e:
                logger.debug(f"Pred vs Actual failed: {e}")
        except Exception as e:
            logger.error(f"Regression metrics plotting failed: {e}")
        return out

    def _save(self, fig, filename: str) -> str:
        out = Path(self.config.output_dir) / 'plots'
        out.mkdir(parents=True, exist_ok=True)
        path = out / filename
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        logger.info(f"Saved plot to {path}")
        return str(path)