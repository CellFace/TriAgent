#!/usr/bin/env python3
"""
Importance Plotter

- H2O varimp bar plots
- Permutation importance bar plots (from explain report)
"""

import logging
from typing import Dict, Any
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

logger = logging.getLogger(__name__)

class ImportancePlotter:
    def __init__(self, config):
        self.config = config

    def plot_h2o_varimp(self, model, top_n: int = 30, filename: str = 'varimp.png') -> str:
        try:
            if hasattr(model, 'varimp'):
                varimp = model.varimp(use_pandas=True)
                # H2O varimp may return list or DataFrame; try DataFrame first
                if isinstance(varimp, pd.DataFrame):
                    df = varimp
                    # Normalize column names to handle different H2O versions
                    if 'relative_importance' in df.columns:
                        x_col = 'relative_importance'
                    elif 'Relative Importance' in df.columns:
                        x_col = 'Relative Importance'
                    elif 'RelativeImportance' in df.columns:
                        x_col = 'RelativeImportance'
                    else:
                        logger.error(f"Could not find relative importance column. Available columns: {list(df.columns)}")
                        return ""
                    
                    # Find the feature column
                    if 'variable' in df.columns:
                        y_col = 'variable'
                    elif 'Variable' in df.columns:
                        y_col = 'Variable'
                    elif 'Feature' in df.columns:
                        y_col = 'Feature'
                    else:
                        logger.error(f"Could not find variable column. Available columns: {list(df.columns)}")
                        return ""
                        
                else:
                    # fallback: build DataFrame from list format
                    df = pd.DataFrame(varimp, columns=['variable', 'relative_importance', 'scaled_importance', 'percentage'])
                    x_col = 'relative_importance'
                    y_col = 'variable'
                
                df = df.head(top_n)
                plt.figure(figsize=(12, max(4, top_n * 0.4)))
                sns.barplot(data=df, x=x_col, y=y_col, orient='h')
                plt.title('H2O Variable Importance')
                plt.tight_layout()
                path = self._save(plt.gcf(), filename)
                return path
            return ""
        except Exception as e:
            logger.error(f"Failed to plot H2O varimp: {e}")
            return ""

    def plot_permutation_from_report(self, explain_report: Dict[str, Any], filename: str = 'permutation.png', top_n: int = 30) -> str:
        try:
            section = explain_report.get('permutation_importance', {})
            if not section.get('available', False):
                return ""
            items = section.get('importances', [])
            if not items:
                return ""
            df = pd.DataFrame(items)
            if 'relative' in df.columns:
                xcol = 'relative'
            elif 'mean' in df.columns:
                xcol = 'mean'
            else:
                return ""
            df = df.sort_values(xcol, ascending=False).head(top_n)
            plt.figure(figsize=(12, max(4, top_n * 0.4)))
            sns.barplot(data=df, x=xcol, y='feature', orient='h')
            plt.title('Permutation Feature Importance')
            plt.tight_layout()
            path = self._save(plt.gcf(), filename)
            return path
        except Exception as e:
            logger.error(f"Failed to plot permutation importance: {e}")
            return ""

    def _save(self, fig, filename: str) -> str:
        out = Path(self.config.output_dir) / 'plots'
        out.mkdir(parents=True, exist_ok=True)
        path = out / filename
        fig.savefig(path, dpi=150)
        plt.close(fig)
        logger.info(f"Saved plot to {path}")
        return str(path)