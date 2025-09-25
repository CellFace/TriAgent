#!/usr/bin/env python3
"""
Leaderboard Plotter

- Generates bar plots from H2O leaderboard
- Saves images to output directory
"""

import logging
from typing import Optional
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)

class LeaderboardPlotter:
    def __init__(self, config):
        self.config = config

    def plot(self, leaderboard, metric: Optional[str] = None, top_n: int = 20, filename: str = 'leaderboard.png') -> str:
        try:
            lb_df = leaderboard.as_data_frame()
            # Choose metric automatically
            metric = metric or self._choose_metric(lb_df)
            if metric not in lb_df.columns:
                logger.warning(f"Metric {metric} not in leaderboard; available: {list(lb_df.columns)}")
                return ""
            df = lb_df.head(top_n).copy()
            df = df[["model_id", metric]]
            plt.figure(figsize=(12, max(4, top_n * 0.4)))
            sns.barplot(data=df, x=metric, y="model_id", orient='h')
            plt.title(f"Top {min(top_n, len(df))} Models by {metric}")
            plt.tight_layout()
            out = Path(self.config.output_dir) / 'plots'
            out.mkdir(parents=True, exist_ok=True)
            path = out / filename
            plt.savefig(path, dpi=150)
            plt.close()
            logger.info(f"Saved leaderboard plot to {path}")
            return str(path)
        except Exception as e:
            logger.error(f"Failed to plot leaderboard: {e}")
            return ""

    def _choose_metric(self, df) -> str:
        preferred = ['auc', 'aupr', 'accuracy', 'f1', 'rmse', 'mae', 'r2']
        for m in preferred:
            if m in df.columns:
                return m
        # fallback
        for c in df.columns:
            if c not in ['model_id', 'algo']:
                return c
        return 'auc'