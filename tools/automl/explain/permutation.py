#!/usr/bin/env python3
"""
Permutation Importance Utilities

- Uses H2O model.permutation_importance when available
- Falls back to sklearn.inspection.permutation_importance for pandas estimators
- Returns JSON-serializable summaries
"""

import logging
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

class PermutationImportance:
    def __init__(self, config):
        self.config = config

    def compute_h2o(self, model, frame, y: str) -> Dict[str, Any]:
        try:
            if hasattr(model, 'permutation_importance'):
                imp = model.permutation_importance(frame, y=y)
                df = imp.as_data_frame(use_pandas=True)
                if 'Variable' in df.columns and 'RelativeImportance' in df.columns:
                    return {
                        'available': True,
                        'importances': [
                            {
                                'feature': str(row['Variable']),
                                'relative': float(row['RelativeImportance'])
                            }
                            for _, row in df.iterrows()
                        ]
                    }
            return {'available': False, 'error': 'Not supported'}
        except Exception as e:
            return {'available': False, 'error': str(e)}

    def compute_sklearn(self, estimator, X: pd.DataFrame, y: pd.Series, n_repeats: int = 5, random_state: int = 42) -> Dict[str, Any]:
        try:
            from sklearn.inspection import permutation_importance as skl_perm
            res = skl_perm(estimator, X, y, n_repeats=n_repeats, random_state=random_state, scoring=None)
            importances = res.importances_mean
            stds = res.importances_std
            features = list(X.columns)
            return {
                'available': True,
                'importances': [
                    {
                        'feature': str(feat),
                        'mean': float(mean),
                        'std': float(std)
                    }
                    for feat, mean, std in zip(features, importances, stds)
                ]
            }
        except Exception as e:
            return {'available': False, 'error': str(e)}