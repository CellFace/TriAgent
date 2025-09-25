#!/usr/bin/env python3
"""
Partial Dependence and ICE Utilities

- For H2O: use partial_dependence_plot if available
- For sklearn: use sklearn.inspection.partial_dependence
- Returns JSON-serializable summaries (grid values and mean predictions)
"""

import logging
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

class PDPICE:
    def __init__(self, config):
        self.config = config

    def h2o_partial_dependence(self, model, frame, features: List[str]) -> Dict[str, Any]:
        out: Dict[str, Any] = {'available': False}
        try:
            if hasattr(model, 'partial_dependence_plot'):
                # h2o models often have PDP via .partial_dependence_plot; returns frame/plot
                res = {}
                for feat in features:
                    try:
                        pdp = model.partial_dependence_plot(data=frame, cols=[feat])
                        # pdp is a dict with 'plot' and 'data' (H2OFrame)
                        if isinstance(pdp, dict) and 'data' in pdp:
                            df = pdp['data'].as_data_frame(use_pandas=True)
                            res[feat] = {
                                'grid': df.iloc[:, 0].tolist(),
                                'mean_response': df.iloc[:, 1].astype(float).tolist()
                            }
                    except Exception as e:
                        logger.debug(f"PDP failed for {feat}: {e}")
                out['available'] = len(res) > 0
                out['pdp'] = res
            else:
                out['error'] = 'partial_dependence_plot not supported'
        except Exception as e:
            out['error'] = str(e)
        return out

    def sklearn_partial_dependence(self, estimator, X: pd.DataFrame, features: List[str]) -> Dict[str, Any]:
        out: Dict[str, Any] = {'available': False}
        try:
            from sklearn.inspection import PartialDependenceDisplay, partial_dependence
            from sklearn.preprocessing import OneHotEncoder
            from sklearn.compose import ColumnTransformer
            # Assume X is numeric; for non-numeric upstream encoding should be handled
            res = {}
            for feat in features:
                if feat not in X.columns:
                    continue
                try:
                    feat_idx = list(X.columns).index(feat)
                    pdp = partial_dependence(estimator, X, [feat_idx])
                    grid = pdp['values'][0].tolist()
                    avg = pdp['average'][0].ravel().tolist()
                    res[feat] = {
                        'grid': [float(v) for v in grid],
                        'mean_response': [float(v) for v in avg]
                    }
                except Exception as e:
                    logger.debug(f"Sklearn PDP failed for {feat}: {e}")
            out['available'] = len(res) > 0
            out['pdp'] = res
        except Exception as e:
            out['error'] = str(e)
        return out