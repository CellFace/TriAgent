#!/usr/bin/env python3
"""
Model Explainer Orchestrator

- Coordinates H2O explainability utilities
- Produces JSON-serializable reports
- Saves outputs under configured automl run directories
"""

import logging
from typing import Dict, Any, List, Optional
from pathlib import Path
import json
import warnings
import pandas as pd

from .h2o_explainer import H2OExplainer
from .permutation import PermutationImportance
from .pdp_ice import PDPICE

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)

class ModelExplainer:
    def __init__(self, config):
        self.config = config
        self.h2o_explainer = H2OExplainer(config)
        self.permutation = PermutationImportance(config)
        self.pdp_ice = PDPICE(config)
        self.results: Dict[str, Any] = {}

    def explain(self, model, frame, feature_columns: List[str], target_column: str) -> Dict[str, Any]:
        logger.info("🔍 Running comprehensive model explainability...")
        
        # Initialize comprehensive report
        report: Dict[str, Any] = {
            'global_explain': {},
            'variable_importance': {},
            'shap_summary': {},
            'partial_dependence': {},
            'ice_plots': {},
            'model_correlation': {},
            'residual_analysis': {},
            'confusion_matrix': {},
            'predict_contributions': {},
            'permutation_importance': {},
            'feature_columns': feature_columns,
            'target_column': target_column,
            'explanation_timestamp': pd.Timestamp.now().isoformat()
        }
        
        try:
            # 1. Global explain summary
            report['global_explain'] = self.h2o_explainer.global_explain(model, frame)
            
            # 2. Variable importance (most critical)
            report['variable_importance'] = self.h2o_explainer.variable_importance(model, frame, top_n=20)
            
            # 3. SHAP summary
            report['shap_summary'] = self.h2o_explainer.shap_summary(model, frame, top_n=20)
            
            # 4. Partial dependence plots
            report['partial_dependence'] = self.h2o_explainer.partial_dependence(model, frame, top_n=8)
            
            # 5. ICE plots
            report['ice_plots'] = self.h2o_explainer.ice_plots(model, frame, top_n=8)
            
            # 6. Model correlation (if multiple models available)
            if hasattr(model, 'leaderboard') or isinstance(model, list):
                report['model_correlation'] = self.h2o_explainer.model_correlation(model, frame)
            
            # 7. Residual analysis
            report['residual_analysis'] = self.h2o_explainer.residual_analysis(model, frame)
            
            # 8. Confusion matrix (for classification)
            report['confusion_matrix'] = self.h2o_explainer.confusion_matrix(model, frame)
            
            # 9. Prediction contributions
            report['predict_contributions'] = self.h2o_explainer.predict_contributions(model, frame)
            
            # 10. Permutation importance
            report['permutation_importance'] = self.h2o_explainer.permutation_importance(model, frame, y=target_column)
            
            logger.info("✅ Comprehensive explainability completed")
            
        except Exception as e:
            logger.error(f"Failed to generate comprehensive explainability: {e}")
            report['error'] = str(e)
        
        self.results = report
        return report

    def save_report(self, output_dir: str) -> str:
        try:
            # Always save the main explain report (historical location)
            path = Path(output_dir) / 'explain' / 'explain_report.json'
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, 'w') as f:
                json.dump(self.results, f, indent=2, default=str)
            logger.info(f"Saved explain report to {path}")

            # Additionally save structured artifacts under explanations/ and feature_importance/
            explanations_dir = Path(output_dir) / 'explanations'
            explanations_dir.mkdir(parents=True, exist_ok=True)

            # 1) Save full explanation summary (JSON)
            with open(explanations_dir / 'explanation_summary.json', 'w') as f:
                json.dump(self.results, f, indent=2, default=str)

            # 2) Save variable importance (CSV) if available
            try:
                vi = self.results.get('variable_importance', {})
                top_feats = vi.get('top_features')
                if isinstance(top_feats, list) and len(top_feats) > 0:
                    fi_dir = Path(output_dir) / 'feature_importance'
                    fi_dir.mkdir(parents=True, exist_ok=True)
                    pd.DataFrame(top_feats).to_csv(fi_dir / 'variable_importance.csv', index=False)
            except Exception as e:
                logger.debug(f"Skipping variable importance CSV export: {e}")

            # 3) Save permutation importance (CSV) if available
            try:
                pi = self.results.get('permutation_importance', {})
                table = pi.get('table')
                if isinstance(table, list) and len(table) > 0:
                    fi_dir = Path(output_dir) / 'feature_importance'
                    fi_dir.mkdir(parents=True, exist_ok=True)
                    pd.DataFrame(table).to_csv(fi_dir / 'permutation_importance.csv', index=False)
            except Exception as e:
                logger.debug(f"Skipping permutation importance CSV export: {e}")

            # 4) Save SHAP summary (JSON) for auditing
            try:
                shap = self.results.get('shap_summary', {})
                with open(explanations_dir / 'shap_summary.json', 'w') as f:
                    json.dump(shap if isinstance(shap, dict) else {'value': shap}, f, indent=2, default=str)
            except Exception as e:
                logger.debug(f"Skipping SHAP summary export: {e}")

            return str(path)
        except Exception as e:
            logger.error(f"Failed to save explain report: {e}")
            return ""

    def load_report(self, file_path: str) -> Dict[str, Any]:
        try:
            with open(file_path, 'r') as f:
                self.results = json.load(f)
            return self.results
        except Exception as e:
            logger.error(f"Failed to load explain report: {e}")
            return {}