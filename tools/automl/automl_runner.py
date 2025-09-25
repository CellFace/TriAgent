#!/usr/bin/env python3
"""
Compact AutoML runner that mirrors the behavior in test_step3_automl_brief2.py

- Runs the Enhanced AutoML pipeline
- Extracts feature importances from saved artifacts
- Produces a quantitative Brief-2 text summary and JSON payload

Usage example:
  python automl_runner.py \
    --data_path /path/to/data.csv \
    --target_feature infection_type \
    --exclude_features '["sample_name","group_type",...]' \
    --output_dir /tmp/automl_out
"""

import argparse
import json
import sys
import logging
from pathlib import Path
from typing import List, Dict, Any


def _import_automl_pipeline():
    """Import AutoMLPipeline with a robust fallback path-based import."""
    # Ensure the repository's framework directory is on sys.path so that
    # "triagent_framework" becomes importable as a top-level package.
    try:
        import sys as _sys
        framework_dir = Path(__file__).resolve().parents[2]  # .../framework
        if str(framework_dir) not in _sys.path:
            _sys.path.insert(0, str(framework_dir))
    except Exception:
        pass

    try:
        from triagent_framework.tools.automl.main import AutoMLPipeline  # type: ignore
        return AutoMLPipeline
    except Exception:
        # Advanced fallback: fabricate package hierarchy so relative imports in main.py work
        import types as _types
        import sys as _sys
        here = Path(__file__).resolve().parent
        framework_pkg_dir = here.parents[2] / "triagent_framework"
        tools_pkg_dir = framework_pkg_dir / "tools"
        automl_pkg_dir = tools_pkg_dir / "automl"

        # Insert synthetic packages if not already present
        if "triagent_framework" not in _sys.modules:
            tri_pkg = _types.ModuleType("triagent_framework")
            tri_pkg.__path__ = [str(framework_pkg_dir)]  # type: ignore[attr-defined]
            _sys.modules["triagent_framework"] = tri_pkg
        if "triagent_framework.tools" not in _sys.modules:
            tools_pkg = _types.ModuleType("triagent_framework.tools")
            tools_pkg.__path__ = [str(tools_pkg_dir)]  # type: ignore[attr-defined]
            tools_pkg.__package__ = "triagent_framework"
            _sys.modules["triagent_framework.tools"] = tools_pkg
        if "triagent_framework.tools.automl" not in _sys.modules:
            automl_pkg = _types.ModuleType("triagent_framework.tools.automl")
            automl_pkg.__path__ = [str(automl_pkg_dir)]  # type: ignore[attr-defined]
            automl_pkg.__package__ = "triagent_framework.tools"
            _sys.modules["triagent_framework.tools.automl"] = automl_pkg

        # Load main.py under the fully-qualified package name
        main_py = automl_pkg_dir / "main.py"
        if main_py.exists():
            import importlib.util
            fqmn = "triagent_framework.tools.automl.main"
            spec = importlib.util.spec_from_file_location(fqmn, str(main_py))
            module = importlib.util.module_from_spec(spec)
            module.__package__ = "triagent_framework.tools.automl"  # for relative imports
            assert spec and spec.loader
            _sys.modules[fqmn] = module
            spec.loader.exec_module(module)  # type: ignore[attr-defined]
            return getattr(module, "AutoMLPipeline")
        raise


def _safe_read_feature_importance(output_dir: Path) -> dict:
    """Aggregate feature importances from CSV artifacts, similar to the test script."""
    feature_importance = {}
    try:
        import pandas as pd
        fi_dir = output_dir / "feature_importance"
        candidates = []
        for name in ("variable_importance.csv", "permutation_importance.csv"):
            p = fi_dir / name
            if p.exists():
                candidates.append(p)
        if not candidates and fi_dir.exists():
            candidates = list(fi_dir.rglob("*.csv"))

        for csv_path in candidates:
            try:
                df = pd.read_csv(csv_path)
                if df is None or df.empty:
                    continue
                cols = {c.strip().lower(): c for c in df.columns}
                feature_col = None
                weight_col = None
                for cand in ("variable", "feature", "feature_name"):
                    if cand in cols:
                        feature_col = cols[cand]
                        break
                for cand in ("relative_importance", "importance", "weight", "score"):
                    if cand in cols:
                        weight_col = cols[cand]
                        break
                if feature_col is None and "Variable" in df.columns:
                    feature_col = "Variable"
                if weight_col is None and "Relative Importance" in df.columns:
                    weight_col = "Relative Importance"
                if feature_col and weight_col:
                    sub = df[[feature_col, weight_col]].dropna()
                    for _, row in sub.iterrows():
                        try:
                            f = str(row[feature_col])
                            w = float(row[weight_col])
                            feature_importance[f] = feature_importance.get(f, 0.0) + w
                        except Exception:
                            continue
            except Exception:
                continue
        if feature_importance:
            total = sum(v for v in feature_importance.values() if v is not None)
            if total > 0:
                feature_importance = {k: v / total for k, v in feature_importance.items()}
    except Exception:
        pass
    return feature_importance


def _probe_h2o_startup():
    """Probe H2O startup capability and return status."""
    try:
        import h2o
        # Check if H2O is already running
        try:
            h2o.cluster().status()
            return True, None
        except:
            # Try to initialize H2O with minimal settings
            h2o.init(nthreads=1, max_mem_size="1G", port=54321, strict_version_check=False)
            return True, None
    except Exception as e:
        return False, str(e)

def run_automl_analysis(data_path: str, target_feature: str, excluded_features: List[str] = None, 
                       task_type: str = "auto", output_dir: str = None, max_models: int = None,
                       max_runtime_secs: int = None, seed: int = 42, log_level: str = "INFO",
                       mlflow: bool = False) -> Dict[str, Any]:
    """
    Programmatic interface for AutoML analysis - designed for graph integration.
    
    Args:
        data_path: Path to CSV data file
        target_feature: Name of target feature column
        excluded_features: List of feature names to exclude from training
        task_type: "auto", "classification", or "regression"
        output_dir: Override AutoML output directory
        max_models: Limit number of models for H2O AutoML
        max_runtime_secs: Time budget for H2O AutoML
        seed: Random seed
        log_level: Logging level
        mlflow: Enable MLflow tracking
        
    Returns:
        Dictionary containing AutoML results and metadata
    """
    try:
        # Set logging level
        try:
            logging.getLogger().setLevel(getattr(logging, log_level))
        except Exception:
            pass

        # Probe H2O startup capability
        h2o_ok, h2o_error = _probe_h2o_startup()
        if not h2o_ok:
            return {
                "status": "error",
                "message": f"H2O startup failed: {h2o_error}",
                "error_type": "h2o_startup_failure"
            }

        # Handle excluded features
        if excluded_features is None:
            excluded_features = []

        # Auto detect task type if requested
        detected_task = task_type
        if task_type == "auto":
            try:
                import pandas as _pd
                df_head = _pd.read_csv(data_path, nrows=200)
                if target_feature in df_head.columns:
                    unique_vals = df_head[target_feature].dropna().unique()
                    # Heuristic: numeric with > 20 unique -> regression; else classification
                    if _pd.api.types.is_numeric_dtype(df_head[target_feature]) and len(unique_vals) > 20:
                        detected_task = "regression"
                    else:
                        detected_task = "classification"
            except Exception:
                detected_task = "classification"

        # Import pipeline and instantiate
        AutoMLPipeline = _import_automl_pipeline()
        pipeline_kwargs = {}
        if output_dir:
            pipeline_kwargs['output_dir'] = output_dir
        if max_models is not None:
            pipeline_kwargs['max_models'] = max_models
        if max_runtime_secs is not None:
            pipeline_kwargs['time_budget_secs'] = max_runtime_secs
        if seed is not None:
            pipeline_kwargs['seed'] = seed
        if mlflow:
            pipeline_kwargs['mlflow_enabled'] = True
        pipeline = AutoMLPipeline(**pipeline_kwargs)

        # Run full pipeline with excluded features
        try:
            automl_summary = pipeline.run_complete_pipeline(
                data_path=data_path,
                target_column=target_feature,
                task_type=detected_task,
                enable_tracking=True,
                enable_explain=True,
                enable_plotting=True,
                excluded_features=excluded_features,
            )
        except Exception as e:
            return {
                "status": "error",
                "message": str(e),
                "error_type": "pipeline_failure",
                "output_dir": str(Path(getattr(pipeline, 'config', {}).output_dir)) if hasattr(pipeline, 'config') else None
            }

        # Build EDA overview akin to the test
        eda_overview = {
            "row_count": automl_summary.get("data_info", {}).get("rows", 0),
            "column_count": automl_summary.get("data_info", {}).get("columns", 0),
            "feature_list": automl_summary.get("data_info", {}).get("feature_columns", []),
            "feature_dtypes": automl_summary.get("data_info", {}).get("feature_dtypes", {}),
            "missingness_per_feature": automl_summary.get("data_info", {}).get("missingness", {}),
            "basic_statistics": automl_summary.get("data_info", {}).get("statistics", {}),
            "warnings": automl_summary.get("data_info", {}).get("warnings", []),
            "quick_look_figures": automl_summary.get("plots_and_artifacts", []),
            "data_quality_score": automl_summary.get("data_info", {}).get("quality_score", 0.8)
        }

        # Capture all training features used (after preprocessing and exclusions)
        try:
            # Reconstruct the full list of feature names used for training from the header and excludes
            # Prefer the actual feature columns if exposed in automl_summary
            all_training_features: list[str] = []
            try:
                # If the pipeline summary exposes feature columns, use them (future-proof)
                all_training_features = list(automl_summary.get("data_info", {}).get("feature_columns", []))
            except Exception:
                all_training_features = []

            if not all_training_features:
                # Fallback: read columns, drop excluded and target
                import pandas as _pd
                cols = list(_pd.read_csv(data_path, nrows=1).columns)
                all_training_features = [c for c in cols if c not in excluded_features and c != target_feature]
        except Exception:
            all_training_features = []

        # Extract model performance from CSV files
        model_performance = {}
        feature_importance = {}
        
        # Get output directory
        out_dir = Path(pipeline.config.output_dir)
        results_dir = out_dir / 'results'
        feature_importance_dir = out_dir / 'feature_importance'
        
        # Extract model performance from CSV
        model_perf_csv = results_dir / 'model_performance.csv'
        if model_perf_csv.exists():
            try:
                import pandas as pd
                import numpy as np
                df_perf = pd.read_csv(model_perf_csv)
                if not df_perf.empty:
                    # Get the best model (first row, sorted by performance)
                    best_model_row = df_perf.iloc[0]
                    
                    # Helper function to convert numpy types to Python native types
                    def convert_value(val):
                        if pd.isna(val):
                            return 'N/A'
                        elif isinstance(val, (np.integer, np.floating)):
                            return val.item()
                        else:
                            return val
                    
                    model_performance = {
                        "best_model": convert_value(best_model_row.get('model_id', 'Unknown')),
                        "algorithm": convert_value(best_model_row.get('algorithm', 'Unknown')),
                        "task_type": convert_value(best_model_row.get('task_type', 'Unknown')),
                        "accuracy": convert_value(best_model_row.get('accuracy', 'N/A')),
                        "auc": convert_value(best_model_row.get('auc', 'N/A')),
                        "f1": convert_value(best_model_row.get('f1', 'N/A')),
                        "mcc": convert_value(best_model_row.get('mcc', 'N/A')),
                        "logloss": convert_value(best_model_row.get('logloss', 'N/A')),
                        "mean_per_class_error": convert_value(best_model_row.get('mean_per_class_error', 'N/A'))
                    }
            except Exception as e:
                print(f"Warning: Could not parse model performance CSV: {e}")
        
        # Extract feature importance from CSV (variable importance first)
        varimp_csv = feature_importance_dir / 'variable_importance.csv'
        if varimp_csv.exists():
            try:
                import pandas as pd
                import numpy as np
                df_varimp = pd.read_csv(varimp_csv)
                if not df_varimp.empty:
                    # Convert to dictionary with feature names as keys and importance scores as values
                    # Convert numpy types to Python native types for JSON serialization
                    feature_importance = {}
                    for _, row in df_varimp.iterrows():
                        var_name = str(row.get('Variable', row.get('feature', row.get('variable', 'Unknown'))))
                        importance_val = row.get('Relative Importance', row.get('importance', row.get('Importance', 0.0)))
                        # Convert numpy types to Python native types
                        if isinstance(importance_val, (np.integer, np.floating)):
                            importance_val = importance_val.item()
                        elif pd.isna(importance_val):
                            importance_val = 0.0
                        feature_importance[var_name] = float(importance_val)
            except Exception as e:
                print(f"Warning: Could not parse variable importance CSV: {e}")

        # Fallback: use permutation importance if variable importance is missing/empty
        if not feature_importance:
            perm_csv = feature_importance_dir / 'permutation_importance.csv'
            if perm_csv.exists():
                try:
                    import pandas as pd
                    import numpy as np
                    df_perm = pd.read_csv(perm_csv)
                    if not df_perm.empty:
                        # Heuristically detect columns
                        cols_lower = {c.lower(): c for c in df_perm.columns}
                        name_col = cols_lower.get('variable') or cols_lower.get('feature') or cols_lower.get('name') or list(df_perm.columns)[0]
                        # Find an importance-like column
                        imp_col = None
                        for cand in ('importance', 'importance_mean', 'importance_value', 'score', 'permutation_importance'):
                            if cand in cols_lower:
                                imp_col = cols_lower[cand]
                                break
                        # Fallback to first numeric column other than the name
                        if imp_col is None:
                            numeric_cols = [c for c in df_perm.columns if c != name_col and pd.api.types.is_numeric_dtype(df_perm[c])]
                            imp_col = numeric_cols[0] if numeric_cols else None

                        if imp_col is not None:
                            for _, row in df_perm.iterrows():
                                var_name = str(row[name_col])
                                importance_val = row[imp_col]
                                if isinstance(importance_val, (np.integer, np.floating)):
                                    importance_val = importance_val.item()
                                elif pd.isna(importance_val):
                                    importance_val = 0.0
                                feature_importance[var_name] = float(importance_val)
                except Exception as e:
                    print(f"Warning: Could not parse permutation importance CSV: {e}")
        
        # Normalize feature importance to top-10 with weights summing to 1.0
        try:
            cleaned_items = []
            for k, v in feature_importance.items():
                try:
                    val = float(v)
                    if val < 0 or val != val:
                        continue
                    cleaned_items.append((k, val))
                except Exception:
                    continue

            if cleaned_items:
                cleaned_items.sort(key=lambda kv: kv[1], reverse=True)
                top10 = cleaned_items[:10]
                total = sum(val for _, val in top10)
                if total > 0:
                    feature_importance = {name: (val / total) for name, val in top10}
                else:
                    equal_w = 1.0 / len(top10)
                    feature_importance = {name: equal_w for name, _ in top10}
            else:
                feature_importance = {}
        except Exception:
            # If normalization fails, keep as-is
            feature_importance = feature_importance or {}

        # Generate brief-2 text (normalized top-10)
        ordered_feats = sorted(feature_importance, key=feature_importance.get, reverse=True)
        lines_list = [f"{feat}: {feature_importance[feat]:.4f}" for feat in ordered_feats[:10]]
        brief2_text = (
            f"The below are found to be major features and their importance scores to predict the target feature {target_feature} from data analysis tool:\n\n"
            + ",\n".join(lines_list)
        )

        # Get output directory (already defined above)
        out_file = out_dir / 'runner_brief2.json'
        
        # Save brief-2 JSON
        brief2_data = {
            "brief_2_text": brief2_text,
            "target_feature": target_feature,
            "feature_importance": feature_importance,
            "model_performance": model_performance,
            "excluded_features": excluded_features,
            "all_training_features": all_training_features,
            "task_type": detected_task,
            "run_id": automl_summary.get("run_id", ""),
            "timestamp": automl_summary.get("timestamp", "")
        }
        
        with open(out_file, 'w') as f:
            json.dump(brief2_data, f, indent=2)

        # Check plots and results directories
        plots_dir = out_dir / 'plots'
        plots_dir.mkdir(parents=True, exist_ok=True)
        existing_plots = []
        try:
            existing_plots = [p.name for p in plots_dir.glob('*') if p.is_file()]
        except Exception:
            existing_plots = []

        results_dir = out_dir / 'results'
        results_dir.mkdir(parents=True, exist_ok=True)
        model_perf_csv = results_dir / 'model_performance.csv'
        leaderboard_csv = results_dir / 'model_leaderboard.csv'

        # Stable stdout schema for graph consumption
        run_info = {
            "status": "success",
            "run_id": automl_summary.get("run_id", ""),
            "output_dir": str(out_dir),
            "task_type": detected_task,
            "data_path": data_path,
            "target_feature": target_feature,
            "excluded_features": excluded_features,
            "all_training_features": all_training_features,
            "brief_2_path": str(out_file),
            "results_dir": str(results_dir),
            "plots_dir": str(plots_dir),
            "csv_paths": [str(p) for p in [model_perf_csv, leaderboard_csv] if p.exists()],
            "plots": existing_plots,
            "best_model": model_performance.get("best_model"),
            "best_algorithm": model_performance.get("algorithm"),
            "top_features": ordered_feats,
            "explainability_warnings": automl_summary.get("explainability", {}).get("warnings", []) if isinstance(automl_summary.get("explainability"), dict) else [],
            "num_models_trained": automl_summary.get("models_trained", 0),
            "eda_overview": eda_overview,
            "automl_results": automl_summary,
            "feature_importance": feature_importance,
            "model_performance": model_performance,
            "brief2_text": brief2_text
        }

        return run_info

    except Exception as e:
        return {
            "status": "error",
            "message": str(e),
            "error_type": "unexpected_error"
        }


def main():
    parser = argparse.ArgumentParser(description="Compact AutoML runner producing Brief-2 outputs")
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--target_feature", required=True)
    parser.add_argument("--exclude_features", default="[]", help="JSON list of feature names to exclude")
    parser.add_argument("--task_type", default="auto", choices=["auto", "classification", "regression"])
    parser.add_argument("--output_dir", default=None, help="Override AutoML output directory")
    parser.add_argument("--max_models", type=int, default=None, help="Limit number of models for H2O AutoML")
    parser.add_argument("--max_runtime_secs", type=int, default=None, help="Time budget for H2O AutoML")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--log_level", default="INFO", choices=["DEBUG","INFO","WARNING","ERROR"], help="Logging level")
    parser.add_argument("--mlflow", action="store_true", help="Enable MLflow tracking")
    args = parser.parse_args()

    # Parse excluded features
    try:
        excluded_features = json.loads(args.exclude_features) if args.exclude_features else []
    except json.JSONDecodeError:
        excluded_features = []

    # Call the programmatic interface
    result = run_automl_analysis(
        data_path=args.data_path,
        target_feature=args.target_feature,
        excluded_features=excluded_features,
        task_type=args.task_type,
        output_dir=args.output_dir,
        max_models=args.max_models,
        max_runtime_secs=args.max_runtime_secs,
        seed=args.seed,
        log_level=args.log_level,
        mlflow=args.mlflow
    )

    # Print result as JSON for command-line usage
    print(json.dumps(result, indent=2))
    
    # Exit with appropriate code
    if result.get("status") == "error":
        sys.exit(1)
    else:
        sys.exit(0)


if __name__ == "__main__":
    main()

