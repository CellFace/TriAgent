#!/usr/bin/env python3
"""
Enhanced AutoML Configuration Module

This module contains all configuration parameters, default values, and directory management
functionality for the enhanced AutoML pipeline.
"""

import os
import sys
import logging
import json
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime
import uuid

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EnhancedAutoMLConfig:
    """Enhanced configuration for comprehensive AutoML execution with scaling options and UUID-based run identification"""
    
    def __init__(self, **kwargs):
        # Handle output directory configuration
        if 'output_dir' in kwargs:
            # Custom output directory specified - use it directly
            self.output_dir = kwargs['output_dir']
            self.base_output_dir = str(Path(self.output_dir).parent)
            self.run_id = str(uuid.uuid4())
            self.run_timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            logger.info(f"📁 Using custom output directory: {self.output_dir}")
        else:
            # Use base directory with UUID-based run identification
            # Use relative path from framework root
            framework_root = Path(__file__).parent.parent.parent
            self.base_output_dir = kwargs.get('base_output_dir', str(framework_root / "data" / "automl"))
            
            # Generate unique run identifier
            self.run_id = str(uuid.uuid4())
            self.run_timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            
            # Create run-specific output directory
            self.output_dir = self._create_run_output_directory()
        
        # Time and model limits
        self.time_budget_secs = kwargs.get('time_budget_secs', 1200)
        self.max_models = kwargs.get('max_models', 20)
        self.nfolds = kwargs.get('nfolds', 5)
        self.seed = kwargs.get('seed', 42)
        
        # Cross-validation settings
        self.cv_strategy = kwargs.get('cv_strategy', 'stratified')  # 'stratified', 'random', 'time_series'
        # Reduce memory pressure per H2O best practices when stability issues occur
        self.keep_cv_predictions = kwargs.get('keep_cv_predictions', False)
        self.keep_cv_models = kwargs.get('keep_cv_models', False)
        self.keep_cv_fold_assignment = kwargs.get('keep_cv_fold_assignment', False)
        
        # Data splitting
        self.train_size = kwargs.get('train_size', 0.7)
        self.val_size = kwargs.get('val_size', 0.15)
        self.test_size = kwargs.get('test_size', 0.15)
        
        # Hyperparameter search
        self.enable_hyperparameter_search = kwargs.get('enable_hyperparameter_search', True)
        self.hp_search_iterations = kwargs.get('hp_search_iterations', 50)
        
        # Advanced AutoML settings
        self.exclude_algos = kwargs.get('exclude_algos', [])  # Algorithms to exclude
        self.include_algos = kwargs.get('include_algos', [])  # Specific algorithms to include
        self.balance_classes = kwargs.get('balance_classes', False)
        self.class_sampling_factors = kwargs.get('class_sampling_factors', None)
        self.max_after_balance_size = kwargs.get('max_after_balance_size', 5.0)
        
        # H2O cluster settings
        self.max_mem_size = kwargs.get('max_mem_size', '4G')
        self.nthreads = kwargs.get('nthreads', -1)
        self.port = kwargs.get('port', 54321)
        
        # Scaling options
        self.scale_mode = kwargs.get('scale_mode', 'standard')  # 'standard', 'fast', 'comprehensive', 'enterprise'
        self._apply_scale_mode()
        
        # Output settings
        self.save_all_models = kwargs.get('save_all_models', True)
        self.generate_plots = kwargs.get('generate_plots', True)
        self.save_training_logs = kwargs.get('save_training_logs', True)
        self.save_model_artifacts = kwargs.get('save_model_artifacts', True)

        # MLflow tracking settings (optional; adds extra logging without changing existing artifacts)
        self.mlflow_enabled = kwargs.get('mlflow_enabled', True)
        try:
            default_mlruns = Path(self.base_output_dir) / 'mlruns'
            default_tracking_uri = f"file:{default_mlruns}"
        except Exception:
            default_tracking_uri = None
        self.mlflow_tracking_uri = kwargs.get('mlflow_tracking_uri', default_tracking_uri)
        self.mlflow_experiment_name = kwargs.get('mlflow_experiment_name', 'TriAgent-AutoML')
        self.mlflow_run_name = kwargs.get('mlflow_run_name', None)
        
        # Log configuration details
        logger.info(f"🚀 AutoML Run Configuration:")
        logger.info(f"  Run ID: {self.run_id}")
        logger.info(f"  Run Timestamp: {self.run_timestamp}")
        logger.info(f"  Base Output Directory: {self.base_output_dir}")
        logger.info(f"  Run Output Directory: {self.output_dir}")
        logger.info(f"  Scale Mode: {self.scale_mode}")
        logger.info(f"  Time Budget: {self.time_budget_secs}s")
        logger.info(f"  Max Models: {self.max_models}")
    
    def _create_run_output_directory(self) -> str:
        """Create run-specific output directory with UUID and timestamp"""
        try:
            # Ensure base directory exists
            base_path = Path(self.base_output_dir)
            if not base_path.exists():
                logger.info(f"📁 Creating base AutoML directory: {base_path}")
                base_path.mkdir(parents=True, exist_ok=True)
            
            # Create run-specific directory
            run_dir_name = f"automl_run_{self.run_id}_{self.run_timestamp}"
            run_path = base_path / run_dir_name
            
            if not run_path.exists():
                logger.info(f"📁 Creating run-specific directory: {run_path}")
                run_path.mkdir(parents=True, exist_ok=True)
                
                # Create standard subdirectories for organization
                subdirs = [
                    "models", "plots", "logs", "results", "artifacts", 
                    "weights", "explanations", "feature_importance",
                    "individual_model_metrics", "h2o_native_experiment"
                ]
                
                for subdir in subdirs:
                    (run_path / subdir).mkdir(exist_ok=True)
                
                logger.info(f"📁 Created {len(subdirs)} subdirectories for organization")
            
            # Create run info file
            run_info_path = run_path / "run_info.json"
            run_info = {
                'run_id': self.run_id,
                'run_timestamp': self.run_timestamp,
                'created_at': datetime.now().isoformat(),
                'base_directory': str(self.base_output_dir),
                'run_directory': str(run_path)
            }
            
            with open(run_info_path, 'w') as f:
                json.dump(run_info, f, indent=2)
            
            logger.info(f"✅ Run directory created successfully: {run_path}")
            
            # Update the runs summary file
            self._update_runs_summary(base_path)
            
            return str(run_path)
            
        except Exception as e:
            logger.error(f"❌ Failed to create run output directory: {e}")
            # Fallback to current directory with run ID
            fallback_dir = f"automl_run_{self.run_id}_{self.run_timestamp}"
            logger.warning(f"⚠️ Using fallback directory: {fallback_dir}")
            return fallback_dir
    
    def _update_runs_summary(self, base_path: Path):
        """Update the runs summary file in the base directory"""
        try:
            summary_path = base_path / "runs_summary.json"
            
            # Read existing summary or create new one
            if summary_path.exists():
                try:
                    with open(summary_path, 'r') as f:
                        runs_summary = json.load(f)
                except Exception as e:
                    logger.warning(f"Could not read existing runs summary: {e}")
                    runs_summary = {'runs': [], 'total_runs': 0, 'last_updated': ''}
            else:
                runs_summary = {'runs': [], 'total_runs': 0, 'last_updated': ''}
            
            # Add current run to summary
            current_run_info = {
                'run_id': self.run_id,
                'run_timestamp': self.run_timestamp,
                'created_at': datetime.now().isoformat(),
                'run_directory': f"automl_run_{self.run_id}_{self.run_timestamp}",
                'status': 'running'
            }
            
            # Check if run already exists (shouldn't happen with UUID, but safety check)
            existing_run = None
            for i, run in enumerate(runs_summary['runs']):
                if run['run_id'] == self.run_id:
                    existing_run = i
                    break
            
            if existing_run is not None:
                # Update existing run
                runs_summary['runs'][existing_run] = current_run_info
            else:
                # Add new run
                runs_summary['runs'].append(current_run_info)
            
            # Update summary metadata
            runs_summary['total_runs'] = len(runs_summary['runs'])
            runs_summary['last_updated'] = datetime.now().isoformat()
            
            # Write updated summary
            with open(summary_path, 'w') as f:
                json.dump(runs_summary, f, indent=2)
            
            logger.debug(f"📋 Runs summary updated: {summary_path}")
            
        except Exception as e:
            logger.warning(f"Could not update runs summary: {e}")
    
    def _update_run_status(self, status: str, results: Dict = None):
        """Update the status of the current run"""
        try:
            base_path = Path(self.base_output_dir)
            summary_path = base_path / "runs_summary.json"
            
            if summary_path.exists():
                try:
                    with open(summary_path, 'r') as f:
                        runs_summary = json.load(f)
                    
                    # Find and update current run
                    for run in runs_summary['runs']:
                        if run['run_id'] == self.run_id:
                            run['status'] = status
                            run['completed_at'] = datetime.now().isoformat()
                            if results:
                                run['execution_time'] = results.get('execution_time', 0)
                                run['total_models'] = results.get('all_models', {}).get('total_models', 0)
                                run['best_model'] = results.get('best_model', 'Unknown')
                            break
                    
                    # Write updated summary
                    with open(summary_path, 'w') as f:
                        json.dump(runs_summary, f, indent=2)
                    
                    logger.debug(f"📋 Run status updated to: {status}")
                    
                except Exception as e:
                    logger.warning(f"Could not update run status: {e}")
            
        except Exception as e:
            logger.warning(f"Could not update run status: {e}")
    
    def _apply_scale_mode(self):
        """Apply scaling mode to configuration"""
        if self.scale_mode == 'ultra_fast':
            # Ultra-fast mode: Skip hyperparameter search, minimal training
            self.time_budget_secs = min(self.time_budget_secs, 120)
            self.max_models = min(self.max_models, 3)
            self.hp_search_iterations = 0  # Skip hyperparameter search entirely
            self.nfolds = 2
            self.enable_hyperparameter_search = False  # Disable HP search
            logger.info("🚀 Ultra-fast mode: Skipping hyperparameter search for maximum speed")
            
        elif self.scale_mode == 'fast':
            # Fast mode: Quick training with fewer models
            self.time_budget_secs = min(self.time_budget_secs, 300)
            self.max_models = min(self.max_models, 10)
            self.hp_search_iterations = min(self.hp_search_iterations, 20)
            self.nfolds = 3
            
        elif self.scale_mode == 'comprehensive':
            # Comprehensive mode: Balanced approach
            self.time_budget_secs = max(self.time_budget_secs, 1800)
            self.max_models = max(self.max_models, 30)
            self.hp_search_iterations = max(self.hp_search_iterations, 100)
            self.nfolds = 5
            
        elif self.scale_mode == 'enterprise':
            # Enterprise mode: Maximum resources and time
            self.time_budget_secs = max(self.time_budget_secs, 3600)
            self.max_models = max(self.max_models, 50)
            self.hp_search_iterations = max(self.hp_search_iterations, 200)
            self.nfolds = 10
            self.balance_classes = True
            self.save_training_logs = True
            self.save_model_artifacts = True
    
    def get_automl_params(self) -> Dict[str, Any]:
        """Get H2O AutoML parameters based on current configuration"""
        return {
            'max_runtime_secs': self.time_budget_secs,
            'max_models': self.max_models,
            'nfolds': self.nfolds,
            'seed': self.seed,
            'keep_cross_validation_predictions': self.keep_cv_predictions,
            'keep_cross_validation_models': self.keep_cv_models,
            'keep_cross_validation_fold_assignment': self.keep_cv_fold_assignment,
            'balance_classes': self.balance_classes,
            'class_sampling_factors': self.class_sampling_factors,
            'max_after_balance_size': self.max_after_balance_size,
            'exclude_algos': self.exclude_algos if self.exclude_algos else None,
            'include_algos': self.include_algos if self.include_algos else None
        }
    
    def get_h2o_cluster_params(self) -> Dict[str, Any]:
        """Get H2O cluster parameters"""
        return {
            'max_mem_size': self.max_mem_size,
            'nthreads': self.nthreads,
            'port': self.port
        }
    
    def get_data_split_params(self) -> Dict[str, float]:
        """Get data splitting parameters"""
        return {
            'train_size': self.train_size,
            'val_size': self.val_size,
            'test_size': self.test_size
        }
    
    def get_hyperparameter_search_params(self) -> Dict[str, Any]:
        """Get hyperparameter search parameters"""
        return {
            'enable_hyperparameter_search': self.enable_hyperparameter_search,
            'hp_search_iterations': self.hp_search_iterations
        }
    
    def get_output_params(self) -> Dict[str, bool]:
        """Get output configuration parameters"""
        return {
            'save_all_models': self.save_all_models,
            'generate_plots': self.generate_plots,
            'save_training_logs': self.save_training_logs,
            'save_model_artifacts': self.save_model_artifacts
        }
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary for serialization"""
        return {
            'run_id': self.run_id,
            'run_timestamp': self.run_timestamp,
            'output_dir': self.output_dir,
            'base_output_dir': self.base_output_dir,
            'time_budget_secs': self.time_budget_secs,
            'max_models': self.max_models,
            'nfolds': self.nfolds,
            'seed': self.seed,
            'cv_strategy': self.cv_strategy,
            'train_size': self.train_size,
            'val_size': self.val_size,
            'test_size': self.test_size,
            'enable_hyperparameter_search': self.enable_hyperparameter_search,
            'hp_search_iterations': self.hp_search_iterations,
            'scale_mode': self.scale_mode,
            'save_all_models': self.save_all_models,
            'generate_plots': self.generate_plots,
            'save_training_logs': self.save_training_logs,
            'save_model_artifacts': self.save_model_artifacts
        }
    
    def save_config(self, file_path: str = None):
        """Save configuration to file"""
        if file_path is None:
            file_path = Path(self.output_dir) / "config.json"
        
        try:
            config_dict = self.to_dict()
            with open(file_path, 'w') as f:
                json.dump(config_dict, f, indent=2, default=str)
            logger.info(f"📋 Configuration saved to: {file_path}")
        except Exception as e:
            logger.error(f"❌ Failed to save configuration: {e}")
    
    def load_config(self, file_path: str):
        """Load configuration from file"""
        try:
            with open(file_path, 'r') as f:
                config_dict = json.load(f)
            
            # Update configuration attributes
            for key, value in config_dict.items():
                if hasattr(self, key):
                    setattr(self, key, value)
            
            logger.info(f"📋 Configuration loaded from: {file_path}")
        except Exception as e:
            logger.error(f"❌ Failed to load configuration: {e}")
    
    def validate_config(self) -> bool:
        """Validate configuration parameters"""
        errors = []
        
        # Check time budget
        if self.time_budget_secs <= 0:
            errors.append("time_budget_secs must be positive")
        
        # Check model limits
        if self.max_models <= 0:
            errors.append("max_models must be positive")
        
        # Check fold count
        if self.nfolds < 2:
            errors.append("nfolds must be at least 2")
        
        # Check data split proportions
        total_split = self.train_size + self.val_size + self.test_size
        if abs(total_split - 1.0) > 0.01:
            errors.append(f"Data split proportions must sum to 1.0, got {total_split}")
        
        # Check hyperparameter search
        if self.enable_hyperparameter_search and self.hp_search_iterations <= 0:
            errors.append("hp_search_iterations must be positive when hyperparameter search is enabled")
        
        if errors:
            for error in errors:
                logger.error(f"❌ Configuration validation error: {error}")
            return False
        
        logger.info("✅ Configuration validation passed")
        return True 