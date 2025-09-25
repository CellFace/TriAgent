#!/usr/bin/env python3
"""
Model Artifact Manager

- Saves/loads H2O models and artifacts
- Manages model metadata and performance history
- Provides model versioning and lineage tracking
"""

import logging
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
import h2o

logger = logging.getLogger(__name__)

class ModelArtifactManager:
    """Manages H2O model artifacts and metadata"""
    
    def __init__(self, config):
        self.config = config
        self.saved_models = {}
        self.model_metadata = {}
        
    def save_model(self, model, model_name: str = None, output_dir: str = None, 
                   include_metadata: bool = True) -> Dict[str, Any]:
        """Save H2O model with metadata"""
        try:
            if output_dir is None:
                output_dir = self.config.output_dir
            
            model_id = getattr(model, 'model_id', str(model))
            model_name = model_name or model_id
            
            # Create model directory
            model_dir = Path(output_dir) / "models" / model_name
            model_dir.mkdir(parents=True, exist_ok=True)
            
            # Save H2O model using proper H2O save method
            try:
                import h2o
                model_path = model_dir / f"{model_name}.h2o"
                
                # Use H2O's save_model method
                if hasattr(model, 'save_model'):
                    model.save_model(str(model_path))
                    logger.info(f"✅ H2O model saved using save_model: {model_path}")
                else:
                    # Fallback to h2o.save_model
                    h2o.save_model(model, str(model_path))
                    logger.info(f"✅ H2O model saved using h2o.save_model: {model_path}")
                
            except Exception as e:
                logger.error(f"Failed to save H2O model: {e}")
                return {'error': f'Failed to save H2O model: {str(e)}'}
            
            # Save model metadata
            metadata = {
                'model_id': model_id,
                'model_name': model_name,
                'algorithm': getattr(model, 'algo', 'Unknown'),
                'saved_at': datetime.now().isoformat(),
                'model_path': str(model_path),
                'model_size_mb': self._get_model_size(model_path),
                'parameters': getattr(model, 'params', {}),
                'training_info': self._extract_training_info(model)
            }
            
            if include_metadata:
                metadata_path = model_dir / "metadata.json"
                with open(metadata_path, 'w') as f:
                    json.dump(metadata, f, indent=2, default=str)
            
            # Track saved model
            self.saved_models[model_name] = {
                'path': str(model_path),
                'metadata': metadata,
                'saved_at': datetime.now().isoformat()
            }

            # Optional: create a symlink under weights/ to the model directory for quick access
            try:
                weights_dir = Path(output_dir) / 'weights'
                weights_dir.mkdir(parents=True, exist_ok=True)
                link_path = weights_dir / model_name
                if link_path.exists() or link_path.is_symlink():
                    try:
                        link_path.unlink()
                    except Exception:
                        pass
                # Symlink the model directory (not the file) for discoverability
                target_dir = model_dir
                try:
                    link_path.symlink_to(target_dir)
                except Exception:
                    # Fallback: copy the .h2o file name as a text pointer
                    with open(link_path.with_suffix('.txt'), 'w') as f:
                        f.write(str(model_path))
            except Exception as e:
                logger.debug(f"Weights symlink skipped: {e}")
            
            logger.info(f"✅ Model saved: {model_name} -> {model_path}")
            return {
                'model_name': model_name,
                'model_path': str(model_path),
                'metadata_path': str(metadata_path) if include_metadata else None,
                'metadata': metadata
            }
            
        except Exception as e:
            logger.error(f"Failed to save model: {e}")
            return {'error': str(e)}
    
    def save_model_performance(self, model, test_frame, output_dir: str = None) -> str:
        """Save model performance metrics and artifacts"""
        try:
            if output_dir is None:
                output_dir = self.config.output_dir
            
            model_id = getattr(model, 'model_id', str(model))
            model_name = model_id.replace('_', '-')  # Safe filename
            
            # Create performance directory
            perf_dir = Path(output_dir) / "model_performance" / model_name
            perf_dir.mkdir(parents=True, exist_ok=True)
            
            # Get performance metrics
            perf = model.model_performance(test_frame)
            
            # Save performance summary
            perf_summary = {
                'model_id': model_id,
                'algorithm': getattr(model, 'algo', 'Unknown'),
                'evaluated_at': datetime.now().isoformat(),
                'test_samples': test_frame.shape[0],
                'metrics': self._extract_performance_metrics(perf)
            }
            
            perf_path = perf_dir / "performance_summary.json"
            with open(perf_path, 'w') as f:
                json.dump(perf_summary, f, indent=2, default=str)
            
            logger.info(f"✅ Model performance saved: {perf_path}")
            return str(perf_path)
            
        except Exception as e:
            logger.error(f"Failed to save model performance: {e}")
            return ""
    
    def save_all_models(self, models: Dict[str, Any], output_dir: str = None) -> Dict[str, Any]:
        """Save all models from a dictionary or AutoML object"""
        try:
            if output_dir is None:
                output_dir = self.config.output_dir
            
            results = {}
            saved_count = 0
            
            # Handle different model input types
            if hasattr(models, 'leaderboard'):
                # AutoML object - extract actual H2O models
                leaderboard = models.leaderboard
                for i, row in leaderboard.iterrows():
                    try:
                        model_id = row['model_id']
                        # Get the actual H2O model object
                        model = None
                        
                        # For this H2O version, only the leader (rank 1) is easily accessible
                        if i == 0 and hasattr(models, 'leader'):
                            model = models.leader
                            logger.info(f"✅ Extracted leader model: {model_id}")
                        else:
                            logger.warning(f"⚠️ Model {model_id} (rank {i+1}) not accessible in this H2O version")
                        
                        if model and hasattr(model, 'model_id'):
                            result = self.save_model(model, model_id, output_dir)
                            # Check if the save was successful (no error key means success)
                            if isinstance(result, dict) and 'error' not in result:
                                saved_count += 1
                                results[model_id] = result
                                logger.info(f"✅ Model saved: {model_id}")
                            else:
                                results[model_id] = result
                                logger.warning(f"⚠️ Failed to save model {model_id}: {result.get('error', 'Unknown error')}")
                        else:
                            logger.warning(f"Could not retrieve H2O model for {model_id}")
                            results[model_id] = {'error': 'Model object not accessible in this H2O version'}
                    except Exception as e:
                        logger.error(f"Failed to process model {model_id}: {e}")
                        results[model_id] = {'error': str(e)}
            
            elif isinstance(models, dict):
                # Dictionary of models - extract actual H2O model objects
                for model_id, model_info in models.items():
                    try:
                        if isinstance(model_info, dict) and 'model' in model_info:
                            model = model_info['model']
                            if model and hasattr(model, 'model_id'):
                                result = self.save_model(model, model_id, output_dir)
                                # Check if the save was successful (no error key means success)
                                if isinstance(result, dict) and 'error' not in result:
                                    saved_count += 1
                                    results[model_id] = result
                                    logger.info(f"✅ Model saved: {model_id}")
                                else:
                                    results[model_id] = result
                                    logger.warning(f"⚠️ Failed to save model {model_id}: {result.get('error', 'Unknown error')}")
                            else:
                                logger.warning(f"Model {model_id} has no valid H2O model object")
                                results[model_id] = {'error': 'No valid H2O model object'}
                        else:
                            logger.warning(f"Model {model_id} has invalid structure")
                            results[model_id] = {'error': 'Invalid model structure'}
                    except Exception as e:
                        logger.error(f"Failed to process model {model_id}: {e}")
                        results[model_id] = {'error': str(e)}
            
            elif isinstance(models, list):
                # List of models
                for model in models:
                    try:
                        if hasattr(model, 'model_id'):
                            model_id = model.model_id
                            result = self.save_model(model, model_id, output_dir)
                            # Check if the save was successful (no error key means success)
                            if isinstance(result, dict) and 'error' not in result:
                                saved_count += 1
                                results[model_id] = result
                                logger.info(f"✅ Model saved: {model_id}")
                            else:
                                results[model_id] = result
                                logger.warning(f"⚠️ Failed to save model {model_id}: {result.get('error', 'Unknown error')}")
                        else:
                            logger.warning(f"Model has no model_id attribute")
                            results[f"unknown_{len(results)}"] = {'error': 'No model_id attribute'}
                    except Exception as e:
                        logger.error(f"Failed to process model: {e}")
                        results[f"unknown_{len(results)}"] = {'error': str(e)}
            
            else:
                logger.warning(f"Unsupported models type: {type(models)}")
                results['error'] = f'Unsupported models type: {type(models)}'
            
            logger.info(f"✅ Batch model save completed: {saved_count} models")
            return {
                'saved_models': saved_count,
                'total_models': len(results),
                'results': results
            }
            
        except Exception as e:
            logger.error(f"Failed to save all models: {e}")
            return {
                'saved_models': 0,
                'total_models': 0,
                'results': {'error': str(e)}
            }
    
    def load_model(self, model_path: str) -> Union[h2o.model.ModelBase, None]:
        """Load H2O model from path"""
        try:
            if not Path(model_path).exists():
                logger.error(f"Model file not found: {model_path}")
                return None
            
            model = h2o.load_model(model_path)
            logger.info(f"✅ Model loaded: {model_path}")
            return model
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return None
    
    def load_model_metadata(self, metadata_path: str) -> Dict[str, Any]:
        """Load model metadata from file"""
        try:
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            
            logger.info(f"✅ Model metadata loaded: {metadata_path}")
            return metadata
            
        except Exception as e:
            logger.error(f"Failed to load model metadata: {e}")
            return {}
    
    def get_saved_models(self) -> Dict[str, Any]:
        """Get information about all saved models"""
        return self.saved_models.copy()
    
    def cleanup_old_models(self, output_dir: str, keep_recent: int = 5) -> List[str]:
        """Clean up old model artifacts, keeping only recent ones"""
        try:
            models_dir = Path(output_dir) / "models"
            if not models_dir.exists():
                return []
            
            # Get all model directories sorted by modification time
            model_dirs = []
            for model_dir in models_dir.iterdir():
                if model_dir.is_dir():
                    mtime = model_dir.stat().st_mtime
                    model_dirs.append((model_dir, mtime))
            
            # Sort by modification time (newest first)
            model_dirs.sort(key=lambda x: x[1], reverse=True)
            
            # Keep only recent models
            to_remove = []
            for model_dir, _ in model_dirs[keep_recent:]:
                try:
                    shutil.rmtree(model_dir)
                    to_remove.append(str(model_dir))
                    logger.info(f"🗑️ Removed old model: {model_dir}")
                except Exception as e:
                    logger.warning(f"Failed to remove {model_dir}: {e}")
            
            return to_remove
            
        except Exception as e:
            logger.error(f"Model cleanup failed: {e}")
            return []
    
    def _get_model_size(self, model_path: Path) -> float:
        """Get model file size in MB"""
        try:
            size_bytes = model_path.stat().st_size
            return round(size_bytes / (1024 * 1024), 2)
        except Exception:
            return 0.0
    
    def _extract_training_info(self, model) -> Dict[str, Any]:
        """Extract training information from H2O model"""
        try:
            info = {}
            
            # Get training time if available
            if hasattr(model, 'params') and 'training_time' in model.params:
                info['training_time'] = model.params['training_time']
            
            # Get scoring history if available
            if hasattr(model, 'scoring_history'):
                try:
                    history = model.scoring_history()
                    if history is not None:
                        info['scoring_history_length'] = len(history)
                except Exception:
                    pass
            
            return info
            
        except Exception:
            return {}
    
    def _extract_performance_metrics(self, perf) -> Dict[str, Any]:
        """Extract performance metrics from H2O performance object"""
        try:
            metrics = {}
            
            # Common metrics to extract
            metric_names = ['auc', 'rmse', 'mae', 'r2', 'accuracy', 'precision', 'recall', 'f1']
            
            for metric in metric_names:
                try:
                    if hasattr(perf, metric):
                        method = getattr(perf, metric)
                        if callable(method):
                            value = method()
                        else:
                            value = method
                        
                        if value is not None:
                            metrics[metric] = float(value)
                except Exception:
                    continue
            
            return metrics
            
        except Exception:
            return {} 