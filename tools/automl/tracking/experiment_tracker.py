#!/usr/bin/env python3
"""
Experiment Tracker

- Tracks run metadata, configuration, and execution details
- Manages run history and experiment lineage
- Provides experiment comparison and analysis
"""

import logging
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional
import uuid

logger = logging.getLogger(__name__)

class ExperimentTracker:
    """Tracks AutoML experiment metadata and execution details"""
    
    def __init__(self, config):
        self.config = config
        self.current_run_id = None
        self.run_start_time = None
        self.run_metadata = {}
        self.execution_log = []
        
    def start_experiment(self, run_name: str = None, tags: List[str] = None) -> str:
        """Start a new experiment run"""
        try:
            self.current_run_id = str(uuid.uuid4())
            self.run_start_time = time.time()
            
            # Initialize run metadata
            self.run_metadata = {
                'run_id': self.current_run_id,
                'run_name': run_name or f"automl_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                'start_time': datetime.now().isoformat(),
                'config': self.config.__dict__ if hasattr(self.config, '__dict__') else str(self.config),
                'tags': tags or [],
                'status': 'running',
                'execution_steps': []
            }
            
            logger.info(f"🚀 Started experiment: {self.run_metadata['run_name']} (ID: {self.current_run_id})")
            return self.current_run_id
            
        except Exception as e:
            logger.error(f"Failed to start experiment: {e}")
            return ""
    
    def log_step(self, step_name: str, status: str = "completed", details: Dict[str, Any] = None, duration: float = None):
        """Log execution step details"""
        try:
            if not self.current_run_id:
                logger.warning("No active experiment to log step")
                return
            
            step_log = {
                'step': step_name,
                'status': status,
                'timestamp': datetime.now().isoformat(),
                'details': details or {},
                'duration': duration
            }
            
            self.run_metadata['execution_steps'].append(step_log)
            self.execution_log.append(step_log)
            
            logger.info(f"📝 Logged step: {step_name} - {status}")
            
        except Exception as e:
            logger.error(f"Failed to log step: {e}")
    
    def log_metric(self, metric_name: str, value: Any, step: str = None):
        """Log a metric value"""
        try:
            if not self.current_run_id:
                return
            
            if 'metrics' not in self.run_metadata:
                self.run_metadata['metrics'] = {}
            
            if step:
                if step not in self.run_metadata['metrics']:
                    self.run_metadata['metrics'][step] = {}
                self.run_metadata['metrics'][step][metric_name] = value
            else:
                self.run_metadata['metrics'][metric_name] = value
                
        except Exception as e:
            logger.error(f"Failed to log metric: {e}")
    
    def log_model_info(self, model_id: str, algorithm: str, performance: Dict[str, Any]):
        """Log model information and performance"""
        try:
            if not self.current_run_id:
                return
            
            if 'models' not in self.run_metadata:
                self.run_metadata['models'] = {}
            
            self.run_metadata['models'][model_id] = {
                'algorithm': algorithm,
                'performance': performance,
                'logged_at': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Failed to log model info: {e}")
    
    def complete_experiment(self, final_status: str = "completed", summary: Dict[str, Any] = None):
        """Mark experiment as completed"""
        try:
            if not self.current_run_id:
                return
            
            self.run_metadata['status'] = final_status
            self.run_metadata['end_time'] = datetime.now().isoformat()
            self.run_metadata['total_duration'] = time.time() - self.run_start_time
            
            if summary:
                self.run_metadata['summary'] = summary
            
            logger.info(f"✅ Completed experiment: {self.run_metadata['run_name']} - {final_status}")
            
        except Exception as e:
            logger.error(f"Failed to complete experiment: {e}")
    
    def save_experiment(self, output_dir: str) -> str:
        """Save experiment metadata to file"""
        try:
            if not self.current_run_id:
                return ""
            
            output_path = Path(output_dir) / "experiment_tracking.json"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_path, 'w') as f:
                json.dump(self.run_metadata, f, indent=2, default=str)
            
            logger.info(f"✅ Experiment metadata saved to: {output_path}")
            return str(output_path)
            
        except Exception as e:
            logger.error(f"Failed to save experiment: {e}")
            return ""
    
    def load_experiment(self, file_path: str) -> Dict[str, Any]:
        """Load experiment metadata from file"""
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            
            self.run_metadata = data
            self.current_run_id = data.get('run_id')
            
            logger.info(f"✅ Experiment loaded from: {file_path}")
            return data
            
        except Exception as e:
            logger.error(f"Failed to load experiment: {e}")
            return {}
    
    def get_experiment_summary(self) -> Dict[str, Any]:
        """Get current experiment summary"""
        if not self.current_run_id:
            return {}
        
        return {
            'run_id': self.current_run_id,
            'run_name': self.run_metadata.get('run_name', 'Unknown'),
            'status': self.run_metadata.get('status', 'unknown'),
            'start_time': self.run_metadata.get('start_time', 'Unknown'),
            'duration': self.run_metadata.get('total_duration', 0),
            'steps_completed': len([s for s in self.run_metadata.get('execution_steps', []) if s.get('status') == 'completed']),
            'total_steps': len(self.run_metadata.get('execution_steps', [])),
            'metrics_count': len(self.run_metadata.get('metrics', {})),
            'models_count': len(self.run_metadata.get('models', {}))
        }
    
    def get_execution_log(self) -> List[Dict[str, Any]]:
        """Get execution log"""
        return self.execution_log.copy()
    
    def reset_experiment(self):
        """Reset current experiment state"""
        self.current_run_id = None
        self.run_start_time = None
        self.run_metadata = {}
        self.execution_log = []
        logger.info("🔄 Experiment tracker reset") 