#!/usr/bin/env python3
"""
ChromaDB Server Manager

Manages ChromaDB server lifecycle for RAG operations.
Provides a single writer, multiple readers pattern to avoid concurrency issues.
"""

import subprocess
import time
import requests
import logging
from pathlib import Path
from typing import Optional
import os
import signal
import atexit

class ChromaDBServer:
    """Manages ChromaDB server process lifecycle"""
    
    def __init__(self, data_dir: str, port: int = 8000, host: str = "0.0.0.0"):
        self.data_dir = Path(data_dir)
        self.port = port
        self.host = host
        self.process: Optional[subprocess.Popen] = None
        self.logger = logging.getLogger(__name__)
        self._is_running = False
        
        # Ensure data directory exists
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # Register cleanup on exit
        atexit.register(self.stop)
    
    def start(self) -> bool:
        """Start ChromaDB server in background"""
        if self._is_running:
            self.logger.info("ChromaDB server already running")
            return True
            
        try:
            # Check if chroma command is available
            try:
                subprocess.run(["chroma", "--version"], capture_output=True, check=True)
            except (subprocess.CalledProcessError, FileNotFoundError):
                self.logger.error("ChromaDB not installed. Install with: pip install chromadb")
                return False
            
            cmd = [
                "chroma", "run", 
                "--path", str(self.data_dir),
                "--port", str(self.port),
                "--host", self.host,
                "--log-level", "INFO"
            ]
            
            self.logger.info(f"Starting ChromaDB server: {' '.join(cmd)}")
            self.process = subprocess.Popen(
                cmd, 
                stdout=subprocess.PIPE, 
                stderr=subprocess.PIPE,
                preexec_fn=os.setsid if os.name != 'nt' else None
            )
            
            # Wait for server to start
            max_wait = 30  # 30 seconds max wait
            for i in range(max_wait):
                if self.is_healthy():
                    self._is_running = True
                    self.logger.info(f"ChromaDB server started successfully on {self.host}:{self.port}")
                    return True
                time.sleep(1)
            
            # If we get here, server didn't start properly
            self.logger.error("ChromaDB server failed to start within timeout")
            self.stop()
            return False
            
        except Exception as e:
            self.logger.error(f"Failed to start ChromaDB server: {e}")
            return False
    
    def is_healthy(self) -> bool:
        """Check if server is responding"""
        try:
            response = requests.get(
                f"http://{self.host}:{self.port}/api/v1/heartbeat", 
                timeout=5
            )
            return response.status_code == 200
        except Exception:
            return False
    
    def stop(self):
        """Stop the ChromaDB server"""
        if self.process and self._is_running:
            try:
                self.logger.info("Stopping ChromaDB server...")
                
                # Try graceful termination first
                if os.name != 'nt':
                    os.killpg(os.getpgid(self.process.pid), signal.SIGTERM)
                else:
                    self.process.terminate()
                
                # Wait for graceful shutdown
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    # Force kill if graceful shutdown fails
                    self.logger.warning("Graceful shutdown failed, force killing server")
                    if os.name != 'nt':
                        os.killpg(os.getpgid(self.process.pid), signal.SIGKILL)
                    else:
                        self.process.kill()
                    self.process.wait()
                
                self._is_running = False
                self.logger.info("ChromaDB server stopped")
                
            except Exception as e:
                self.logger.error(f"Error stopping ChromaDB server: {e}")
            finally:
                self.process = None
    
    def get_status(self) -> dict:
        """Get server status information"""
        return {
            "is_running": self._is_running,
            "is_healthy": self.is_healthy() if self._is_running else False,
            "port": self.port,
            "host": self.host,
            "data_dir": str(self.data_dir),
            "pid": self.process.pid if self.process else None
        }
