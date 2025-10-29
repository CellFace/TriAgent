"""
Path utilities for TriAgent Framework
Provides portable path management for cross-platform compatibility
"""

import os
from pathlib import Path
from typing import Optional


class ProjectPaths:
    """Manages project paths in a portable way"""
    
    def __init__(self):
        self._project_root = None
        self._framework_root = None
    
    @property
    def project_root(self) -> Path:
        """Get the project root directory (TriAgent folder)"""
        if self._project_root is None:
            self._project_root = self._find_project_root()
        return self._project_root
    
    @property
    def framework_root(self) -> Path:
        """Get the framework root directory (triagent_framework folder)"""
        if self._framework_root is None:
            # Check if we're already in the triagent_framework directory
            current_dir = Path.cwd()
            if "triagent_framework" in str(current_dir):
                # We're in the triagent_framework directory, but need to find the actual framework root
                # Look for the parent directory that contains both 'framework' and 'triagent_framework'
                search_dir = current_dir
                while search_dir != search_dir.parent:  # Stop at root
                    if (search_dir.parent / "framework").exists() and (search_dir.parent / "framework" / "triagent_framework").exists():
                        self._framework_root = search_dir.parent / "framework" / "triagent_framework"
                        break
                    search_dir = search_dir.parent
                else:
                    # Fallback: assume current directory is framework root
                    self._framework_root = current_dir
            else:
                # Go to the framework/triagent_framework directory
                self._framework_root = self.project_root / "framework" / "triagent_framework"
        return self._framework_root
    
    def _find_project_root(self) -> Path:
        """Find the project root by looking for .env file or going up from current directory"""
        current_dir = Path.cwd()
        
        # Try to find the project root by looking for .env file
        search_dir = current_dir
        while search_dir != search_dir.parent:  # Stop at root
            if (search_dir / '.env').exists():
                return search_dir
            search_dir = search_dir.parent
        
        # Fallback: assume we're in the framework directory and go up
        if "triagent_framework" in str(current_dir):
            # We're in the framework, go up to project root
            return current_dir.parent.parent
        elif "framework" in str(current_dir):
            # We're in the framework directory, go up to project root
            return current_dir.parent
        else:
            # Fallback: assume current directory is project root
            return current_dir
    
    def get_data_dir(self, subdir: str = "") -> Path:
        """Get data directory path"""
        data_dir = self.framework_root / "data"
        if subdir:
            return data_dir / subdir
        return data_dir
    
    def get_websearch_dir(self) -> Path:
        """Get websearch data directory"""
        return self.get_data_dir("websearch")
    
    def get_literature_dir(self) -> Path:
        """Get literature data directory"""
        return self.get_data_dir("scraping/scraped")
    
    def get_fetched_articles_dir(self) -> Path:
        """Get fetched articles directory"""
        return self.get_data_dir("fetched_full_text")
    
    def get_external_resources_dir(self) -> Path:
        """Get external resources directory"""
        return self.get_data_dir("external_resources")
    
    def get_vector_databases_dir(self) -> Path:
        """Get vector databases directory"""
        return self.get_data_dir("vector_databases")
    
    def get_smart_cache_dir(self) -> Path:
        """Get smart cache directory"""
        return self.get_data_dir("smart_cache")
    
    def get_env_file(self) -> Path:
        """Get .env file path"""
        # First try the framework directory (triagent_final)
        framework_env = self.framework_root / ".env"
        if framework_env.exists():
            return framework_env
        # Fallback to project root
        return self.project_root / ".env"
    
    def get_tools_dir(self) -> Path:
        """Get tools directory"""
        return self.framework_root / "tools"
    
    def get_test_dir(self) -> Path:
        """Get test directory"""
        return self.framework_root / "test"
    
    def ensure_dir(self, path: Path) -> Path:
        """Ensure directory exists, create if it doesn't"""
        path.mkdir(parents=True, exist_ok=True)
        return path
    
    def get_relative_path(self, absolute_path: Path) -> Path:
        """Convert absolute path to relative path from framework root"""
        try:
            return absolute_path.relative_to(self.framework_root)
        except ValueError:
            return absolute_path


# Global instance
project_paths = ProjectPaths()


def get_project_root() -> Path:
    """Get project root directory"""
    return project_paths.project_root


def get_framework_root() -> Path:
    """Get framework root directory"""
    return project_paths.framework_root


def get_data_dir(subdir: str = "") -> Path:
    """Get data directory path"""
    return project_paths.get_data_dir(subdir)


def get_websearch_dir() -> Path:
    """Get websearch data directory"""
    return project_paths.get_websearch_dir()


def get_literature_dir() -> Path:
    """Get literature data directory"""
    return project_paths.get_literature_dir()


def get_fetched_articles_dir() -> Path:
    """Get fetched articles directory"""
    return project_paths.get_fetched_articles_dir()


def get_external_resources_dir() -> Path:
    """Get external resources directory"""
    return project_paths.get_external_resources_dir()


def get_vector_databases_dir() -> Path:
    """Get vector databases directory"""
    return project_paths.get_vector_databases_dir()


def get_smart_cache_dir() -> Path:
    """Get smart cache directory"""
    return project_paths.get_smart_cache_dir()


def get_env_file() -> Path:
    """Get .env file path"""
    return project_paths.get_env_file()


def get_tools_dir() -> Path:
    """Get tools directory"""
    return project_paths.get_tools_dir()


def get_test_dir() -> Path:
    """Get test directory"""
    return project_paths.get_test_dir()


def ensure_dir(path: Path) -> Path:
    """Ensure directory exists, create if it doesn't"""
    return project_paths.ensure_dir(path)


def get_relative_path(absolute_path: Path) -> Path:
    """Convert absolute path to relative path from framework root"""
    return project_paths.get_relative_path(absolute_path) 