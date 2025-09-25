"""
Fetch Articles Tool for TriAgent v2.0 Framework

This module provides tools for downloading full-text articles from various sources.
"""

from .fetch_articles import FullTextDownloader, ArticleResult, FetchResponse

__all__ = [
    "FullTextDownloader",
    "ArticleResult", 
    "FetchResponse"
]

__version__ = "2.0.0" 