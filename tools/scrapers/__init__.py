"""
Scraper Agent package for TriAgent framework.

This package contains all scraper implementations.
"""

# Scraper imports
from .base_modular_scraper import BaseModularScraper
from .biorxiv_scraper import BioRxivScraper
from .medrxiv_scraper import MedRxivScraper
from .scraper_factory import ScraperFactory

__all__ = [
    'BaseModularScraper',
    'BioRxivScraper',
    'MedRxivScraper',
    'ScraperFactory'
] 