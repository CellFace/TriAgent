"""
Scraper Factory for TriAgent Framework
"""

import asyncio
from typing import Dict, Any, List, Optional
import logging
from pathlib import Path
import json
from datetime import datetime

from .base_modular_scraper import BaseModularScraper as BaseScraper
# PubMed scraper removed - no longer supported
from .biorxiv_scraper import BioRxivScraper
from .medrxiv_scraper import MedRxivScraper
# Clinical trials scraper removed - no longer supported

# Try to import utils from different possible locations
try:
    from ...utils import (
        dump_papers,
        get_filename_from_query,
        retry_with_exponential_backoff
    )
except ImportError:
    try:
        from triagent.agents.utils import (
            dump_papers,
            get_filename_from_query,
            retry_with_exponential_backoff
        )
    except ImportError:
        try:
            from core import (
                dump_papers,
                get_filename_from_query,
                retry_with_exponential_backoff
            )
        except ImportError:
            # Fallback: define simple functions
            def dump_papers(*args, **kwargs):
                pass
            
            def get_filename_from_query(*args, **kwargs):
                return "scraped_data.json"
            
            def retry_with_exponential_backoff(*, max_retries: int = 5, base_delay: float = 1.0):
                def decorator(func):
                    async def wrapper(*args, **kwargs):
                        delay = base_delay
                        for attempt in range(max_retries):
                            try:
                                return await func(*args, **kwargs)
                            except Exception as e:
                                if attempt == max_retries - 1:
                                    raise
                                await asyncio.sleep(delay)
                                delay *= 2
                        return None
                    return wrapper
                return decorator

# Try to import agents_utils from different possible locations
try:
    from ..agents_utils import (
        merge_article_files,
        get_timestamp_filename
    )
except ImportError:
    try:
        from triagent.agents.agents_utils import (
            merge_article_files,
            get_timestamp_filename
        )
    except ImportError:
        try:
            from agents_utils import (
                merge_article_files,
                get_timestamp_filename
            )
        except ImportError:
            # Fallback: define simple functions
            def merge_article_files(files):
                merged = []
                for file in files:
                    try:
                        with open(file, 'r') as f:
                            data = json.load(f)
                            if isinstance(data, list):
                                merged.extend(data)
                            elif isinstance(data, dict) and 'articles' in data:
                                merged.extend(data['articles'])
                    except Exception:
                        continue
                return merged
            
            def get_timestamp_filename():
                from datetime import datetime
                return f"scraped_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

import pandas as pd


class ScraperFactory:
    """Factory class for creating and managing scrapers with enhanced utilities."""
    
    def __init__(self, config: Dict[str, Any] = None):
        """Initialize scraper factory."""
        self.config = config or {}
        self.scrapers: Dict[str, BaseScraper] = {}
        self.logger = logging.getLogger("scraper.factory")
        
        # Setup data directories
        self._setup_data_directories()
        
        self._initialize_scrapers()
    
    def _setup_data_directories(self):
        """Setup data directories for the factory."""
        # Use provided config or fall back to default
        if self.config and "data_dir" in self.config:
            # Use the provided data directory
            self.data_dir = Path(self.config["data_dir"])
        else:
            # Fallback: Get the project root directory (TriAgent folder)
            current_file = Path(__file__)
            project_root = current_file.parent.parent.parent.parent  # Go up from tools/scrapers/scraper_factory.py to TriAgent root
            self.data_dir = project_root / "triagent" / "data" / "scraping" / "output"
        
        # Create directories safely
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            
            self.scraped_info_dir = self.data_dir / "scraped_info"
            self.scraped_info_dir.mkdir(parents=True, exist_ok=True)
            
            # Directory for individual scraper outputs
            self.scraper_output_dir = self.data_dir / "individual_scrapers"
            self.scraper_output_dir.mkdir(parents=True, exist_ok=True)
            
            # Directory for aggregated outputs
            self.aggregated_output_dir = self.data_dir / "aggregated"
            self.aggregated_output_dir.mkdir(parents=True, exist_ok=True)
            
        except Exception as e:
            # If we can't create the directories, use a simple fallback
            import tempfile
            temp_dir = Path(tempfile.gettempdir()) / "triagent_scrapers"
            temp_dir.mkdir(parents=True, exist_ok=True)
            
            self.data_dir = temp_dir
            self.scraped_info_dir = temp_dir / "scraped_info"
            self.scraped_info_dir.mkdir(parents=True, exist_ok=True)
            self.scraper_output_dir = temp_dir / "individual_scrapers"
            self.scraper_output_dir.mkdir(parents=True, exist_ok=True)
            self.aggregated_output_dir = temp_dir / "aggregated"
            self.aggregated_output_dir.mkdir(parents=True, exist_ok=True)
    
    def _initialize_scrapers(self):
        """Initialize all available scrapers."""
        scraper_configs = {
            "biorxiv": {
                "enabled": self.config.get("enable_biorxiv", True),
                "max_results": self.config.get("biorxiv_max_results", 100),
                "requests_per_minute": self.config.get("biorxiv_requests_per_minute", 60)
            },
            "medrxiv": {
                "enabled": self.config.get("enable_medrxiv", True),
                "max_results": self.config.get("medrxiv_max_results", 100),
                "requests_per_minute": self.config.get("medrxiv_requests_per_minute", 60)
            }
        }
        
        # Create scrapers
        scraper_classes = {
            "biorxiv": BioRxivScraper,
            "medrxiv": MedRxivScraper
        }
        
        for name, scraper_class in scraper_classes.items():
            try:
                scraper_config = scraper_configs.get(name, {})
                self.scrapers[name] = scraper_class(scraper_config)
                self.logger.info(f"Initialized {name} scraper successfully")
            except Exception as e:
                self.logger.error(f"Error initializing {name} scraper: {e}")
    
    def get_scraper(self, name: str) -> Optional[BaseScraper]:
        """Get a specific scraper by name (case-insensitive)."""
        # Convert to lowercase for case-insensitive lookup
        name_lower = name.lower()
        return self.scrapers.get(name_lower)
    
    def get_all_scrapers(self) -> Dict[str, BaseScraper]:
        """Get all available scrapers."""
        return self.scrapers.copy()
    
    def get_enabled_scrapers(self) -> Dict[str, BaseScraper]:
        """Get only enabled scrapers."""
        return {name: scraper for name, scraper in self.scrapers.items() if scraper.enabled}
    
    def check_existing_scraped_data(self) -> Dict[str, Dict[str, Any]]:
        """
        Check for existing scraped data from BioRxiv, MedRxiv, and ClinicalTrials.
        Returns information about existing data for the supervisor agent.
        """
        data_status = {}
        
        # Define expected data locations
        data_locations = {
            "biorxiv": {
                "dump_path": "data/output/scraped_articles/scraped_info",
                "dump_pattern": "biorxiv_*.jsonl",
                "search_results_path": "data/output/scraped_articles"
            },
            "medrxiv": {
                "dump_path": "data/output/scraped_articles/scraped_info",
                "dump_pattern": "medrxiv_*.jsonl",
                "search_results_path": "data/output/scraped_articles"
            }
        }
        
        for source, paths in data_locations.items():
            source_status = {
                "has_data": False,
                "data_type": [],
                "file_paths": [],
                "paper_count": 0,
                "last_updated": None,
                "recommendation": "no_data"
            }
            
            # Check for dump files (BioRxiv and MedRxiv)
            if paths["dump_path"]:
                dump_dir = Path(paths["dump_path"])
                if dump_dir.exists():
                    # Look for files matching the pattern
                    dump_files = list(dump_dir.glob(paths["dump_pattern"]))
                    if dump_files:
                        # Use the most recent file
                        latest_dump = max(dump_files, key=lambda f: f.stat().st_mtime)
                        
                        try:
                            # Count papers in dump
                            paper_count = 0
                            with open(latest_dump, 'r', encoding='utf-8') as f:
                                for line in f:
                                    if line.strip():
                                        paper_count += 1
                            
                            source_status["has_data"] = True
                            source_status["data_type"].append("dump")
                            source_status["file_paths"].append(str(latest_dump))
                            source_status["paper_count"] = paper_count
                            source_status["last_updated"] = latest_dump.stat().st_mtime
                            source_status["recommendation"] = "use_existing"
                            
                            self.logger.info(f"Found existing {source} dump with {paper_count} papers: {latest_dump.name}")
                            
                        except Exception as e:
                            self.logger.error(f"Error reading {source} dump: {e}")
                            source_status["recommendation"] = "recreate"
            
            # Check for search result files
            search_path = Path(paths["search_results_path"])
            if search_path.exists():
                search_files = list(search_path.glob(f"{source}_*.jsonl"))
                if search_files:
                    total_papers = 0
                    for file_path in search_files:
                        try:
                            with open(file_path, 'r', encoding='utf-8') as f:
                                file_papers = sum(1 for line in f if line.strip())
                                total_papers += file_papers
                        except Exception as e:
                            self.logger.error(f"Error reading {file_path}: {e}")
                    
                    if total_papers > 0:
                        source_status["has_data"] = True
                        source_status["data_type"].append("search_results")
                        source_status["file_paths"].extend([str(f) for f in search_files])
                        source_status["paper_count"] += total_papers
                        
                        # Update recommendation if no dump but has search results
                        if source_status["recommendation"] == "no_data":
                            source_status["recommendation"] = "use_existing"
                        
                        self.logger.info(f"Found existing {source} search results with {total_papers} papers")
            
            data_status[source] = source_status
        
        return data_status
    
    def get_scraping_recommendations(self) -> Dict[str, Any]:
        """
        Get scraping recommendations for the supervisor agent to present to the user.
        """
        data_status = self.check_existing_scraped_data()
        
        recommendations = {
            "summary": {
                "total_sources_with_data": 0,
                "sources_needing_scraping": [],
                "sources_with_fresh_data": []
            },
            "detailed_recommendations": {},
            "user_prompt": ""
        }
        
        sources_with_data = []
        sources_needing_scraping = []
        
        for source, status in data_status.items():
            if status["has_data"]:
                sources_with_data.append(source)
                recommendations["summary"]["total_sources_with_data"] += 1
                
                if status["recommendation"] == "use_existing":
                    recommendations["summary"]["sources_with_fresh_data"].append(source)
                elif status["recommendation"] == "recreate":
                    sources_needing_scraping.append(source)
            else:
                sources_needing_scraping.append(source)
            
            recommendations["detailed_recommendations"][source] = {
                "status": status["recommendation"],
                "paper_count": status["paper_count"],
                "data_types": status["data_type"],
                "message": self._get_recommendation_message(source, status)
            }
        
        # Build user prompt
        if sources_with_data:
            recommendations["user_prompt"] += f"✅ Found existing data for: {', '.join(sources_with_data)}\n"
        
        if sources_needing_scraping:
            recommendations["user_prompt"] += f"❌ No data found for: {', '.join(sources_needing_scraping)}\n"
        
        recommendations["user_prompt"] += "\nWhich sources would you like to scrape?\n"
        recommendations["user_prompt"] += "Options: 'all', 'none', or specify sources (e.g., 'biorxiv,medrxiv')"
        
        return recommendations
    
    def _get_recommendation_message(self, source: str, status: Dict[str, Any]) -> str:
        """Generate a recommendation message for a specific source."""
        if status["recommendation"] == "use_existing":
            return f"Use existing {source} data ({status['paper_count']} papers)"
        elif status["recommendation"] == "recreate":
            return f"Recreate {source} data (existing data may be corrupted)"
        else:
            return f"Scrape new {source} data (no existing data found)"
    
    async def scrape_selected_sources(self, selected_sources: List[str]) -> Dict[str, Any]:
        """
        Scrape data from selected sources based on user choice.
        """
        results = {}
        
        for source in selected_sources:
            if source not in self.scrapers:
                self.logger.warning(f"Unknown source: {source}")
                continue
            
            scraper = self.scrapers[source]
            if not scraper.enabled:
                self.logger.warning(f"Scraper {source} is disabled")
                continue
            
            try:
                self.logger.info(f"Starting scraping for {source}")
                
                if source in ["biorxiv", "medrxiv"]:
                    # Download dumps for BioRxiv and MedRxiv
                    if hasattr(scraper, 'download_dump_if_needed'):
                        dump_result = scraper.download_dump_if_needed()
                        results[source] = {
                            "type": "dump_download",
                            "result": dump_result
                        }
                        self.logger.info(f"Completed {source} dump download")
                else:
                    # For Tavily, we'll need search terms
                    # This will be handled by the supervisor agent
                    results[source] = {
                        "type": "ready_for_search",
                        "message": f"{source} scraper ready for search operations"
                    }
                
            except Exception as e:
                self.logger.error(f"Error scraping {source}: {e}")
                results[source] = {
                    "type": "error",
                    "error": str(e)
                }
        
        return results
    
    @retry_with_exponential_backoff(max_retries=3, base_delay=1.0)
    async def search_all(self, search_terms: List[str]) -> Dict[str, List[Dict[str, Any]]]:
        """Search all enabled scrapers with enhanced error handling."""
        results = {}
        enabled_scrapers = self.get_enabled_scrapers()
        
        for name, scraper in enabled_scrapers.items():
            try:
                self.logger.info(f"Searching with {name} scraper")
                articles = await scraper.search(search_terms)
                results[name] = articles
                self.logger.info(f"{name} found {len(articles)} articles")
            except Exception as e:
                self.logger.error(f"Error with {name} scraper: {e}")
                results[name] = []
        
        return results
    
    async def search_specific(self, scraper_name: str, search_terms: List[str]) -> List[Dict[str, Any]]:
        """Search with a specific scraper."""
        scraper = self.get_scraper(scraper_name)
        if not scraper:
            raise ValueError(f"Scraper '{scraper_name}' not found")
        
        if not scraper.enabled:
            raise ValueError(f"Scraper '{scraper_name}' is disabled")
        
        self.logger.info(f"Searching with {scraper_name} scraper for terms: {search_terms}")
        return await scraper.search(search_terms)
    
    async def scrape_with_keywords(self, start_date: str = None, end_date: str = None, 
                                 keywords: List[str] = None, max_articles: int = None,
                                 selected_sources: List[str] = None) -> Dict[str, Any]:
        """Scrape articles from selected sources with date range and keyword filtering."""
        results = {}
        all_articles = []
        
        # Use all enabled scrapers if no specific sources selected
        if not selected_sources:
            enabled_scrapers = self.get_enabled_scrapers()
        else:
            enabled_scrapers = {name: self.scrapers[name] for name in selected_sources 
                              if name in self.scrapers and self.scrapers[name].enabled}
        
        for name, scraper in enabled_scrapers.items():
            try:
                self.logger.info(f"Starting scrape for {name} with keywords: {keywords}")
                
                # Call the scrape method with keywords
                articles = await scraper.scrape(
                    start_date=start_date,
                    end_date=end_date,
                    max_articles=max_articles,
                    keywords=keywords
                )
                
                results[name] = {
                    "status": "success",
                    "articles_count": len(articles),
                    "articles": articles
                }
                
                all_articles.extend(articles)
                self.logger.info(f"Completed {name} scrape: {len(articles)} articles")
                
            except Exception as e:
                self.logger.error(f"Error scraping {name}: {e}")
                results[name] = {
                    "status": "error",
                    "message": str(e),
                    "articles_count": 0,
                    "articles": []
                }
        
        # Create aggregated result
        if all_articles:
            aggregated_result = await self.create_aggregated_file(all_articles)
            results["aggregated"] = aggregated_result
        else:
            results["aggregated"] = {
                "status": "warning",
                "message": "No articles found across all sources",
                "articles_count": 0,
                "file_path": None
            }
        
        return results
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics from all scrapers."""
        stats = {}
        
        for name, scraper in self.scrapers.items():
            stats[name] = scraper.get_statistics()
        
        return stats
    
    async def cleanup_all(self):
        """Cleanup all scrapers."""
        for name, scraper in self.scrapers.items():
            try:
                await scraper.cleanup()
                self.logger.info(f"Cleaned up {name} scraper")
            except Exception as e:
                self.logger.error(f"Error cleaning up {name} scraper: {e}")
    
    def download_dumps_if_needed(self) -> Dict[str, Any]:
        """Download dumps for scrapers that support it."""
        results = {}
        
        # BioRxiv and MedRxiv support dumps
        for name in ["biorxiv", "medrxiv"]:
            scraper = self.get_scraper(name)
            if scraper and hasattr(scraper, 'download_dump_if_needed'):
                try:
                    results[name] = scraper.download_dump_if_needed()
                    self.logger.info(f"Downloaded dump for {name} scraper")
                except Exception as e:
                    results[name] = {"error": str(e)}
                    self.logger.error(f"Error downloading dump for {name} scraper: {e}")
        
        return results
    
    def save_results_to_file(self, results: Dict[str, List[Dict[str, Any]]], 
                           search_terms: List[str], output_dir: str = "scraped_data") -> Dict[str, str]:
        """Save search results to files using enhanced utilities."""
        import os
        from pathlib import Path
        
        # Create output directory
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        saved_files = {}
        
        for scraper_name, papers in results.items():
            if not papers:
                continue
                
            try:
                # Generate filename using utility
                filename = get_filename_from_query(search_terms)
                filename = f"{scraper_name}_{filename}"
                filepath = output_path / filename
                
                # Save papers using utility
                papers_df = pd.DataFrame(papers)
                dump_papers(papers_df, str(filepath))
                
                saved_files[scraper_name] = str(filepath)
                self.logger.info(f"Saved {len(papers)} papers from {scraper_name} to {filepath}")
                
            except Exception as e:
                self.logger.error(f"Error saving results for {scraper_name}: {e}")
                saved_files[scraper_name] = f"error: {str(e)}"
        
        return saved_files
    
    def get_scraper_health_status(self) -> Dict[str, Dict[str, Any]]:
        """Get health status of all scrapers."""
        health_status = {}
        
        for name, scraper in self.scrapers.items():
            try:
                stats = scraper.get_statistics()
                health_status[name] = {
                    "enabled": scraper.enabled,
                    "initialized": scraper.session is not None,
                    "total_requests": stats.get("total_requests", 0),
                    "success_rate": stats.get("success_rate", 0.0),
                    "failed_requests": stats.get("failed_requests", 0)
                }
            except Exception as e:
                health_status[name] = {
                    "enabled": False,
                    "initialized": False,
                    "error": str(e)
                }
        
        return health_status

    async def scrape_all_and_save(self, search_terms: List[str]) -> Dict[str, Any]:
        """Scrape from all enabled scrapers and save individual files."""
        results = {}
        all_articles = []
        
        enabled_scrapers = self.get_enabled_scrapers()
        
        for name, scraper in enabled_scrapers.items():
            try:
                self.logger.info(f"Starting scrape for {name}")
                result = await scraper.search_and_save(search_terms)
                results[name] = result
                
                if result["status"] == "success" and result.get("articles"):
                    all_articles.extend(result["articles"])
                    
            except Exception as e:
                self.logger.error(f"Error scraping {name}: {e}")
                results[name] = {
                    "status": "error",
                    "message": str(e),
                    "articles_count": 0,
                    "file_path": None
                }
        
        # Create aggregated file
        aggregated_result = await self.create_aggregated_file(all_articles)
        results["aggregated"] = aggregated_result
        
        return results
    
    async def create_aggregated_file(self, articles: List[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Create an aggregated file from all individual scraper outputs."""
        try:
            if articles is None:
                # Load articles from individual scraper files
                articles = []
                enabled_scrapers = self.get_enabled_scrapers()
                
                for name, scraper in enabled_scrapers.items():
                    scraper_articles = scraper.load_latest_scraped_data()
                    articles.extend(scraper_articles)
            
            if not articles:
                return {
                    "status": "warning",
                    "message": "No articles found to aggregate",
                    "articles_count": 0,
                    "file_path": None
                }
            
            # Remove duplicates based on title and source
            seen = set()
            unique_articles = []
            for article in articles:
                key = (article.get("title", ""), article.get("source", ""))
                if key not in seen:
                    seen.add(key)
                    unique_articles.append(article)
            
            # Generate timestamped filename for aggregated file
            filename = get_timestamp_filename("aggregated_all_sources")
            filepath = self.aggregated_output_dir / filename
            
            # Save aggregated file
            from .utils import save_articles_to_file
            success = save_articles_to_file(unique_articles, filepath)
            
            if success:
                self.logger.info(f"Created aggregated file with {len(unique_articles)} articles: {filepath}")
                return {
                    "status": "success",
                    "message": f"Successfully created aggregated file with {len(unique_articles)} articles",
                    "articles_count": len(unique_articles),
                    "file_path": str(filepath),
                    "duplicates_removed": len(articles) - len(unique_articles)
                }
            else:
                return {
                    "status": "error",
                    "message": f"Failed to save aggregated file to {filepath}",
                    "articles_count": len(unique_articles),
                    "file_path": None
                }
                
        except Exception as e:
            self.logger.error(f"Error creating aggregated file: {e}")
            return {
                "status": "error",
                "message": str(e),
                "articles_count": 0,
                "file_path": None
            }
    
    def get_latest_aggregated_file(self) -> Optional[str]:
        """Get the path to the latest aggregated file."""
        pattern = "aggregated_all_sources_*.json"
        files = list(self.aggregated_output_dir.glob(pattern))
        if not files:
            return None
        latest_file = max(files, key=lambda f: f.stat().st_mtime)
        return str(latest_file)
    
    def load_latest_aggregated_data(self) -> List[Dict[str, Any]]:
        """Load the latest aggregated data."""
        latest_file = self.get_latest_aggregated_file()
        if not latest_file:
            return []
        
        from .utils import load_articles_from_file
        return load_articles_from_file(Path(latest_file))
