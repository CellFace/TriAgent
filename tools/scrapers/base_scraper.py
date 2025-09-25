"""
Base Scraper Class for TriAgent Framework
"""

import asyncio
import time
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Dict, Any, List, Optional
import logging
import json

import aiohttp
from bs4 import BeautifulSoup

# Try to import agents_utils from different possible locations
try:
    from ..agents_utils import (
        get_timestamp_filename,
        merge_article_files
    )
except ImportError:
    try:
        from triagent.agents.agents_utils import (
            get_timestamp_filename,
            merge_article_files
        )
    except ImportError:
        try:
            from agents_utils import (
                get_timestamp_filename,
                merge_article_files
            )
        except ImportError:
            # Fallback: define simple functions
            def get_timestamp_filename():
                from datetime import datetime
                return f"scraped_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            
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


class BaseScraper(ABC):
    """Base class for all scrapers in the TriAgent framework."""
    
    def __init__(self, name: str, config: Dict[str, Any] = None):
        """Initialize base scraper."""
        self.name = name
        self.config = config or {}
        self.enabled = self.config.get("enabled", True)
        self.max_results = self.config.get("max_results", 100)
        self.requests_per_minute = self.config.get("requests_per_minute", 60)
        
        # Request management
        self.last_request_time = 0
        self.request_count = 0
        self.failed_requests: List[Dict[str, Any]] = []
        self.max_retries = self.config.get("max_retries", 3)
        
        # HTTP session
        self.session: Optional[aiohttp.ClientSession] = None
        self.session_timeout = aiohttp.ClientTimeout(total=30, connect=10)
        
        # Setup logging
        self.logger = logging.getLogger(f"scraper.{name}")
        
        # Setup data directories
        self._setup_data_directories()
        
        # Setup HTTP session
        self._setup_http_session()
    
    def _setup_data_directories(self):
        """Setup data directories for saving scraped data."""
        from pathlib import Path
        # Get the project root directory (TriAgent folder)
        current_file = Path(__file__)
        project_root = current_file.parent.parent.parent.parent  # Go up from tools/scrapers/base_scraper.py to TriAgent root
        self.data_dir = project_root / "triagent" / "data" / "scraping" / "output"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        self.scraped_info_dir = self.data_dir / "scraped_info"
        self.scraped_info_dir.mkdir(parents=True, exist_ok=True)
        
        # Directory for individual scraper outputs
        self.scraper_output_dir = self.data_dir / "individual_scrapers"
        self.scraper_output_dir.mkdir(parents=True, exist_ok=True)
    
    def _setup_http_session(self):
        """Setup HTTP session with proper configuration."""
        try:
            connector = aiohttp.TCPConnector(
                limit=50,
                limit_per_host=20,
                ttl_dns_cache=300,
                use_dns_cache=True,
                keepalive_timeout=30,
                enable_cleanup_closed=True
            )
            
            self.session = aiohttp.ClientSession(
                connector=connector,
                timeout=self.session_timeout,
                headers={
                    'User-Agent': 'TriAgent/1.0 (biomarker discovery research)',
                    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
                    'Accept-Language': 'en-US,en;q=0.5',
                    'Accept-Encoding': 'gzip, deflate',
                    'Connection': 'keep-alive',
                }
            )
            self.logger.info(f"{self.name} HTTP session initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Error setting up HTTP session for {self.name}: {e}")
            self.session = None
    
    @abstractmethod
    async def search(self, search_terms: List[str]) -> List[Dict[str, Any]]:
        """Search for papers using the specific scraper implementation."""
        pass
    
    @abstractmethod
    async def extract_content(self, url: str) -> Optional[Dict[str, Any]]:
        """Extract content from a specific URL."""
        pass
    
    async def search_and_save(self, search_terms: List[str]) -> Dict[str, Any]:
        """Search for papers and save them to a timestamped file."""
        try:
            # Perform search
            articles = await self.search(search_terms)
            
            if not articles:
                return {
                    "status": "success",
                    "message": f"No articles found for {self.name}",
                    "articles_count": 0,
                    "file_path": None
                }
            
            # Format articles according to schema
            formatted_articles = []
            for article in articles:
                search_term = article.get("search_term", search_terms[0] if search_terms else "")
                formatted_article = format_article_data(article, self.name, search_term)
                formatted_articles.append(formatted_article)
            
            # Generate timestamped filename
            filename = get_timestamp_filename(self.name)
            filepath = self.scraper_output_dir / filename
            
            # Save to file
            success = save_articles_to_file(formatted_articles, filepath)
            
            if success:
                self.logger.info(f"Saved {len(formatted_articles)} articles to {filepath}")
                return {
                    "status": "success",
                    "message": f"Successfully scraped and saved {len(formatted_articles)} articles",
                    "articles_count": len(formatted_articles),
                    "file_path": str(filepath),
                    "articles": formatted_articles
                }
            else:
                return {
                    "status": "error",
                    "message": f"Failed to save articles to {filepath}",
                    "articles_count": len(formatted_articles),
                    "file_path": None
                }
                
        except Exception as e:
            self.logger.error(f"Error in search_and_save for {self.name}: {e}")
            return {
                "status": "error",
                "message": str(e),
                "articles_count": 0,
                "file_path": None
            }
    
    def get_latest_scraped_file(self) -> Optional[str]:
        """Get the path to the latest scraped file for this scraper."""
        from pathlib import Path
        pattern = f"{self.name}_*.json"
        files = list(self.scraper_output_dir.glob(pattern))
        if not files:
            return None
        latest_file = max(files, key=lambda f: f.stat().st_mtime)
        return str(latest_file)
    
    def load_latest_scraped_data(self) -> List[Dict[str, Any]]:
        """Load the latest scraped data for this scraper."""
        latest_file = self.get_latest_scraped_file()
        if not latest_file:
            return []
        
        from pathlib import Path
        return load_articles_from_file(Path(latest_file))
    
    async def _rate_limit(self):
        """Implement rate limiting."""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        
        # Calculate delay based on requests per minute
        base_delay = 60.0 / self.requests_per_minute
        
        # Add jitter to prevent thundering herd
        jitter = (time.time() % 1000) / 1000.0 * 0.1
        min_delay = base_delay + jitter
        
        # Cap maximum delay
        max_delay = 5.0
        min_delay = min(min_delay, max_delay)
        
        if time_since_last < min_delay:
            await asyncio.sleep(min_delay - time_since_last)
        
        self.last_request_time = time.time()
        self.request_count += 1
    
    async def _make_request(self, url: str, params: Dict[str, Any] = None) -> Optional[aiohttp.ClientResponse]:
        """Make HTTP request with retry logic."""
        if not self.session:
            self.logger.error(f"{self.name}: HTTP session not available")
            return None
        
        retry_count = 0
        while retry_count < self.max_retries:
            try:
                await self._rate_limit()
                
                timeout = aiohttp.ClientTimeout(total=15, connect=5)
                async with self.session.get(url, params=params, timeout=timeout) as response:
                    if response.status == 200:
                        return response
                    elif response.status in [429, 503, 502]:
                        retry_count += 1
                        self.logger.warning(f"{self.name}: Server error {response.status} for {url}. Retrying ({retry_count}/{self.max_retries})...")
                        await asyncio.sleep(min(2 ** retry_count, 10))
                        continue
                    else:
                        self.logger.error(f"{self.name}: HTTP error {response.status} for {url}")
                        return None
                        
            except asyncio.TimeoutError:
                retry_count += 1
                self.logger.warning(f"{self.name}: Timeout for {url}. Retrying ({retry_count}/{self.max_retries})...")
                if retry_count >= self.max_retries:
                    self.logger.error(f"{self.name}: Failed to fetch {url} after {self.max_retries} retries due to timeout.")
                    return None
                await asyncio.sleep(min(2 ** retry_count, 10))
                
            except Exception as e:
                self.logger.error(f"{self.name}: Unexpected error making request to {url}: {e}")
                return None
        
        return None
    
    async def _extract_generic_content(self, url: str) -> Optional[Dict[str, Any]]:
        """Extract content from generic web page."""
        try:
            response = await self._make_request(url)
            if not response:
                return None
                
            content = await response.text()
            soup = BeautifulSoup(content, 'html.parser')
            
            # Extract title
            title = soup.find('title')
            title_text = title.get_text().strip() if title else "Unknown Title"
            
            # Extract main content
            main_content = soup.find('main') or soup.find('article') or soup.find('body')
            content_text = main_content.get_text().strip() if main_content else ""
            
            return {
                "title": title_text,
                "abstract": content_text[:500] + "..." if len(content_text) > 500 else content_text,
                "full_text": content_text,
                "authors": [],
                "source": self.name,
                "publication_date": datetime.now(),
                "metadata": {"url": url}
            }
            
        except Exception as e:
            self.logger.error(f"{self.name}: Error extracting generic content: {e}")
        
        return None
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get scraper statistics."""
        return {
            "name": self.name,
            "enabled": self.enabled,
            "total_requests": self.request_count,
            "failed_requests": len(self.failed_requests),
            "success_rate": (self.request_count - len(self.failed_requests)) / max(self.request_count, 1),
            "max_results": self.max_results,
            "requests_per_minute": self.requests_per_minute
        }
    
    async def cleanup(self):
        """Cleanup resources."""
        if self.session and not self.session.closed:
            await self.session.close()
            self.logger.info(f"{self.name}: HTTP session closed")
    
    def __str__(self):
        return f"{self.name}Scraper(enabled={self.enabled}, max_results={self.max_results})"
    
    def __repr__(self):
        return self.__str__()
