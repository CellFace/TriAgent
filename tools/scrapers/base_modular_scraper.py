"""
Base Modular Scraper Class
Provides common functionality for all modular scrapers
"""

import asyncio
import json
import logging
import time
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional
import aiohttp
import uuid

# Try to import retry_with_exponential_backoff from different possible locations
try:
    from ...utils.async_utils import retry_with_exponential_backoff
except ImportError:
    try:
        from triagent.utils.async_utils import retry_with_exponential_backoff
    except ImportError:
        try:
            from utils.async_utils import retry_with_exponential_backoff
        except ImportError:
            # Fallback: define a simple retry decorator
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


class BaseModularScraper(ABC):
    """Base class for all modular scrapers."""
    
    def __init__(self, config: Dict[str, Any] = None):
        """Initialize base modular scraper."""
        self.config = config or {}
        self.name = self.__class__.__name__.lower().replace('scraper', '')
        self.start_year = self.config.get('start_year', 1900)
        self.rate_limit_delay = self.config.get('rate_limit_delay', 1.0)
        self.max_retries = self.config.get('max_retries', 3)
        self.enabled = self.config.get('enabled', True)  # Add enabled attribute
        
        # Setup logging
        self.logger = logging.getLogger(f"scraper.{self.name}")
        
        # HTTP session
        self.session = None
        
        # Rate limiting
        self.last_request_time = 0
        
        # Cache directory - Fix path resolution to match the correct structure
        # Get the project root directory (TriAgent folder)
        current_file = Path(__file__)
        project_root = current_file.parent.parent.parent.parent  # Go up from tools/scrapers/base_modular_scraper.py to TriAgent root
        self.cache_dir = project_root / "triagent" / "data" / "scraping" / "cache" / self.name
        
        self.cache_dir.mkdir(parents=True, exist_ok=True)
    
    @abstractmethod
    async def scrape(self, start_date: str = None, end_date: str = None, 
                    max_articles: int = None, force_reindex: bool = False,
                    keywords: List[str] = None) -> List[Dict[str, Any]]:
        """Scrape articles from this source."""
        pass
    
    @abstractmethod
    async def search(self, search_terms: List[str]) -> List[Dict[str, Any]]:
        """Search for articles using specific terms."""
        pass
    
    async def extract_content(self, url: str) -> Optional[Dict[str, Any]]:
        """Extract content from a given URL."""
        try:
            await self._ensure_session()
            
            async with self.session.get(url) as response:
                if response.status == 200:
                    content = await response.text()
                    
                    from bs4 import BeautifulSoup
                    soup = BeautifulSoup(content, 'html.parser')
                    
                    title = soup.find('title')
                    title_text = title.get_text() if title else ''
                    
                    text_content = soup.get_text()
                    
                    return {
                        'url': url,
                        'title': title_text,
                        'content': text_content,
                        'extracted_at': datetime.now().isoformat()
                    }
                else:
                    self.logger.warning(f"Failed to extract content from {url}: {response.status}")
                    return None
                    
        except Exception as e:
            self.logger.error(f"Error extracting content from {url}: {e}")
            return None
    
    async def _rate_limit(self):
        """Implement rate limiting for API requests."""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        
        if time_since_last < self.rate_limit_delay:
            await asyncio.sleep(self.rate_limit_delay - time_since_last)
        
        self.last_request_time = time.time()
    
    def _format_article_to_standard(self, article: Dict[str, Any], source: str, search_term: str = "") -> Dict[str, Any]:
        """Format article to match standardized metadata format."""
        # Extract authors
        authors = []
        if article.get('authors'):
            if isinstance(article['authors'], list):
                authors = article['authors']
            elif isinstance(article['authors'], str):
                authors = [author.strip() for author in article['authors'].split(',')]
        
        # Extract date
        date_str = article.get('date', '')
        if isinstance(date_str, str) and date_str:
            try:
                # Try to parse the date
                parsed_date = datetime.strptime(date_str, "%Y-%m-%d")
                formatted_date = parsed_date.strftime("%Y-%m-%d")
            except ValueError:
                formatted_date = date_str
        else:
            formatted_date = datetime.now().strftime("%Y-%m-%d")
        
        # Extract abstract
        abstract = article.get('abstract', '')
        if not abstract:
            abstract = article.get('summary', '')
        
        # Extract keywords
        keywords = []
        if article.get('keywords'):
            if isinstance(article['keywords'], list):
                keywords = article['keywords']
            elif isinstance(article['keywords'], str):
                keywords = [kw.strip() for kw in article['keywords'].split(',')]
        
        # Extract DOI
        doi = article.get('doi', '')
        if not doi:
            doi = article.get('DOI', '')
        
        # Extract URL
        url = article.get('url', '')
        if not url:
            url = article.get('link', '')
        
        return {
            'title': article.get('title', ''),
            'authors': authors,
            'abstract': abstract,
            'date': formatted_date,
            'source': source,
            'doi': doi,
            'url': url,
            'keywords': keywords,
            'search_term': search_term,
            'scraped_at': datetime.now().isoformat(),
            'id': str(uuid.uuid4())
        }
    
    def _filter_articles_by_keywords(self, articles: List[Dict[str, Any]], keywords: List[str]) -> List[Dict[str, Any]]:
        """Filter articles by keywords in title, abstract, or keywords field."""
        if not keywords:
            return articles
        
        filtered_articles = []
        keywords_lower = [kw.lower().strip() for kw in keywords if kw.strip()]
        
        for article in articles:
            # Check if any keyword matches in title, abstract, or keywords
            title = article.get('title', '').lower()
            abstract = article.get('abstract', '').lower()
            article_keywords = article.get('keywords', [])
            
            # Convert article keywords to string for searching
            if isinstance(article_keywords, list):
                article_keywords_str = ' '.join([str(kw).lower() for kw in article_keywords])
            else:
                article_keywords_str = str(article_keywords).lower()
            
            # Check if any keyword matches
            matches = False
            for keyword in keywords_lower:
                if (keyword in title or 
                    keyword in abstract or 
                    keyword in article_keywords_str):
                    matches = True
                    break
            
            if matches:
                filtered_articles.append(article)
        
        self.logger.info(f"Filtered {len(articles)} articles to {len(filtered_articles)} articles matching keywords: {keywords}")
        return filtered_articles
    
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
            
            timeout = aiohttp.ClientTimeout(total=30, connect=10)
            
            self.session = aiohttp.ClientSession(
                connector=connector,
                timeout=timeout,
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
    
    async def _ensure_session(self):
        """Ensure HTTP session is available."""
        if self.session is None:
            self._setup_http_session()
    
    def _save_cache(self, key: str, data: Any):
        """Save data to cache."""
        try:
            cache_file = self.cache_dir / f"{key}.json"
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            self.logger.warning(f"Failed to save cache for {key}: {e}")
    
    def _load_cache(self, key: str) -> Optional[Any]:
        """Load data from cache."""
        try:
            cache_file = self.cache_dir / f"{key}.json"
            if cache_file.exists():
                with open(cache_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
        except Exception as e:
            self.logger.warning(f"Failed to load cache for {key}: {e}")
        return None
    
    async def cleanup(self):
        """Cleanup resources."""
        if self.session:
            await self.session.close()
            self.session = None