"""
BioRxiv Scraper for TriAgent Framework
Uses paperscraper library for efficient BioRxiv data extraction
"""

import json
import asyncio
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, List, Optional
import logging
from tqdm import tqdm
import aiohttp

from .base_modular_scraper import BaseModularScraper

# Try to import retry_with_exponential_backoff from different possible locations
try:
    from ...utils.async_utils import retry_with_exponential_backoff
except ImportError:
    try:
        from triagent.agents.utils.async_utils import retry_with_exponential_backoff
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


class BioRxivScraper(BaseModularScraper):
    """BioRxiv scraper using paperscraper with progress tracking and batch saving."""
    
    def __init__(self, config: Dict[str, Any] = None):
        """Initialize BioRxiv scraper."""
        super().__init__(config)
        self.name = "biorxiv"
        self.start_year = 2013
        self.base_url = "https://api.biorxiv.org"
        self.api_base = "https://api.biorxiv.org"
        self.api_endpoint = "/details"
        
        # Initialize paperscraper lazily (only when needed)
        self.paperscraper_available = None
        self.xrxiv_module = None
        self.get_dumps_module = None
        
        # Batch saving configuration
        self.batch_size = 100  # Save every 100 articles for more frequent saving
        self.current_batch = []
        self.total_articles_scraped = 0
        self.output_file = None
        
        # Progress tracking
        self.progress_callback = None
    
    def _ensure_paperscraper(self):
        """Ensure paperscraper is initialized (lazy loading)."""
        if self.paperscraper_available is None:
            self._init_paperscraper()
        return self.paperscraper_available
    
    def _init_paperscraper(self):
        """Initialize paperscraper library."""
        try:
            import paperscraper
            from paperscraper import get_dumps
            self.paperscraper_available = True
            self.xrxiv_module = paperscraper.xrxiv
            self.get_dumps_module = get_dumps
            self.logger.info("paperscraper library initialized for BioRxiv")
        except ImportError as e:
            self.logger.warning(f"paperscraper library not available: {e}")
            self.paperscraper_available = False
            self.xrxiv_module = None
            self.get_dumps_module = None
    
    def set_output_file(self, output_file: Path):
        """Set the output file for batch saving."""
        self.output_file = output_file
        self.current_batch = []
        self.total_articles_scraped = 0
    
    def set_progress_callback(self, callback):
        """Set progress callback function."""
        self.progress_callback = callback
    
    async def _save_batch(self, articles: List[Dict[str, Any]], force: bool = False):
        """Save a batch of articles to JSON file."""
        if not self.output_file or (len(self.current_batch) < self.batch_size and not force):
            return
        
        try:
            # Prepare batch data
            batch_data = {
                "batch_timestamp": datetime.now().isoformat(),
                "batch_size": len(self.current_batch),
                "total_articles_scraped": self.total_articles_scraped,
                "articles": self.current_batch
            }
            
            # Append to JSON file
            if self.output_file.exists():
                # Read existing data
                with open(self.output_file, 'r', encoding='utf-8') as f:
                    existing_data = json.load(f)
                
                # Append new articles
                existing_data["articles"].extend(self.current_batch)
                existing_data["metadata"]["total_articles"] = len(existing_data["articles"])
                existing_data["metadata"]["last_updated"] = datetime.now().isoformat()
                
                # Add batch info
                if "batches" not in existing_data:
                    existing_data["batches"] = []
                existing_data["batches"].append(batch_data)
                
            else:
                # Create new file
                existing_data = {
                    "metadata": {
                        "source": "biorxiv",
                        "created_at": datetime.now().isoformat(),
                        "total_articles": len(self.current_batch),
                        "last_updated": datetime.now().isoformat()
                    },
                    "articles": self.current_batch,
                    "batches": [batch_data]
                }
            
            # Write back to file
            with open(self.output_file, 'w', encoding='utf-8') as f:
                json.dump(existing_data, f, indent=2, ensure_ascii=False, default=str)
            
            self.logger.info(f"💾 Saved batch of {len(self.current_batch)} articles to {self.output_file}")
            self.current_batch = []  # Clear batch
            
        except Exception as e:
            self.logger.error(f"Error saving batch: {e}")
    
    async def _add_article_to_batch(self, article: Dict[str, Any]):
        """Add article to current batch and save if batch is full."""
        self.current_batch.append(article)
        self.total_articles_scraped += 1
        
        # Update progress if callback is set
        if self.progress_callback:
            self.progress_callback(self.total_articles_scraped, "Processing articles")
        
        # Save batch if it's full
        if len(self.current_batch) >= self.batch_size:
            await self._save_batch(self.current_batch)
        
        # Also save every 50 articles regardless of batch size for more frequent saving
        if self.total_articles_scraped % 50 == 0 and self.current_batch:
            await self._save_batch(self.current_batch, force=True)
    
    @retry_with_exponential_backoff(max_retries=5, base_delay=1.0)
    async def scrape(self, start_date: str = None, end_date: str = None, 
                    max_articles: int = None, force_reindex: bool = False,
                    keywords: List[str] = None) -> List[Dict[str, Any]]:
        """Scrape BioRxiv articles using direct API with paperscraper as backup."""
        articles = []
        
        try:
            # First try the API method which is more reliable and comprehensive
            self.logger.info("Using BioRxiv API method for comprehensive scraping")
            articles = await self._scrape_api(start_date, end_date, max_articles, force_reindex)
            
            # If API method didn't get enough articles, try paperscraper as backup
            if not articles or len(articles) < 100:  # If we got very few articles, try paperscraper
                self.logger.info("API method returned few articles, trying paperscraper as backup")
                
                if self._ensure_paperscraper():
                    # Create dump file path
                    dump_file = self.cache_dir / f"biorxiv_dump_{start_date}_{end_date}.jsonl"
                    
                    # Download dump if it doesn't exist or force reindex
                    if not dump_file.exists() or force_reindex:
                        self.logger.info(f"Downloading BioRxiv dump for {start_date} to {end_date}...")
                        try:
                            self.get_dumps_module.biorxiv(
                                start_date=start_date,
                                end_date=end_date,
                                save_path=str(dump_file)
                            )
                            self.logger.info(f"Successfully downloaded BioRxiv dump to {dump_file}")
                        except Exception as e:
                            self.logger.warning(f"Failed to download BioRxiv dump: {e}")
                            return articles  # Return what we got from API
                    
                    # Process dump
                    if dump_file.exists():
                        self.logger.info(f"Processing BioRxiv dump file: {dump_file}")
                        dump_articles = await self._process_dump(dump_file, max_articles)
                        
                        if dump_articles:
                            self.logger.info(f"Successfully processed {len(dump_articles)} articles from BioRxiv dump")
                            # Combine articles, avoiding duplicates
                            existing_dois = {article.get('doi', '') for article in articles}
                            for dump_article in dump_articles:
                                if dump_article.get('doi', '') not in existing_dois:
                                    articles.append(dump_article)
                                    existing_dois.add(dump_article.get('doi', ''))
                        else:
                            self.logger.warning(f"No new articles found in BioRxiv dump")
            
            # Apply keyword filtering if keywords provided
            if keywords:
                articles = self._filter_articles_by_keywords(articles, keywords)
            
            # Save final batch
            if self.current_batch:
                await self._save_batch(self.current_batch, force=True)
            
        except Exception as e:
            self.logger.error(f"Error in BioRxiv scraping: {e}")
            # Fallback to API method on any error
            try:
                self.logger.info("Falling back to BioRxiv API method due to error")
                articles = await self._scrape_api(start_date, end_date, max_articles, force_reindex)
                # Apply keyword filtering to fallback results
                if keywords:
                    articles = self._filter_articles_by_keywords(articles, keywords)
            except Exception as api_error:
                self.logger.error(f"BioRxiv API method also failed: {api_error}")
        
        return articles
    
    async def _process_dump(self, dump_file: Path, max_articles: int = None) -> List[Dict[str, Any]]:
        """Process paperscraper dump file with progress tracking and batch saving."""
        articles = []
        
        try:
            # Count total lines for progress bar
            total_lines = sum(1 for _ in open(dump_file, 'r', encoding='utf-8'))
            
            with open(dump_file, 'r', encoding='utf-8') as f:
                # Create progress bar for processing
                with tqdm(total=min(total_lines, max_articles or total_lines), 
                         desc="📄 Processing BioRxiv dump", unit="article") as pbar:
                    
                    for i, line in enumerate(f):
                        if max_articles and i >= max_articles:
                            self.logger.info(f"Reached max_articles limit ({max_articles}) for BioRxiv")
                            break
                        
                        try:
                            article_data = json.loads(line.strip())
                            
                            # Format to standard
                            formatted_article = self._format_article_to_standard(
                                article_data, 
                                "biorxiv", 
                                "paperscraper_dump"
                            )
                            
                            articles.append(formatted_article)
                            
                            # Add to batch for saving
                            await self._add_article_to_batch(formatted_article)
                            
                            pbar.update(1)
                            
                            # Update progress if callback is set
                            if self.progress_callback:
                                self.progress_callback(len(articles), "Processing dump file")
                        
                        except json.JSONDecodeError:
                            self.logger.warning(f"Skipping invalid JSON line {i} in BioRxiv dump")
                            continue
                        except Exception as e:
                            self.logger.warning(f"Error processing BioRxiv dump line {i}: {e}")
                            continue
            
            # Clean up the dump file after processing
            try:
                dump_file.unlink()
                self.logger.info(f"Cleaned up dump file after processing: {dump_file.name}")
            except Exception as e:
                self.logger.warning(f"Failed to clean up dump file {dump_file.name}: {e}")
            
        except Exception as e:
            self.logger.error(f"Error processing BioRxiv dump: {e}")
        
        return articles
    
    @retry_with_exponential_backoff(max_retries=5, base_delay=1.0)
    async def _scrape_api(self, start_date: str, end_date: str, 
                         max_articles: int = None, force_reindex: bool = False) -> List[Dict[str, Any]]:
        """Scrape BioRxiv using direct API with pagination to get ALL articles."""
        articles = []
        
        try:
            await self._rate_limit()
            await self._ensure_session()
            
            # First, get the total count to understand the scope
            total_count_url = f"{self.api_base}{self.api_endpoint}/biorxiv/{start_date}/{end_date}/0/json"
            
            async with self.session.get(total_count_url) as response:
                if response.status == 200:
                    data = await response.json()
                    total_count = data.get('messages', [{}])[0].get('total', 0)
                    # Convert to int and handle None values
                    try:
                        total_count = int(total_count) if total_count is not None else 0
                    except (ValueError, TypeError):
                        total_count = 0
                    self.logger.info(f"📊 BioRxiv API reports {total_count:,} total articles for {start_date} to {end_date}")
                    
                    # Calculate how many pages we need to fetch
                    page_size = 100  # BioRxiv API returns 100 articles per page
                    total_pages = (total_count + page_size - 1) // page_size
                    
                    self.logger.info(f"📄 Need to fetch {total_pages} pages (100 articles per page)")
                    
                    # Create progress bar for all pages
                    with tqdm(total=min(total_count, max_articles or total_count), 
                             desc="🔍 Fetching BioRxiv API pages", unit="article") as pbar:
                        
                        for page in range(total_pages):
                            if max_articles and len(articles) >= max_articles:
                                self.logger.info(f"Reached max_articles limit ({max_articles}) for BioRxiv")
                                break
                            
                            # Calculate offset for this page
                            offset = page * page_size
                            
                            # Build API URL for this page
                            url = f"{self.api_base}{self.api_endpoint}/biorxiv/{start_date}/{end_date}/{offset}/json"
                            
                            try:
                                await self._rate_limit()  # Rate limiting between pages
                                
                                async with self.session.get(url) as response:
                                    if response.status == 200:
                                        data = await response.json()
                                        collection = data.get('collection', [])
                                        
                                        self.logger.info(f"📄 Page {page + 1}/{total_pages}: Found {len(collection)} articles (offset: {offset})")
                                        
                                        for article in collection:
                                            if max_articles and len(articles) >= max_articles:
                                                break
                                                
                                            try:
                                                formatted_article = self._format_article_to_standard(
                                                    article, "biorxiv", f"api_{start_date}_{end_date}"
                                                )
                                                articles.append(formatted_article)
                                                
                                                # Add to batch for saving
                                                await self._add_article_to_batch(formatted_article)
                                                
                                                pbar.update(1)
                                                
                                                # Update progress if callback is set
                                                if self.progress_callback:
                                                    self.progress_callback(len(articles), f"Page {page + 1}/{total_pages}")
                                            
                                            except Exception as e:
                                                self.logger.warning(f"Error processing BioRxiv article: {e}")
                                                continue
                                        
                                        # If we got fewer articles than expected, we might be at the end
                                        if len(collection) < page_size:
                                            self.logger.info(f"📄 Reached end of results (got {len(collection)} articles, expected {page_size})")
                                            break
                                    
                                    else:
                                        self.logger.error(f"BioRxiv API failed for page {page + 1}: {response.status}")
                                        break
                            
                            except Exception as e:
                                self.logger.error(f"Error fetching page {page + 1}: {e}")
                                continue
                            
                            # Small delay between pages to be respectful
                            await asyncio.sleep(0.1)
                else:
                    self.logger.error(f"BioRxiv API failed to get total count: {response.status}")
            
        except Exception as e:
            self.logger.error(f"Error in BioRxiv API scraping: {e}")
            raise
        
        self.logger.info(f"✅ BioRxiv API scraping completed: {len(articles):,} articles fetched")
        return articles
    
    async def search(self, search_terms: List[str], start_date: str = None, end_date: str = None, max_articles: int = 100) -> List[Dict[str, Any]]:
        """Search for BioRxiv articles using specific terms over a date range."""
        all_results = []
        if not start_date or not end_date:
            end_date = datetime.now().strftime("%Y-%m-%d")
            start_date = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")
        
        try:
            # For keyword-based search, fetch a much larger number of articles to ensure we don't miss matches
            fetch_limit = 100000  # Fetch up to 100k articles for keyword filtering
            
            self.logger.info(f"🔍 Fetching articles for keyword search from {start_date} to {end_date} (limit: {fetch_limit})")
            articles = await self.scrape(
                start_date=start_date,
                end_date=end_date,
                max_articles=fetch_limit  # Use high limit for fetching
            )
            
            self.logger.info(f"📊 Fetched {len(articles)} articles for keyword filtering")
            
            # Now filter by keywords
            for search_term in search_terms:
                self.logger.info(f"🔑 Filtering for keyword: '{search_term}'")
                filtered_articles = []
                for article in articles:
                    if (search_term.lower() in article.get('title', '').lower() or
                        search_term.lower() in article.get('abstract', '').lower()):
                        filtered_articles.append(article)
                
                self.logger.info(f"✅ Found {len(filtered_articles)} articles matching '{search_term}'")
                all_results.extend(filtered_articles)
            
            # Apply final max_articles limit to the combined results
            if max_articles and len(all_results) > max_articles:
                self.logger.info(f"📊 Limiting results to {max_articles} articles (from {len(all_results)} matches)")
                all_results = all_results[:max_articles]
            
            # Save final batch
            if self.current_batch:
                await self._save_batch(self.current_batch, force=True)
            
        except Exception as e:
            self.logger.error(f"Error searching BioRxiv for '{search_terms}': {e}")
        
        return all_results