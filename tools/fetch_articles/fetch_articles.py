#!/usr/bin/env python3
"""
Enhanced Full Text Article Fetcher for TriAgent Framework
Downloads full text articles using paperscraper library with robust error handling and structured output
"""

import json
import os
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Union, TypedDict
import logging
import asyncio
import aiohttp
from urllib.parse import urlparse

# Load environment variables from .env file
try:
    from dotenv import load_dotenv
    # Check if .env is already loaded
    if not os.getenv('ENV_LOADED'):
        # Use portable path utilities
        from utils.path_utils import get_env_file
        env_path = get_env_file()
        if env_path.exists():
            load_dotenv(env_path)
            print(f"✅ Loaded environment variables from {env_path}")
            os.environ['ENV_LOADED'] = 'true'
        else:
            print(f"⚠️  .env file not found at {env_path}")
    else:
        print("✅ Environment variables already loaded")
except ImportError:
    print("⚠️  python-dotenv not available, environment variables may not be loaded")

# Import paperscraper modules lazily
PAPERSCRAPER_AVAILABLE = None
_pdf_module = None
_save_pdf_from_dump_func = None

def _ensure_paperscraper():
    """Ensure paperscraper is initialized (lazy loading)."""
    global PAPERSCRAPER_AVAILABLE, _pdf_module, _save_pdf_from_dump_func
    
    if PAPERSCRAPER_AVAILABLE is None:
        try:
            from paperscraper import pdf
            from paperscraper.pdf import save_pdf_from_dump
            PAPERSCRAPER_AVAILABLE = True
            _pdf_module = pdf
            _save_pdf_from_dump_func = save_pdf_from_dump
        except ImportError as e:
            PAPERSCRAPER_AVAILABLE = False
            _pdf_module = None
            _save_pdf_from_dump_func = None
            print(f"Warning: paperscraper not available: {e}")
    
    return PAPERSCRAPER_AVAILABLE


class ArticleResult(TypedDict):
    """Individual article result structure"""
    fetch_id: str
    doi: str
    title: str
    url: str
    full_text: str
    pdf_path: str
    downloaded_at: str
    status: str
    error_message: Optional[str]
    metadata: Dict[str, Any]


class FetchResponse(TypedDict):
    """Complete fetch response structure"""
    fetch_id: str
    query_type: str
    timestamp: str
    total_requests: int
    successful_fetches: int
    failed_fetches: int
    results: List[ArticleResult]
    summary: str
    metadata: Dict[str, Any]


class FullTextDownloader:
    """Enhanced full text article downloader using paperscraper library."""
    
    def __init__(self, output_dir: str = "data/fetched_full_text"):
        """Initialize full text downloader."""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.INFO)
        
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
        
        # Check paperscraper availability
        if not _ensure_paperscraper():
            self.logger.error("paperscraper library is not available")
            raise ImportError("paperscraper library is required but not installed")
        
        self.logger.info("Enhanced full text downloader initialized successfully")
    
    def save_fetch_results(self, fetch_response: FetchResponse) -> str:
        """
        Save fetch results to JSON file with UUID-based naming
        
        Args:
            fetch_response: The complete fetch response to save
            
        Returns:
            str: Path to the saved JSON file
        """
        try:
            # Create filename with timestamp and UUID
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"article_fetch_{timestamp}_{fetch_response['fetch_id']}.json"
            filepath = self.output_dir / filename
            
            # Save to JSON file
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(fetch_response, f, indent=2, ensure_ascii=False)
            
            print(f"Fetch results saved to: {filepath}")
            return str(filepath)
            
        except Exception as e:
            print(f"Error saving fetch results: {e}")
            return ""
    
    def fetch_article_by_doi(self, doi: str) -> ArticleResult:
        """Fetch full text for a single DOI with enhanced error handling."""
        fetch_id = str(uuid.uuid4())
        timestamp = datetime.now().isoformat()
        
        try:
            self.logger.info(f"Fetching full text for DOI: {doi}")
            
            # Validate DOI format
            if not doi or not doi.strip():
                return ArticleResult(
                    fetch_id=fetch_id,
                    doi=doi,
                    title="",
                    url="",
                    full_text="",
                    pdf_path="",
                    downloaded_at=timestamp,
                    status="failed",
                    error_message="Empty or invalid DOI",
                    metadata={}
                )
            
            doi = doi.strip()
            
            # Create temporary dump file for this DOI
            temp_dump_file = self.output_dir / f"temp_dump_{doi.replace('/', '_')}.jsonl"
            
            # Create a single article entry for the DOI
            article_data = {
                "doi": doi,
                "title": f"Article with DOI: {doi}",
                "url": f"https://doi.org/{doi}"
            }
            
            # Write to temporary dump file
            with open(temp_dump_file, 'w', encoding='utf-8') as f:
                f.write(json.dumps(article_data) + '\n')
            
            # Download PDF using paperscraper
            pdf_dir = self.output_dir / "pdfs"
            pdf_dir.mkdir(exist_ok=True)
            
            try:
                # Use paperscraper to download PDF
                _save_pdf_from_dump_func(
                    str(temp_dump_file),
                    pdf_path=str(pdf_dir),
                    key_to_save='doi'
                )
                
                # Check if PDF was downloaded (look for any PDF with this DOI pattern)
                pdf_pattern = f"{doi.replace('/', '_')}*.pdf"
                matching_pdfs = list(pdf_dir.glob(pdf_pattern))
                
                if matching_pdfs:
                    # Use the most recent PDF file
                    pdf_file = max(matching_pdfs, key=lambda x: x.stat().st_mtime)
                    self.logger.info(f"PDF downloaded successfully: {pdf_file}")
                    
                    # Extract text from PDF
                    full_text = self._extract_text_from_pdf(pdf_file)
                    
                    # Create result
                    result = ArticleResult(
                        fetch_id=fetch_id,
                        doi=doi,
                        title=article_data["title"],
                        url=article_data["url"],
                        full_text=full_text,
                        pdf_path=str(pdf_file),
                        downloaded_at=timestamp,
                        status="success",
                        error_message=None,
                        metadata={
                            "pdf_size_bytes": pdf_file.stat().st_size,
                            "full_text_length": len(full_text),
                            "fetch_tool": "paperscraper"
                        }
                    )
                    
                    return result
                else:
                    self.logger.warning(f"PDF not found for DOI: {doi}")
                    return ArticleResult(
                        fetch_id=fetch_id,
                        doi=doi,
                        title=article_data["title"],
                        url=article_data["url"],
                        full_text="",
                        pdf_path="",
                        downloaded_at=timestamp,
                        status="failed",
                        error_message="PDF not found after download attempt",
                        metadata={}
                    )
                    
            except Exception as e:
                self.logger.error(f"Error downloading PDF for DOI {doi}: {e}")
                return ArticleResult(
                    fetch_id=fetch_id,
                    doi=doi,
                    title=article_data["title"],
                    url=article_data["url"],
                    full_text="",
                    pdf_path="",
                    downloaded_at=timestamp,
                    status="failed",
                    error_message=str(e),
                    metadata={}
                )
            finally:
                # Clean up temporary file
                if temp_dump_file.exists():
                    temp_dump_file.unlink()
                    
        except Exception as e:
            self.logger.error(f"Error processing DOI {doi}: {e}")
            return ArticleResult(
                fetch_id=fetch_id,
                doi=doi,
                title="",
                url="",
                full_text="",
                pdf_path="",
                downloaded_at=timestamp,
                status="failed",
                error_message=str(e),
                metadata={}
            )
    
    def fetch_articles_by_dois(self, dois: List[str], max_attempts: int = 3, retry_delay_seconds: float = 1.0) -> FetchResponse:
        """Fetch full text for multiple DOIs with comprehensive tracking.

        Retries each DOI up to max_attempts times with a delay between attempts.
        """
        fetch_id = str(uuid.uuid4())
        timestamp = datetime.now().isoformat()
        
        try:
            self.logger.info(f"Starting batch fetch for {len(dois)} DOIs")
            
            results = []
            successful_fetches = 0
            failed_fetches = 0
            
            for i, doi in enumerate(dois, 1):
                self.logger.info(f"Processing DOI {i}/{len(dois)}: {doi}")

                # Retry loop per DOI
                attempt = 1
                result = None  # type: ignore[assignment]
                while attempt <= max_attempts:
                    result = self.fetch_article_by_doi(doi)
                    if result["status"] == "success":
                        if attempt > 1:
                            self.logger.info(f"DOI {doi} succeeded on attempt {attempt}/{max_attempts}")
                        break
                    else:
                        self.logger.warning(f"DOI {doi} attempt {attempt}/{max_attempts} failed: {result.get('error_message', 'unknown')}" )
                        if attempt < max_attempts:
                            import time as _time
                            _time.sleep(retry_delay_seconds)
                        attempt += 1

                # If all attempts failed, result holds last failure
                results.append(result)
                
                if result["status"] == "success":
                    successful_fetches += 1
                else:
                    failed_fetches += 1
                
                # Small delay between downloads to be respectful
                import time
                time.sleep(1)
            
            # Create summary
            summary = f"Fetched {successful_fetches}/{len(dois)} articles successfully"
            
            # Create complete response
            fetch_response = FetchResponse(
                fetch_id=fetch_id,
                query_type="doi_batch",
                timestamp=timestamp,
                total_requests=len(dois),
                successful_fetches=successful_fetches,
                failed_fetches=failed_fetches,
                results=results,
                summary=summary,
                metadata={
                    "fetch_tool": "paperscraper",
                    "dois_requested": dois,
                    "success_rate": f"{successful_fetches/len(dois)*100:.1f}%" if dois else "0%"
                }
            )
            
            # Save results
            saved_filepath = self.save_fetch_results(fetch_response)
            
            self.logger.info(f"Batch fetch completed: {successful_fetches}/{len(dois)} DOIs processed successfully")
            return fetch_response
            
        except Exception as e:
            self.logger.error(f"Error during batch fetch: {e}")
            return FetchResponse(
                fetch_id=fetch_id,
                query_type="doi_batch",
                timestamp=timestamp,
                total_requests=len(dois),
                successful_fetches=0,
                failed_fetches=len(dois),
                results=[],
                summary=f"Batch fetch failed: {str(e)}",
                metadata={"error": str(e)}
            )
    
    def fetch_article_from_metadata(self, article_data: Dict[str, Any]) -> ArticleResult:
        """Fetch full text for an article using its metadata."""
        fetch_id = str(uuid.uuid4())
        timestamp = datetime.now().isoformat()
        
        try:
            doi = article_data.get('doi', '')
            if not doi:
                return ArticleResult(
                    fetch_id=fetch_id,
                    doi="",
                    title=article_data.get('title', ''),
                    url=article_data.get('url', ''),
                    full_text="",
                    pdf_path="",
                    downloaded_at=timestamp,
                    status="failed",
                    error_message="No DOI found in article data",
                    metadata={}
                )
            
            self.logger.info(f"Fetching full text for article: {article_data.get('title', 'Unknown')}")
            
            # Create temporary dump file
            temp_dump_file = self.output_dir / f"temp_dump_{doi.replace('/', '_')}.jsonl"
            
            # Write article data to temporary dump file
            with open(temp_dump_file, 'w', encoding='utf-8') as f:
                f.write(json.dumps(article_data) + '\n')
            
            # Download PDF using paperscraper
            pdf_dir = self.output_dir / "pdfs"
            pdf_dir.mkdir(exist_ok=True)
            
            try:
                # Use paperscraper to download PDF
                _save_pdf_from_dump_func(
                    str(temp_dump_file),
                    pdf_path=str(pdf_dir),
                    key_to_save='doi'
                )
                
                # Check if PDF was downloaded
                pdf_pattern = f"{doi.replace('/', '_')}*.pdf"
                matching_pdfs = list(pdf_dir.glob(pdf_pattern))
                
                if matching_pdfs:
                    # Use the most recent PDF file
                    pdf_file = max(matching_pdfs, key=lambda x: x.stat().st_mtime)
                    self.logger.info(f"PDF downloaded successfully: {pdf_file}")
                    
                    # Extract text from PDF
                    full_text = self._extract_text_from_pdf(pdf_file)
                    
                    # Create result with original article data + full text
                    result = ArticleResult(
                        fetch_id=fetch_id,
                        doi=doi,
                        title=article_data.get('title', ''),
                        url=article_data.get('url', ''),
                        full_text=full_text,
                        pdf_path=str(pdf_file),
                        downloaded_at=timestamp,
                        status="success",
                        error_message=None,
                        metadata={
                            "original_metadata": article_data,
                            "pdf_size_bytes": pdf_file.stat().st_size,
                            "full_text_length": len(full_text),
                            "fetch_tool": "paperscraper"
                        }
                    )
                    
                    return result
                else:
                    self.logger.warning(f"PDF not found for DOI: {doi}")
                    return ArticleResult(
                        fetch_id=fetch_id,
                        doi=doi,
                        title=article_data.get('title', ''),
                        url=article_data.get('url', ''),
                        full_text="",
                        pdf_path="",
                        downloaded_at=timestamp,
                        status="failed",
                        error_message="PDF not found after download attempt",
                        metadata={"original_metadata": article_data}
                    )
                    
            except Exception as e:
                self.logger.error(f"Error downloading PDF for DOI {doi}: {e}")
                return ArticleResult(
                    fetch_id=fetch_id,
                    doi=doi,
                    title=article_data.get('title', ''),
                    url=article_data.get('url', ''),
                    full_text="",
                    pdf_path="",
                    downloaded_at=timestamp,
                    status="failed",
                    error_message=str(e),
                    metadata={"original_metadata": article_data}
                )
            finally:
                # Clean up temporary file
                if temp_dump_file.exists():
                    temp_dump_file.unlink()
                    
        except Exception as e:
            self.logger.error(f"Error processing article: {e}")
            return ArticleResult(
                fetch_id=fetch_id,
                doi=article_data.get('doi', ''),
                title=article_data.get('title', ''),
                url=article_data.get('url', ''),
                full_text="",
                pdf_path="",
                downloaded_at=timestamp,
                status="failed",
                error_message=str(e),
                metadata={"original_metadata": article_data}
            )
    
    def fetch_articles_from_metadata(self, articles: List[Dict[str, Any]]) -> FetchResponse:
        """Fetch full text for multiple articles using their metadata."""
        fetch_id = str(uuid.uuid4())
        timestamp = datetime.now().isoformat()
        
        try:
            self.logger.info(f"Starting batch fetch for {len(articles)} articles")
            
            results = []
            successful_fetches = 0
            failed_fetches = 0
            
            for i, article in enumerate(articles, 1):
                self.logger.info(f"Processing article {i}/{len(articles)}: {article.get('title', 'Unknown')}")
                
                result = self.fetch_article_from_metadata(article)
                results.append(result)
                
                if result["status"] == "success":
                    successful_fetches += 1
                else:
                    failed_fetches += 1
                
                # Small delay between downloads
                import time
                time.sleep(1)
            
            # Create summary
            summary = f"Fetched {successful_fetches}/{len(articles)} articles successfully"
            
            # Create complete response
            fetch_response = FetchResponse(
                fetch_id=fetch_id,
                query_type="metadata_batch",
                timestamp=timestamp,
                total_requests=len(articles),
                successful_fetches=successful_fetches,
                failed_fetches=failed_fetches,
                results=results,
                summary=summary,
                metadata={
                    "fetch_tool": "paperscraper",
                    "articles_requested": len(articles),
                    "success_rate": f"{successful_fetches/len(articles)*100:.1f}%" if articles else "0%"
                }
            )
            
            # Save results
            saved_filepath = self.save_fetch_results(fetch_response)
            
            self.logger.info(f"Batch fetch completed: {successful_fetches}/{len(articles)} articles processed successfully")
            return fetch_response
            
        except Exception as e:
            self.logger.error(f"Error during batch fetch: {e}")
            return FetchResponse(
                fetch_id=fetch_id,
                query_type="metadata_batch",
                timestamp=timestamp,
                total_requests=len(articles),
                successful_fetches=0,
                failed_fetches=len(articles),
                results=[],
                summary=f"Batch fetch failed: {str(e)}",
                metadata={"error": str(e)}
            )
    
    def _extract_text_from_pdf(self, pdf_file: Path) -> str:
        """Extract text content from PDF file with enhanced error handling."""
        try:
            import PyPDF2
            import fitz  # PyMuPDF
            
            # Try PyMuPDF first (better text extraction)
            try:
                doc = fitz.open(str(pdf_file))
                text = ""
                for page in doc:
                    text += page.get_text()
                doc.close()
                return text.strip()
            except ImportError:
                self.logger.warning("PyMuPDF not available, trying PyPDF2")
            
            # Fallback to PyPDF2
            try:
                with open(pdf_file, 'rb') as file:
                    pdf_reader = PyPDF2.PdfReader(file)
                    text = ""
                    for page in pdf_reader.pages:
                        text += page.extract_text()
                    return text.strip()
            except ImportError:
                self.logger.warning("PyPDF2 not available, returning empty text")
                return ""
                
        except Exception as e:
            self.logger.error(f"Error extracting text from PDF {pdf_file}: {e}")
            return ""
    
    def load_articles_from_json(self, json_file: str) -> List[Dict[str, Any]]:
        """Load articles from JSON file with enhanced error handling."""
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Handle both single article and list of articles
            if isinstance(data, dict):
                return [data]
            elif isinstance(data, list):
                return data
            else:
                self.logger.error(f"Invalid JSON format in {json_file}")
                return []
                
        except Exception as e:
            self.logger.error(f"Error loading JSON file {json_file}: {e}")
            return []


# Backward compatibility functions
def download_full_text_from_doi(doi: str, output_file: str = None) -> Optional[Dict[str, Any]]:
    """Backward compatibility function for single DOI download."""
    downloader = FullTextDownloader()
    result = downloader.fetch_article_by_doi(doi)
    
    if result["status"] == "success":
        # Convert to old format for compatibility
        old_format = {
            "doi": result["doi"],
            "title": result["title"],
            "url": result["url"],
            "full_text": result["full_text"],
            "pdf_path": result["pdf_path"],
            "downloaded_at": result["downloaded_at"]
        }
        
        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(old_format, f, indent=2, ensure_ascii=False)
        
        return old_format
    else:
        return None


def download_full_text_from_dois(dois: List[str], output_file: str = None) -> List[Dict[str, Any]]:
    """Backward compatibility function for multiple DOI download."""
    downloader = FullTextDownloader()
    response = downloader.fetch_articles_by_dois(dois)
    
    # Convert to old format for compatibility
    old_format_results = []
    for result in response["results"]:
        if result["status"] == "success":
            old_format = {
                "doi": result["doi"],
                "title": result["title"],
                "url": result["url"],
                "full_text": result["full_text"],
                "pdf_path": result["pdf_path"],
                "downloaded_at": result["downloaded_at"]
            }
            old_format_results.append(old_format)
    
    if output_file and old_format_results:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(old_format_results, f, indent=2, ensure_ascii=False)
    
    return old_format_results


if __name__ == "__main__":
    # Test the enhanced full text downloader
    print("🧪 Testing Enhanced Full Text Downloader")
    print("=" * 50)
    
    downloader = FullTextDownloader()
    
    # Test with a sample DOI
    test_doi = "10.1101/000679"
    print(f"Testing with DOI: {test_doi}")
    
    result = downloader.fetch_article_by_doi(test_doi)
    print(f"Status: {result['status']}")
    print(f"Full text length: {len(result.get('full_text', ''))} characters")
    
    if result['status'] == 'success':
        print("✅ Test completed successfully!")
    else:
        print(f"❌ Test failed: {result.get('error_message', 'Unknown error')}") 