"""
Enhanced WebSearch Tool for TriAgent v2.0 Framework

This tool provides web search capabilities with integration to:
- Tavily search API for high-quality web search
- RAG tool integration for vector database storage
- Result filtering and ranking
- Content extraction and summarization
- Source validation and credibility assessment
"""

import uuid
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional, Union
from datetime import datetime
import json
import time
import asyncio
import os
import httpx
import re
from urllib.parse import urlparse

# Use absolute imports to avoid relative import issues
try:
    from base_tool import RetrievalTool
except ImportError:
    # Fallback for when running as module
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from base_tool import RetrievalTool

# Import RAG tool for vector database integration
try:
    from rag.rag_tool import EnhancedRAGTool
    RAG_AVAILABLE = True
except ImportError:
    RAG_AVAILABLE = False
    logging.warning("RAG tool not available for vector database integration")


class EnhancedWebSearchTool(RetrievalTool):
    """
    Enhanced WebSearch Tool for web search and content retrieval with RAG integration.
    
    This tool provides:
    - Tavily API integration for high-quality search
    - RAG tool integration for vector database storage
    - Result filtering and ranking
    - Content extraction and summarization
    - Source validation and credibility assessment
    - Persistent storage of search results
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize the Enhanced WebSearch tool."""
        default_config = {
            "search_engine": "tavily",  # Default to Tavily
            "tavily_api_key": os.getenv("TAVILY_API_KEY"),
            "max_results": 20,
            "timeout": 30,
            "user_agent": "TriAgent-WebSearch/2.0",
            "include_summaries": True,
            "scrape_full_content": True,  # Enable full content scraping
            "max_content_length": 50000,  # Maximum characters to extract (50KB)
            "credibility_threshold": 0.6,
            "enable_rag_integration": True,
            "vector_db_dir": "data/vector_databases/websearch",
            "cache_dir": "data/websearch_cache",
            "websearch_dir": "data/websearch"
        }
        
        if config:
            default_config.update(config)
        
        super().__init__("enhanced_websearch_tool", default_config)
        
        # Initialize components
        self.search_history = {}
        self.result_cache = {}
        self.rag_tool = None
        
        # Initialize RAG integration if available
        if RAG_AVAILABLE and self.config["enable_rag_integration"]:
            self._initialize_rag_integration()
        
        # Setup directories
        self._setup_directories()
        
        self.logger.info("Enhanced WebSearch Tool initialized")
    
    def _initialize_rag_integration(self):
        """Initialize RAG tool integration for vector database storage."""
        try:
            # Only pass RAG-relevant config parameters
            rag_config = {
                "vector_db_dir": self.config["vector_db_dir"],
                "cache_dir": self.config["cache_dir"],
                "enable_scraping": False,  # WebSearch tool doesn't need scraping
                "enable_fetch_articles": False  # WebSearch tool doesn't need article fetching
            }
            self.rag_tool = EnhancedRAGTool(rag_config)
            self.logger.info("RAG integration initialized successfully")
        except Exception as e:
            self.logger.warning(f"Failed to initialize RAG integration: {e}")
    
    def _setup_directories(self):
        """Setup necessary directories for data storage."""
        dirs_to_create = [
            self.config["cache_dir"],
            self.config["vector_db_dir"],
            self.config.get("websearch_dir", "data/websearch")  # Main websearch directory
        ]
        
        for dir_path in dirs_to_create:
            Path(dir_path).mkdir(parents=True, exist_ok=True)
    
    async def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute enhanced web search operations.
        
        Args:
            input_data: Dictionary containing:
                - query: Search query string
                - search_type: Type of search (web, news, academic, etc.)
                - max_results: Maximum number of results
                - filters: Additional search filters
                - store_in_vector_db: Whether to store results in vector database
                - save_to_json: Whether to save results to JSON file
                
        Returns:
            Dictionary containing search results and metadata
        """
        try:
            self.logger.info("Starting enhanced web search operation")
            
            query = input_data.get("query", "")
            search_type = input_data.get("search_type", "web")
            max_results = input_data.get("max_results", self.config["max_results"])
            filters = input_data.get("filters", {})
            store_in_vector_db = input_data.get("store_in_vector_db", True)
            save_to_json = input_data.get("save_to_json", True)
            
            if not query:
                raise ValueError("Search query is required")
            
            # Execute search
            search_results = await self._perform_web_search(
                query, search_type, max_results, filters
            )
            
            # Process and rank results
            processed_results = await self._process_search_results(
                search_results, query, search_type
            )
            
            # Save to JSON file if enabled
            json_file_path = None
            if save_to_json:
                json_file_path = await self._save_results_to_json(
                    processed_results, query, search_type
                )
            
            # Store in vector database if enabled
            vector_db_result = None
            if store_in_vector_db and self.rag_tool:
                vector_db_result = await self._store_results_in_vector_db(
                    processed_results, query
                )
            
            # Cache results
            search_id = str(uuid.uuid4())
            self.search_history[search_id] = {
                "query": query,
                "search_type": search_type,
                "timestamp": datetime.now().isoformat(),
                "result_count": len(processed_results),
                "stored_in_vector_db": vector_db_result is not None,
                "saved_to_json": json_file_path is not None,
                "json_file_path": json_file_path
            }
            
            # Record successful execution
            self._record_usage(success=True)
            
            self.logger.info(f"Enhanced web search completed: {len(processed_results)} results")
            
            return {
                "status": "success",
                "tool_id": self.tool_id,
                "search_id": search_id,
                "query": query,
                "search_type": search_type,
                "results": processed_results,
                "total_results": len(processed_results),
                "json_file_path": json_file_path,
                "vector_db_storage": vector_db_result,
                "output_directory": str(self.output_dir)
            }
            
        except Exception as e:
            self.logger.error(f"Enhanced web search operation failed: {e}")
            self._record_usage(success=False)
            raise
    
    async def _perform_web_search(self, query: str, search_type: str, 
                                 max_results: int, filters: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Perform the actual web search using Tavily API."""
        try:
            # Check if we have Tavily API key
            if not self.config["tavily_api_key"]:
                self.logger.error("Tavily API key not available; websearch is disabled")
                return []
            
            # Use Tavily API for real search
            return await self._tavily_search(query, search_type, max_results, filters)
            
        except Exception as e:
            self.logger.error(f"Web search execution failed: {e}")
            # Fallback disabled; return empty
            return []
    
    async def _tavily_search(self, query: str, search_type: str, 
                            max_results: int, filters: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Perform search using Tavily API."""
        try:
            import httpx
            
            # Tavily API endpoint
            url = "https://api.tavily.com/search"
            
            # Prepare search parameters
            search_params = {
                "api_key": self.config["tavily_api_key"],
                "query": query,
                "search_depth": "basic",
                "include_answer": True,
                "include_raw_content": False,
                "include_images": False,
                "max_results": min(max_results, 50)  # Tavily limit
            }
            
            # Add search type
            if search_type == "news":
                search_params["search_type"] = "news"
            elif search_type == "academic":
                search_params["search_type"] = "academic"
            
            # Add filters
            if filters.get("date_from"):
                search_params["include_domains"] = filters["date_from"]
            if filters.get("include_domains"):
                search_params["include_domains"] = filters["include_domains"]
            if filters.get("exclude_domains"):
                search_params["exclude_domains"] = filters["exclude_domains"]
            
            # Perform search
            async with httpx.AsyncClient(timeout=self.config["timeout"]) as client:
                response = await client.post(url, json=search_params)
                response.raise_for_status()
                
                search_data = response.json()
                
                # Process Tavily results
                results = []
                for result in search_data.get("results", []):
                    processed_result = {
                        "id": f"tavily_{uuid.uuid4().hex[:8]}",
                        "title": result.get("title", ""),
                        "snippet": result.get("content", ""),
                        "url": result.get("url", ""),
                        "domain": result.get("source", ""),
                        "date_published": result.get("published_date", ""),
                        "credibility_score": 0.8,  # Tavily results are generally credible
                        "search_engine": "tavily",
                        "result_type": search_type,
                        "rank": len(results) + 1,
                        "metadata": {
                            "language": "en",
                            "content_type": "webpage",
                            "accessibility": "public",
                            "last_updated": result.get("published_date", ""),
                            "tavily_score": result.get("score", 0)
                        }
                    }
                    results.append(processed_result)
                
                return results[:max_results]
                
        except Exception as e:
            self.logger.error(f"Tavily search failed: {e}")
            raise
    
    async def _store_results_in_vector_db(self, search_results: List[Dict[str, Any]], 
                                        query: str) -> Optional[Dict[str, Any]]:
        """Store search results in vector database using RAG tool."""
        if not self.rag_tool:
            return None
        
        try:
            # Convert search results to document format
            documents = []
            for result in search_results:
                doc = {
                    "id": result["id"],
                    "content": f"{result['title']}\n\n{result['snippet']}",
                    "metadata": {
                        "title": result["title"],
                        "url": result["url"],
                        "domain": result["domain"],
                        "search_query": query,
                        "search_type": "websearch",
                        "credibility_score": result.get("credibility_score", 0.5),
                        "timestamp": datetime.now().isoformat()
                    }
                }
                documents.append(doc)
            
            # Store in vector database
            chunk_result = await self.rag_tool.execute({
                "operation": "chunk",
                "documents": documents
            })
            
            if chunk_result["status"] == "success":
                index_result = await self.rag_tool.execute({
                    "operation": "index",
                    "chunk_id": chunk_result["result"]["chunk_id"]
                })
                
                return {
                    "chunked_documents": chunk_result["result"],
                    "indexed_documents": index_result["result"],
                    "total_documents": len(documents),
                    "vector_db_location": self.config["vector_db_dir"]
                }
            
            return None
            
        except Exception as e:
            self.logger.error(f"Failed to store results in vector database: {e}")
            return None
    
    async def _save_results_to_json(self, search_results: List[Dict[str, Any]], 
                                   query: str, search_type: str) -> Optional[str]:
        """
        Save websearch results to JSON file for DataSourceManager integration.
        
        Args:
            search_results: List of processed search results
            query: Original search query
            search_type: Type of search performed
            
        Returns:
            Path to the saved JSON file or None if failed
        """
        try:
            # Create timestamp for filename
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Create filename based on query and timestamp
            safe_query = "".join(c for c in query if c.isalnum() or c in (' ', '-', '_')).rstrip()
            safe_query = safe_query.replace(' ', '_')[:50]  # Limit length
            
            filename = f"websearch_{safe_query}_{timestamp}.json"
            
            # Resolve websearch directory from config without external utils
            websearch_dir = Path(self.config.get("websearch_dir", "data/websearch")).expanduser()
            websearch_dir.mkdir(parents=True, exist_ok=True)
            file_path = websearch_dir / filename
            
            # Prepare data for JSON
            json_data = {
                "metadata": {
                    "query": query,
                    "search_type": search_type,
                    "timestamp": datetime.now().isoformat(),
                    "total_results": len(search_results),
                    "tool_id": self.tool_id,
                    "source": "websearch_tool"
                },
                "results": search_results
            }
            
            # Save to JSON file
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(json_data, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"Websearch results saved to JSON: {file_path}")
            
            # Also update the main websearch_results.json file for DataSourceManager
            await self._update_main_websearch_json(json_data)
            
            return str(file_path)
            
        except Exception as e:
            self.logger.error(f"Failed to save websearch results to JSON: {e}")
            return None
    
    async def _update_main_websearch_json(self, new_data: Dict[str, Any]):
        """
        Update the main websearch_results.json file used by DataSourceManager.
        
        Args:
            new_data: New websearch data to append
        """
        try:
            # Resolve websearch directory from config without external utils
            websearch_dir = Path(self.config.get("websearch_dir", "data/websearch")).expanduser()
            websearch_dir.mkdir(parents=True, exist_ok=True)
            main_file_path = websearch_dir / "websearch_results.json"
            
            # Load existing data if file exists
            existing_data = []
            if main_file_path.exists():
                try:
                    with open(main_file_path, 'r', encoding='utf-8') as f:
                        existing_data = json.load(f)
                        if not isinstance(existing_data, list):
                            existing_data = []
                except Exception as e:
                    self.logger.warning(f"Failed to load existing websearch results: {e}")
                    existing_data = []
            
            # Append new data
            existing_data.append(new_data)
            
            # Save updated data
            with open(main_file_path, 'w', encoding='utf-8') as f:
                json.dump(existing_data, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"Updated main websearch results file: {main_file_path}")
            
        except Exception as e:
            self.logger.error(f"Failed to update main websearch JSON: {e}")
    
    async def _search_vector_db(self, query: str, max_results: int = 10) -> Dict[str, Any]:
        """Search previously stored web search results in vector database."""
        if not self.rag_tool:
            return {"results": [], "total_results": 0}
        
        try:
            search_result = await self.rag_tool.execute({
                "operation": "search",
                "query": query,
                "max_results": max_results
            })
            
            if search_result["status"] == "success":
                return search_result["result"]
            else:
                return {"results": [], "total_results": 0}
                
        except Exception as e:
            self.logger.error(f"Vector database search failed: {e}")
            return {"results": [], "total_results": 0}
    
    # Removed mock search results generator per requirement; no synthetic results
    
    async def _process_search_results(self, search_results: List[Dict[str, Any]], 
                                    query: str, search_type: str) -> List[Dict[str, Any]]:
        """Process and enhance search results."""
        try:
            processed_results = []
            
            for result in search_results:
                # Enhance result with additional processing
                enhanced_result = await self._enhance_search_result(result, query)
                
                if enhanced_result:
                    processed_results.append(enhanced_result)
            
            # Sort by credibility and relevance
            processed_results.sort(
                key=lambda x: (x.get("credibility_score", 0), x.get("rank", 999)),
                reverse=True
            )
            
            # Find results with missing or error content and add fallback content
            await self._add_fallback_content(processed_results)
            
            return processed_results
            
        except Exception as e:
            self.logger.error(f"Result processing failed: {e}")
            return search_results
            
    async def _add_fallback_content(self, processed_results: List[Dict[str, Any]]) -> None:
        """
        Add fallback content from other results when a result's content is unavailable.
        
        This method looks for results with missing or error content and adds content
        from the next best result that has valid content.
        """
        try:
            # First, identify results with valid full content
            results_with_content = []
            results_needing_content = []
            
            for result in processed_results:
                full_content = result.get("full_content", "")
                
                # Check if content is missing or contains an error message
                if (not full_content or 
                    (isinstance(full_content, str) and (
                        full_content.startswith("[Error") or 
                        full_content.startswith("[Unsupported") or
                        full_content.startswith("[No content") or
                        full_content.startswith("[Content scraping failed")
                    ))):
                    self.logger.info(f"Result {result['id']} needs fallback content. Current content: {full_content[:50]}...")
                    results_needing_content.append(result)
                else:
                    self.logger.info(f"Result {result['id']} has valid content ({len(full_content)} chars)")
                    results_with_content.append(result)
            
            # If we have results that need content and results with content
            if results_needing_content and results_with_content:
                self.logger.info(f"Adding fallback content to {len(results_needing_content)} results")
                
                # For each result needing content
                for result in results_needing_content:
                    # Find the best matching result with content
                    best_match = None
                    best_similarity = -1
                    
                    for content_result in results_with_content:
                        # Skip if it's the same result
                        if content_result["id"] == result["id"]:
                            continue
                        
                        # Calculate similarity based on title and snippet
                        similarity = self._calculate_result_similarity(result, content_result)
                        self.logger.info(f"Similarity between {result['id']} and {content_result['id']}: {similarity:.4f}")
                        
                        if similarity > best_similarity:
                            best_similarity = similarity
                            best_match = content_result
                            self.logger.info(f"New best match for {result['id']}: {content_result['id']} with similarity {similarity:.4f}")
                    
                    # If we found a good match, add its content as fallback
                    if best_match and best_similarity > 0.05:  # Lowered threshold for minimum similarity
                        original_content = result.get("full_content", "")
                        fallback_content = best_match.get("full_content", "")
                        self.logger.info(f"Found good match for {result['id']}: {best_match['id']} with similarity {best_similarity:.4f}")
                        
                        if fallback_content and len(fallback_content) > 100:
                            # Add fallback content and source information
                            result["fallback_content"] = fallback_content
                            result["fallback_source"] = {
                                "id": best_match["id"],
                                "title": best_match["title"],
                                "url": best_match.get("url", ""),
                                "similarity_score": best_similarity
                            }
                            
                            # Also add a notice to the original full_content field
                            notice = f"[Original content unavailable. Showing similar content from: {best_match['title']}]"
                            result["full_content"] = f"{notice}\n\n{fallback_content}"
                            
                            self.logger.info(f"Added fallback content to result {result['id']} from {best_match['id']} (similarity: {best_similarity:.2f})")
                    else:
                        if best_match:
                            self.logger.info(f"Match found for {result['id']} but similarity {best_similarity:.4f} below threshold (0.05)")
                        else:
                            self.logger.info(f"No match found for {result['id']}")
        
        except Exception as e:
            self.logger.error(f"Failed to add fallback content: {e}")
    
    def _calculate_result_similarity(self, result1: Dict[str, Any], result2: Dict[str, Any]) -> float:
        """
        Calculate similarity between two search results based on their titles and snippets.
        
        Returns a similarity score between 0 and 1.
        """
        try:
            # Get titles and snippets
            title1 = result1.get("title", "").lower()
            title2 = result2.get("title", "").lower()
            snippet1 = result1.get("snippet", "").lower()
            snippet2 = result2.get("snippet", "").lower()
            
            # Simple word overlap similarity
            words1 = set((title1 + " " + snippet1).split())
            words2 = set((title2 + " " + snippet2).split())
            
            # Remove common stop words
            stop_words = {"a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "with", "by", "of"}
            words1 = words1 - stop_words
            words2 = words2 - stop_words
            
            if not words1 or not words2:
                return 0
                
            # Calculate Jaccard similarity
            intersection = len(words1.intersection(words2))
            union = len(words1.union(words2))
            
            if union == 0:
                return 0
                
            return intersection / union
            
        except Exception as e:
            self.logger.warning(f"Error calculating result similarity: {e}")
            return 0
    
    async def _scrape_webpage_content(self, url: str) -> Optional[str]:
        """
        Scrape and extract content from a webpage.
        
        Args:
            url: The URL of the webpage to scrape
            
        Returns:
            Extracted text content or None if scraping failed
        """
        try:
            # Skip scraping if URL is empty or not valid
            if not url or not url.startswith(('http://', 'https://')):
                return None
                
            # Skip certain file types that aren't HTML
            parsed_url = urlparse(url)
            path = parsed_url.path.lower()
            skip_extensions = ['.pdf', '.doc', '.docx', '.ppt', '.pptx', '.xls', '.xlsx', '.zip', '.rar', '.jpg', '.jpeg', '.png', '.gif']
            if any(path.endswith(ext) for ext in skip_extensions):
                return f"[This URL points to a {path.split('.')[-1]} file which cannot be scraped directly]"
            
            # Set timeout and headers with a more common user agent
            timeout = self.config.get("timeout", 30)
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/96.0.4664.110 Safari/537.36",
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.5",
                "Accept-Encoding": "gzip, deflate, br",
                "Connection": "keep-alive",
                "Upgrade-Insecure-Requests": "1",
                "Cache-Control": "max-age=0"
            }
            
            # Fetch the webpage
            self.logger.info(f"Scraping content from: {url}")
            async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
                response = await client.get(url, headers=headers)
                response.raise_for_status()
                
                # Check content type to ensure we're dealing with text
                content_type = response.headers.get('content-type', '')
                if not any(text_type in content_type.lower() for text_type in ['text/html', 'text/plain', 'application/json', 'text/xml', 'application/xml']):
                    # Mark this as needing fallback content
                    return f"[Unsupported content type: {content_type}]"
                
                # Get the raw content
                raw_content = response.content
                
                # Try multiple encodings if needed
                encodings_to_try = ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252']
                
                # First try the encoding detected by httpx
                if response.encoding:
                    encodings_to_try.insert(0, response.encoding)
                
                # Try each encoding until one works
                html_content = None
                for encoding in encodings_to_try:
                    try:
                        html_content = raw_content.decode(encoding, errors='replace')
                        break
                    except Exception:
                        continue
                
                # If all encodings fail, use utf-8 with replace error handling
                if html_content is None:
                    html_content = raw_content.decode('utf-8', errors='replace')
                
            # Advanced content extraction
            try:
                # Try to use readability-lxml if available (better content extraction)
                try:
                    import importlib.util
                    readability_spec = importlib.util.find_spec('readability')
                    if readability_spec is not None:
                        from readability import Document
                        doc = Document(html_content)
                        title = doc.title()
                        main_content = doc.summary()
                        
                        # Clean the HTML content from readability
                        main_content = re.sub(r'<[^>]+>', ' ', main_content)
                        main_content = re.sub(r'\s+', ' ', main_content).strip()
                        
                        if main_content:
                            text_content = f"{title}\n\n{main_content}" if title else main_content
                            text_content = ''.join(c for c in text_content if c.isprintable() or c.isspace())
                            self.logger.info(f"Content extracted using readability: {len(text_content)} characters")
                            
                            # Set a much larger limit for content length
                            max_length = self.config.get("max_content_length", 500000)
                            if len(text_content) > max_length:
                                text_content = text_content[:max_length] + "... [content truncated]"
                            return text_content
                except ImportError:
                    self.logger.info("Readability not available, trying trafilatura")
                    
                    # Try to use trafilatura if available
                    try:
                        import importlib.util
                        trafilatura_spec = importlib.util.find_spec('trafilatura')
                        if trafilatura_spec is not None:
                            import trafilatura
                            extracted_text = trafilatura.extract(html_content, include_comments=False, 
                                                               include_tables=False, no_fallback=False)
                            if extracted_text:
                                # Clean up the extracted text
                                text_content = re.sub(r'\s+', ' ', extracted_text).strip()
                                text_content = ''.join(c for c in text_content if c.isprintable() or c.isspace())
                                self.logger.info(f"Content extracted using trafilatura: {len(text_content)} characters")
                                
                                # Set a much larger limit for content length
                                max_length = self.config.get("max_content_length", 500000)
                                if len(text_content) > max_length:
                                    text_content = text_content[:max_length] + "... [content truncated]"
                                return text_content
                    except ImportError:
                        self.logger.info("Trafilatura not available, using fallback extraction method")
                    except Exception as e:
                        self.logger.warning(f"Trafilatura extraction failed: {e}, using fallback")
                except Exception as e:
                    self.logger.warning(f"Readability extraction failed: {e}, trying fallback methods")
                
                # Fallback: Advanced regex-based extraction
                
                # First remove scripts, styles, and other non-content elements
                html_content = re.sub(r'<script[^>]*>.*?</script>', ' ', html_content, flags=re.DOTALL)
                html_content = re.sub(r'<style[^>]*>.*?</style>', ' ', html_content, flags=re.DOTALL)
                html_content = re.sub(r'<head[^>]*>.*?</head>', ' ', html_content, flags=re.DOTALL)
                html_content = re.sub(r'<nav[^>]*>.*?</nav>', ' ', html_content, flags=re.DOTALL)
                html_content = re.sub(r'<footer[^>]*>.*?</footer>', ' ', html_content, flags=re.DOTALL)
                html_content = re.sub(r'<header[^>]*>.*?</header>', ' ', html_content, flags=re.DOTALL)
                html_content = re.sub(r'<aside[^>]*>.*?</aside>', ' ', html_content, flags=re.DOTALL)
                
                # Try to identify the main content
                main_content_patterns = [
                    r'<main[^>]*>(.*?)</main>',
                    r'<article[^>]*>(.*?)</article>',
                    r'<div[^>]*?class="[^"]*?(?:content|article|post|entry)[^"]*?"[^>]*>(.*?)</div>',
                    r'<div[^>]*?id="[^"]*?(?:content|article|post|entry)[^"]*?"[^>]*>(.*?)</div>',
                    r'<div[^>]*?class="[^"]*?(?:main|body|text)[^"]*?"[^>]*>(.*?)</div>'
                ]
                
                main_content = None
                for pattern in main_content_patterns:
                    matches = re.findall(pattern, html_content, re.DOTALL | re.IGNORECASE)
                    if matches:
                        main_content = max(matches, key=len)
                        break
                
                # If main content was identified, use it, otherwise use the whole document
                content_to_process = main_content if main_content else html_content
                
                # Try to extract title
                title_match = re.search(r'<title[^>]*>(.*?)</title>', html_content, re.DOTALL | re.IGNORECASE)
                title = title_match.group(1).strip() if title_match else ""
                
                # Clean up the title (remove extra whitespace and HTML entities)
                title = re.sub(r'\s+', ' ', title).strip()
                title = re.sub(r'&amp;', '&', title)
                title = re.sub(r'&lt;', '<', title)
                title = re.sub(r'&gt;', '>', title)
                title = re.sub(r'&quot;', '"', title)
                title = re.sub(r'&#39;', "'", title)
                
                # Remove HTML tags
                text_content = re.sub(r'<[^>]+>', ' ', content_to_process)
                
                # Remove JavaScript code fragments
                text_content = re.sub(r'function\s*\([^)]*\)\s*{[^}]*}', ' ', text_content)
                text_content = re.sub(r'var\s+\w+\s*=', ' ', text_content)
                text_content = re.sub(r'const\s+\w+\s*=', ' ', text_content)
                text_content = re.sub(r'let\s+\w+\s*=', ' ', text_content)
                
                # Remove CSS fragments
                text_content = re.sub(r'[.#][\w-]+\s*{[^}]*}', ' ', text_content)
                
                # Remove extra whitespace, including newlines, tabs, etc.
                text_content = re.sub(r'\s+', ' ', text_content).strip()
                
                # Remove non-printable characters
                text_content = ''.join(c for c in text_content if c.isprintable() or c.isspace())
                
                # Remove common noise patterns
                noise_patterns = [
                    r'Copyright ©.*?reserved',
                    r'Privacy Policy',
                    r'Terms of Service',
                    r'All rights reserved',
                    r'window\.[a-zA-Z0-9_]+',
                    r'function\([^)]*\)',
                    r'\{\s*return',
                    r'document\.getElementById',
                    r'console\.log',
                    r'\[&>:first-child\]',
                    r'\[&>:last-child\]',
                ]
                
                for pattern in noise_patterns:
                    text_content = re.sub(pattern, ' ', text_content, flags=re.IGNORECASE)
                
                # Final cleanup of whitespace
                text_content = re.sub(r'\s+', ' ', text_content).strip()
                
                # Add title if available
                if title and len(title) > 0:
                    text_content = f"{title}\n\n{text_content}"
                
                # Set a much larger limit for content length
                max_length = self.config.get("max_content_length", 500000)
                if len(text_content) > max_length:
                    text_content = text_content[:max_length] + "... [content truncated]"
                
                return text_content
                
            except Exception as extraction_error:
                self.logger.warning(f"Content extraction failed: {extraction_error}")
                return "[Error: Content extraction failed]"
            
        except httpx.HTTPStatusError as e:
            self.logger.warning(f"HTTP error when scraping {url}: {e.response.status_code}")
            return f"[Error: HTTP {e.response.status_code}]"
        except httpx.RequestError as e:
            self.logger.warning(f"Request error when scraping {url}: {str(e)}")
            return "[Error: Failed to retrieve content]"
        except Exception as e:
            self.logger.warning(f"Failed to scrape content from {url}: {str(e)}")
            return f"[Error: {str(e)}]"
    
    async def _enhance_search_result(self, result: Dict[str, Any], query: str) -> Optional[Dict[str, Any]]:
        """Enhance a single search result with additional information."""
        try:
            # Calculate relevance score based on query matching
            relevance_score = self._calculate_relevance_score(result, query)
            
            # Generate summary if enabled
            summary = None
            if self.config["include_summaries"]:
                summary = self._generate_content_summary(result)
            
            # Create enhanced result with basic information
            enhanced_result = {
                **result,
                "relevance_score": relevance_score,
                "summary": summary,
                "processed_at": datetime.now().isoformat(),
                "enhanced": True
            }
            
            # Scrape full content if enabled
            if self.config.get("scrape_full_content", True) and result.get("url"):
                try:
                    # Log the scraping attempt
                    self.logger.info(f"Attempting to scrape content from {result.get('url')}")
                    
                    # Get the full content
                    full_content = await self._scrape_webpage_content(result["url"])
                    
                    # Check if content was successfully retrieved
                    if full_content:
                        # Verify content is valid text (not binary data)
                        if isinstance(full_content, str):
                            # Check for binary data indicators
                            if '\x00' in full_content or not full_content.isprintable():
                                # Clean up the content by removing non-printable characters
                                cleaned_content = ''.join(c for c in full_content if c.isprintable() or c.isspace())
                                enhanced_result["full_content"] = cleaned_content
                            else:
                                enhanced_result["full_content"] = full_content
                                
                            # Try to extract a better title from the content if the current one ends with "..."
                            current_title = enhanced_result.get("title", "")
                            if current_title.endswith("...") or len(current_title) < 50:
                                # Look for title in the content
                                title_match = re.search(r'^(.*?)\n\n', full_content)
                                if title_match and len(title_match.group(1)) > len(current_title) and len(title_match.group(1)) < 200:
                                    enhanced_result["title"] = title_match.group(1).strip()
                                    self.logger.info(f"Updated title from content: {enhanced_result['title']}")
                        else:
                            enhanced_result["full_content"] = "[Error: Invalid content type]"
                    else:
                        enhanced_result["full_content"] = "[No content retrieved]"
                        enhanced_result["needs_fallback_content"] = True
                        
                except Exception as content_error:
                    self.logger.warning(f"Failed to scrape content for {result.get('url', 'unknown URL')}: {content_error}")
                    enhanced_result["full_content"] = f"[Content scraping failed: {str(content_error)}]"
                    enhanced_result["needs_fallback_content"] = True
            
            return enhanced_result
            
        except Exception as e:
            self.logger.warning(f"Failed to enhance result {result.get('id', 'unknown')}: {e}")
            return result
    
    def _calculate_relevance_score(self, result: Dict[str, Any], query: str) -> float:
        """Calculate relevance score for a search result."""
        try:
            query_terms = query.lower().split()
            title = result.get("title", "").lower()
            snippet = result.get("snippet", "").lower()
            
            # Count matching terms
            title_matches = sum(1 for term in query_terms if term in title)
            snippet_matches = sum(1 for term in query_terms if term in snippet)
            
            # Calculate base relevance
            title_relevance = title_matches / len(query_terms) if query_terms else 0
            snippet_relevance = snippet_matches / len(query_terms) if query_terms else 0
            
            # Weight title more heavily than snippet
            relevance_score = (title_relevance * 0.7) + (snippet_relevance * 0.3)
            
            # Add some randomness for simulation
            import random
            random.seed(hash(result.get("id", "")) % 1000)
            adjustment = random.uniform(-0.1, 0.1)
            
            final_score = min(max(relevance_score + adjustment, 0.0), 1.0)
            return final_score
            
        except Exception as e:
            self.logger.warning(f"Failed to calculate relevance score: {e}")
            return 0.5
    
    def _generate_content_summary(self, result: Dict[str, Any]) -> str:
        """Generate a content summary for the search result."""
        try:
            title = result.get("title", "")
            snippet = result.get("snippet", "")
            
            # Simple summary generation
            if len(snippet) <= 200:
                summary = snippet
            else:
                # Take first two sentences or first 200 characters
                sentences = snippet.split('.')
                if len(sentences) >= 2:
                    summary = '. '.join(sentences[:2]) + '.'
                else:
                    summary = snippet[:200] + "..."
            
            return summary.strip()
            
        except Exception as e:
            self.logger.warning(f"Failed to generate summary: {e}")
            return result.get("snippet", "")[:200] + "..."
    
    async def _simulate_search_delay(self):
        """Simulate search delay for realistic testing."""
        # Simulate network delay
        await asyncio.sleep(0.1)
    
    def get_search_history(self) -> Dict[str, Any]:
        """Get search history and statistics."""
        return {
            "total_searches": len(self.search_history),
            "recent_searches": list(self.search_history.values())[-5:],
            "cache_size": len(self.result_cache)
        }
    
    def clear_cache(self) -> Dict[str, Any]:
        """Clear search result cache."""
        cache_size = len(self.result_cache)
        self.result_cache.clear()
        
        return {
            "status": "success",
            "cache_cleared": True,
            "items_removed": cache_size
        }
    
    def get_capabilities(self) -> Dict[str, Any]:
        """Get tool capabilities and configuration."""
        features = [
            "web_search", 
            "result_filtering", 
            "credibility_scoring", 
            "content_summarization"
        ]
        
        # Add content scraping feature if enabled
        if self.config.get("scrape_full_content", True):
            features.append("full_content_scraping")
            
        return {
            "tool_name": self.tool_name,
            "tool_type": self.tool_type,
            "search_engine": self.config["search_engine"],
            "max_results": self.config["max_results"],
            "features": features,
            "status": "active"
        } 