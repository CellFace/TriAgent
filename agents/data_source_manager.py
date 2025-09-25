"""
Data Source Manager for TriAgent Framework

This module provides comprehensive management of all data sources:
- Scraped literature (BioRxiv/MedRxiv)
- External resources (PDFs, documents)
- Fetched full-text articles
- WebSearch results
- Vector database initialization and management
"""

import asyncio
import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Set
from datetime import datetime

from .base_agent import BaseAgent, AgentConfig


class DataSourceStatus:
    """Status information for a data source."""
    
    def __init__(self, source_name: str, source_type: str):
        self.source_name = source_name
        self.source_type = source_type
        self.json_exists = False
        self.json_path = ""
        self.json_size = 0
        self.json_article_count = 0
        self.vector_db_exists = False
        self.vector_db_name = ""
        self.vector_db_document_count = 0
        self.last_updated = None
        self.status = "unknown"
        self.recommendations = []
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert status to dictionary."""
        return {
            "source_name": self.source_name,
            "source_type": self.source_type,
            "json_exists": self.json_exists,
            "json_path": self.json_path,
            "json_size": self.json_size,
            "json_article_count": self.json_article_count,
            "vector_db_exists": self.vector_db_exists,
            "vector_db_name": self.vector_db_name,
            "vector_db_document_count": self.vector_db_document_count,
            "last_updated": self.last_updated,
            "status": self.status,
            "recommendations": self.recommendations
        }


class DataSourceManager(BaseAgent):
    """
    Comprehensive data source manager for TriAgent framework.
    
    This class handles:
    1. Initialization and checking of all data sources
    2. Automatic chunking and indexing of available data
    3. Vector database management and validation
    4. Data source health monitoring
    """
    
    def __init__(self, config: Optional[AgentConfig] = None):
        """Initialize the data source manager."""
        default_config = AgentConfig(
            model_name="anthropic:claude-sonnet-4-20250514",
            temperature=0.0,
            system_prompt="You are a data source manager for the TriAgent research framework.",
            tools=[],
            memory_enabled=True,
            output_dir="data/output"
        )
        
        if config:
            # Merge with default config
            for key, value in config.items():
                if key in default_config:
                    default_config[key] = value
        
        super().__init__("data_source_manager", default_config)
        
        # Data source configurations
        self.data_sources = {
            "scraped_literature": {
                "biorxiv": {
                    "json_path": "data/scraping/scraped/biorxiv/biorxiv.json",
                    "vector_db_name": "biorxiv_vector_db",
                    "source_type": "scraped_literature",
                    "description": "BioRxiv preprint articles"
                },
                "medrxiv": {
                    "json_path": "data/scraping/scraped/medrxiv/medrxiv.json",
                    "vector_db_name": "medrxiv_vector_db",
                    "source_type": "scraped_literature",
                    "description": "MedRxiv preprint articles"
                }
            },
            "external_resources": {
                "external_pdfs": {
                    "json_path": "data/external_resources/external_resources.json",
                    "vector_db_name": "external_resources_vector_db",
                    "source_type": "external_resources",
                    "description": "External PDF documents and resources"
                }
            },
            "fetched_articles": {
                "full_text_articles": {
                    "json_path": "data/fetched_full_text/fetched_articles.json",
                    "vector_db_name": "fetched_articles_vector_db",
                    "source_type": "fetched_articles",
                    "description": "Full-text articles fetched by DOI"
                }
            },
            "websearch_results": {
                "websearch_cache": {
                    "json_path": "data/websearch/websearch_results.json",
                    "vector_db_name": "websearch_vector_db",
                    "source_type": "websearch_results",
                    "description": "Cached web search results"
                }
            }
        }
        
        # Vector database names for easy access
        self.vector_db_names = set()
        for category in self.data_sources.values():
            for source in category.values():
                self.vector_db_names.add(source["vector_db_name"])
        
        self.logger.info(f"Data Source Manager initialized with {len(self.vector_db_names)} vector databases")
    
    async def initialize_all_data_sources(self, rag_tool=None) -> Dict[str, Any]:
        """
        Initialize and check all data sources.
        
        Args:
            rag_tool: RAG tool instance for chunking and indexing
            
        Returns:
            Dictionary with initialization results for all data sources
        """
        try:
            self.logger.info("🚀 Starting comprehensive data source initialization...")
            
            # Store RAG tool for use in indexing
            self.rag_tool = rag_tool
            
            # Initialize results
            initialization_results = {
                "timestamp": datetime.now().isoformat(),
                "total_sources": 0,
                "sources_checked": 0,
                "sources_ready": 0,
                "sources_needing_indexing": 0,
                "sources_needing_scraping": 0,
                "errors": [],
                "source_details": {}
            }
            
            # Check each data source category
            for category_name, category_sources in self.data_sources.items():
                self.logger.info(f"📁 Checking category: {category_name}")
                
                for source_name, source_config in category_sources.items():
                    self.logger.info(f"  🔍 Checking source: {source_name}")
                    
                    # Check source status
                    source_status = await self._check_data_source_status(source_name, source_config)
                    
                    # Store status
                    initialization_results["source_details"][source_name] = source_status.to_dict()
                    initialization_results["total_sources"] += 1
                    initialization_results["sources_checked"] += 1
                    
                    # Categorize status
                    if source_status.status == "ready":
                        initialization_results["sources_ready"] += 1
                    elif source_status.status == "needs_indexing":
                        initialization_results["sources_needing_indexing"] += 1
                    elif source_status.status == "needs_scraping":
                        initialization_results["sources_needing_scraping"] += 1
                    
                    # Handle indexing if needed
                    if source_status.status == "needs_indexing":
                        await self._index_data_source(source_name, source_config)
                    
                    # Handle scraping if needed
                    elif source_status.status == "needs_scraping":
                        await self._scrape_data_source(source_name, source_config)
            
            # Final validation
            await self._validate_all_vector_databases()
            
            self.logger.info(f"✅ Data source initialization completed:")
            self.logger.info(f"   - Total sources: {initialization_results['total_sources']}")
            self.logger.info(f"   - Ready: {initialization_results['sources_ready']}")
            self.logger.info(f"   - Indexed: {initialization_results['sources_needing_indexing']}")
            self.logger.info(f"   - Scraped: {initialization_results['sources_needing_scraping']}")
            
            return initialization_results
            
        except Exception as e:
            self.logger.error(f"Data source initialization failed: {e}")
            initialization_results["errors"].append(str(e))
            return initialization_results
    
    async def _check_data_source_status(self, source_name: str, source_config: Dict[str, Any]) -> DataSourceStatus:
        """
        Check the status of a specific data source.
        
        Args:
            source_name: Name of the data source
            source_config: Configuration for the data source
            
        Returns:
            DataSourceStatus object with current status
        """
        try:
            # Create status object
            status = DataSourceStatus(source_name, source_config["source_type"])
            
            # Check JSON file
            json_path = Path(source_config["json_path"])
            if json_path.exists():
                status.json_exists = True
                status.json_path = str(json_path)
                status.json_size = json_path.stat().st_size
                
                # Count articles in JSON
                try:
                    with open(json_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        if isinstance(data, list):
                            status.json_article_count = len(data)
                        elif isinstance(data, dict):
                            status.json_article_count = 1
                        else:
                            status.json_article_count = 0
                except Exception as e:
                    self.logger.warning(f"Failed to read JSON for {source_name}: {e}")
                    status.json_article_count = 0
            else:
                status.json_exists = False
                status.json_path = str(json_path)
                status.json_size = 0
                status.json_article_count = 0
            
            # Check vector database
            vector_db_name = source_config["vector_db_name"]
            status.vector_db_name = vector_db_name
            
            if self.rag_tool:
                vector_db_exists = await self._check_vector_db_exists(vector_db_name)
                status.vector_db_exists = vector_db_exists
                
                if vector_db_exists:
                    # Get document count
                    doc_count = await self._get_vector_db_document_count(vector_db_name)
                    status.vector_db_document_count = doc_count
                else:
                    status.vector_db_document_count = 0
            else:
                status.vector_db_exists = False
                status.vector_db_document_count = 0
            
            # Determine overall status
            if status.json_exists and status.vector_db_exists and status.vector_db_document_count > 0:
                status.status = "ready"
                status.recommendations.append("Source is ready for use")
            elif status.json_exists and not status.vector_db_exists:
                status.status = "needs_indexing"
                status.recommendations.append("JSON exists but needs indexing")
            elif status.json_exists and status.vector_db_exists and status.vector_db_document_count == 0:
                status.status = "needs_indexing"
                status.recommendations.append("Vector database exists but is empty")
            elif not status.json_exists:
                status.status = "needs_scraping"
                status.recommendations.append("No JSON data available")
            else:
                status.status = "unknown"
                status.recommendations.append("Status unclear")
            
            # Set last updated
            if status.json_exists:
                status.last_updated = datetime.fromtimestamp(json_path.stat().st_mtime).isoformat()
            
            return status
            
        except Exception as e:
            self.logger.error(f"Failed to check status for {source_name}: {e}")
            status = DataSourceStatus(source_name, source_config.get("source_type", "unknown"))
            status.status = "error"
            status.recommendations.append(f"Error checking status: {str(e)}")
            return status
    
    async def _check_vector_db_exists(self, vector_db_name: str) -> bool:
        """
        Check if a vector database exists and has content.
        
        Args:
            vector_db_name: Name of the vector database
            
        Returns:
            True if vector database exists and has content
        """
        try:
            if not self.rag_tool:
                return False
            
            # Try to search the vector database to see if it has content
            search_result = await self.rag_tool.execute({
                "operation": "search",
                "query": "test query",
                "vector_db_name": vector_db_name,
                "max_results": 1,
                "context": {"test": True}
            })
            
            if search_result and search_result.get("status") == "success":
                documents = search_result.get("result", {}).get("documents", [])
                return len(documents) > 0
            
            return False
            
        except Exception as e:
            self.logger.warning(f"Failed to check vector database {vector_db_name}: {e}")
            return False
    
    async def _get_vector_db_document_count(self, vector_db_name: str) -> int:
        """
        Get the number of documents in a vector database.
        
        Args:
            vector_db_name: Name of the vector database
            
        Returns:
            Number of documents in the database
        """
        try:
            if not self.rag_tool:
                return 0
            
            # Try to search with a large limit to count documents
            search_result = await self.rag_tool.execute({
                "operation": "search",
                "query": "test query",
                "vector_db_name": vector_db_name,
                "max_results": 1000,  # Large limit to count documents
                "context": {"test": True, "count_only": True}
            })
            
            if search_result and search_result.get("status") == "success":
                documents = search_result.get("result", {}).get("documents", [])
                return len(documents)
            
            return 0
            
        except Exception as e:
            self.logger.warning(f"Failed to get document count for {vector_db_name}: {e}")
            return 0
    
    async def _index_data_source(self, source_name: str, source_config: Dict[str, Any]):
        """
        Index a data source into its vector database.
        
        Args:
            source_name: Name of the data source
            source_config: Configuration for the data source
        """
        try:
            self.logger.info(f"📚 Indexing data source: {source_name}")
            
            if not self.rag_tool:
                self.logger.warning("RAG tool not available for indexing")
                return
            
            json_path = Path(source_config["json_path"])
            if not json_path.exists():
                self.logger.warning(f"JSON file not found for {source_name}: {json_path}")
                return
            
            # Load JSON data
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            if not data:
                self.logger.warning(f"No data found in {json_path}")
                return
            
            # Convert to documents for RAG processing
            documents = self._convert_data_to_documents(data, source_name, source_config)
            
            if documents:
                # Chunk the documents
                chunk_result = await self.rag_tool.execute({
                    "operation": "chunk",
                    "documents": documents,
                    "context": {"source": source_name, "operation": "index_data_source"}
                })
                
                if chunk_result and chunk_result.get("status") == "success":
                    # Index the chunks
                    index_result = await self.rag_tool.execute({
                        "operation": "index",
                        "chunked_documents": chunk_result.get("result", {}).get("chunks", []),
                        "vector_db_name": source_config["vector_db_name"],
                        "context": {"source": source_name, "operation": "index_data_source"}
                    })
                    
                    if index_result and index_result.get("status") == "success":
                        self.logger.info(f"✅ Successfully indexed {len(documents)} documents for {source_name}")
                    else:
                        self.logger.warning(f"Failed to index {source_name}")
                else:
                    self.logger.warning(f"Failed to chunk {source_name}")
            
        except Exception as e:
            self.logger.error(f"Failed to index {source_name}: {e}")
    
    def _convert_data_to_documents(self, data: Any, source_name: str, source_config: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Convert data to RAG-compatible documents.
        
        Args:
            data: Raw data from JSON file
            source_name: Name of the data source
            source_config: Configuration for the data source
            
        Returns:
            List of documents ready for RAG processing
        """
        try:
            documents = []
            
            if isinstance(data, list):
                # Handle list of articles/documents
                for item in data[:100]:  # Limit to first 100 for performance
                    if isinstance(item, dict):
                        doc = self._convert_item_to_document(item, source_name, source_config)
                        if doc:
                            documents.append(doc)
            
            elif isinstance(data, dict):
                # Handle single document
                doc = self._convert_item_to_document(data, source_name, source_config)
                if doc:
                    documents.append(doc)
            
            return documents
            
        except Exception as e:
            self.logger.error(f"Failed to convert data to documents for {source_name}: {e}")
            return []
    
    def _convert_item_to_document(self, item: Dict[str, Any], source_name: str, source_config: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Convert a single item to a RAG document.
        
        Args:
            item: Single data item
            source_name: Name of the data source
            source_config: Configuration for the data source
            
        Returns:
            RAG document or None if conversion fails
        """
        try:
            # Handle different data source types
            if source_config["source_type"] == "external_resources":
                return self._convert_external_resource_to_document(item, source_name, source_config)
            elif source_config["source_type"] == "fetched_articles":
                return self._convert_fetched_article_to_document(item, source_name, source_config)
            elif source_config["source_type"] == "websearch_results":
                return self._convert_websearch_result_to_document(item, source_name, source_config)
            else:
                # Default conversion for scraped literature
                return self._convert_scraped_literature_to_document(item, source_name, source_config)
            
        except Exception as e:
            self.logger.warning(f"Failed to convert item for {source_name}: {e}")
            return None
    
    def _convert_external_resource_to_document(self, item: Dict[str, Any], source_name: str, source_config: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Convert external resource (PDF, DOCX, etc.) to RAG document."""
        try:
            # Check if item has file path information
            file_path = item.get("file_path") or item.get("pdf_path") or item.get("document_path")
            
            if file_path:
                # File-based resource - extract text content
                return {
                    "title": item.get("title", f"{source_name} Document"),
                    "content": {
                        "file_path": file_path,
                        "file_type": Path(file_path).suffix.lower()
                    },
                    "source": source_name,
                    "source_type": source_config["source_type"],
                    "metadata": {
                        **item,
                        "file_size": Path(file_path).stat().st_size if Path(file_path).exists() else 0,
                        "file_type": Path(file_path).suffix.lower()
                    }
                }
            else:
                # Text-based resource
                content = item.get("content") or item.get("text") or item.get("abstract", "")
                if not content:
                    return None
                
                return {
                    "title": item.get("title", f"{source_name} Document"),
                    "content": content,
                    "source": source_name,
                    "source_type": source_config["source_type"],
                    "metadata": item
                }
                
        except Exception as e:
            self.logger.warning(f"Failed to convert external resource for {source_name}: {e}")
            return None
    
    def _convert_fetched_article_to_document(self, item: Dict[str, Any], source_name: str, source_config: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Convert fetched article to RAG document."""
        try:
            # Check if item has full text content
            full_text = item.get("full_text") or item.get("content") or item.get("text", "")
            
            if not full_text:
                # Try to get content from file path
                file_path = item.get("pdf_path") or item.get("file_path")
                if file_path:
                    return {
                        "title": item.get("title", f"{source_name} Article"),
                        "content": {
                            "file_path": file_path,
                            "file_type": Path(file_path).suffix.lower()
                        },
                        "source": source_name,
                        "source_type": source_config["source_type"],
                        "metadata": {
                            **item,
                            "doi": item.get("doi", ""),
                            "publication_date": item.get("publication_date", ""),
                            "file_size": Path(file_path).stat().st_size if Path(file_path).exists() else 0
                        }
                    }
                else:
                    return None
            
            return {
                "title": item.get("title", f"{source_name} Article"),
                "content": full_text,
                "source": source_name,
                "source_type": source_config["source_type"],
                "metadata": {
                    **item,
                    "doi": item.get("doi", ""),
                    "publication_date": item.get("publication_date", ""),
                    "content_length": len(full_text)
                }
            }
            
        except Exception as e:
            self.logger.warning(f"Failed to convert fetched article for {source_name}: {e}")
            return None
    
    def _convert_websearch_result_to_document(self, item: Dict[str, Any], source_name: str, source_config: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Convert websearch result to RAG document."""
        try:
            # Handle websearch results structure
            if "results" in item:
                # This is a websearch metadata item, extract individual results
                documents = []
                for result in item.get("results", []):
                    doc = self._convert_websearch_result_to_document(result, source_name, source_config)
                    if doc:
                        documents.append(doc)
                return documents
            else:
                # Individual websearch result
                title = item.get("title", "")
                snippet = item.get("snippet") or item.get("content", "")
                
                if not title and not snippet:
                    return None
                
                content = f"{title}\n\n{snippet}" if title and snippet else (title or snippet)
                
                return {
                    "title": title or f"{source_name} Result",
                    "content": content,
                    "source": source_name,
                    "source_type": source_config["source_type"],
                    "metadata": {
                        **item,
                        "url": item.get("url", ""),
                        "domain": item.get("domain", ""),
                        "credibility_score": item.get("credibility_score", 0.5),
                        "search_query": item.get("search_query", "")
                    }
                }
                
        except Exception as e:
            self.logger.warning(f"Failed to convert websearch result for {source_name}: {e}")
            return None
    
    def _convert_scraped_literature_to_document(self, item: Dict[str, Any], source_name: str, source_config: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Convert scraped literature item to RAG document."""
        try:
            # Extract common fields
            title = item.get("title", f"{source_name} Document")
            content = item.get("abstract", item.get("content", item.get("text", "")))
            
            if not content:
                return None
            
            # Create document
            doc = {
                "title": title,
                "content": content,
                "source": source_name,
                "source_type": source_config["source_type"],
                "metadata": item
            }
            
            # Add source-specific fields
            if "url" in item:
                doc["url"] = item["url"]
            if "doi" in item:
                doc["doi"] = item["doi"]
            if "publication_date" in item:
                doc["publication_date"] = item["publication_date"]
            
            return doc
            
        except Exception as e:
            self.logger.warning(f"Failed to convert scraped literature for {source_name}: {e}")
            return None
    
    async def _scrape_data_source(self, source_name: str, source_config: Dict[str, Any]):
        """
        Scrape data for a source that needs it.
        
        Args:
            source_name: Name of the data source
            source_config: Configuration for the data source
        """
        try:
            self.logger.info(f"🔍 Scraping data for source: {source_name}")
            
            # This would integrate with the existing scrapers
            # For now, we'll just log that scraping is needed
            self.logger.info(f"Scraping needed for {source_name} - would integrate with existing scrapers")
            
        except Exception as e:
            self.logger.error(f"Failed to scrape {source_name}: {e}")
    
    async def _validate_all_vector_databases(self):
        """
        Validate that all vector databases are working correctly.
        """
        try:
            self.logger.info("🔍 Validating all vector databases...")
            
            validation_results = {}
            
            for vector_db_name in self.vector_db_names:
                try:
                    # Test search
                    if self.rag_tool:
                        search_result = await self.rag_tool.execute({
                            "operation": "search",
                            "query": "test validation",
                            "vector_db_name": vector_db_name,
                            "max_results": 1,
                            "context": {"test": True, "validation": True}
                        })
                        
                        if search_result and search_result.get("status") == "success":
                            validation_results[vector_db_name] = "valid"
                        else:
                            validation_results[vector_db_name] = "invalid"
                    else:
                        validation_results[vector_db_name] = "no_rag_tool"
                        
                except Exception as e:
                    validation_results[vector_db_name] = f"error: {str(e)}"
            
            self.logger.info(f"Vector database validation results: {validation_results}")
            
        except Exception as e:
            self.logger.error(f"Vector database validation failed: {e}")
    
    async def get_data_source_summary(self) -> Dict[str, Any]:
        """
        Get a summary of all data sources.
        
        Returns:
            Dictionary with summary information
        """
        try:
            summary = {
                "timestamp": datetime.now().isoformat(),
                "total_sources": len(self.vector_db_names),
                "source_categories": {},
                "overall_status": "unknown"
            }
            
            # Check each category
            for category_name, category_sources in self.data_sources.items():
                category_summary = {
                    "sources": len(category_sources),
                    "ready": 0,
                    "needs_indexing": 0,
                    "needs_scraping": 0,
                    "errors": 0
                }
                
                for source_name, source_config in category_sources.items():
                    status = await self._check_data_source_status(source_name, source_config)
                    
                    if status.status == "ready":
                        category_summary["ready"] += 1
                    elif status.status == "needs_indexing":
                        category_summary["needs_indexing"] += 1
                    elif status.status == "needs_scraping":
                        category_summary["needs_scraping"] += 1
                    elif status.status == "error":
                        category_summary["errors"] += 1
                
                summary["source_categories"][category_name] = category_summary
            
            # Determine overall status
            total_ready = sum(cat["ready"] for cat in summary["source_categories"].values())
            total_sources = summary["total_sources"]
            
            if total_ready == total_sources:
                summary["overall_status"] = "all_ready"
            elif total_ready > total_sources * 0.5:
                summary["overall_status"] = "mostly_ready"
            elif total_ready > 0:
                summary["overall_status"] = "partially_ready"
            else:
                summary["overall_status"] = "none_ready"
            
            return summary
            
        except Exception as e:
            self.logger.error(f"Failed to get data source summary: {e}")
            return {"error": str(e)}
    
    def get_available_vector_databases(self) -> Set[str]:
        """
        Get the set of available vector database names.
        
        Returns:
            Set of vector database names
        """
        return self.vector_db_names.copy()
    
    async def ensure_data_source_ready(self, source_name: str) -> bool:
        """
        Ensure a specific data source is ready for use.
        
        Args:
            source_name: Name of the data source to ensure is ready
            
        Returns:
            True if source is ready, False otherwise
        """
        try:
            # Find the source configuration
            source_config = None
            for category in self.data_sources.values():
                if source_name in category:
                    source_config = category[source_name]
                    break
            
            if not source_config:
                self.logger.warning(f"Unknown data source: {source_name}")
                return False
            
            # Check status
            status = await self._check_data_source_status(source_name, source_config)
            
            if status.status == "ready":
                return True
            elif status.status == "needs_indexing":
                await self._index_data_source(source_name, source_config)
                # Check again after indexing
                new_status = await self._check_data_source_status(source_name, source_config)
                return new_status.status == "ready"
            elif status.status == "needs_scraping":
                await self._scrape_data_source(source_name, source_config)
                # This would need to be implemented based on the scraping workflow
                return False
            
            return False
            
        except Exception as e:
            self.logger.error(f"Failed to ensure {source_name} is ready: {e}")
            return False
    
    async def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process data source management requests.
        
        Args:
            input_data: Dictionary containing the request type and parameters
            
        Returns:
            Dictionary containing the results of the operation
        """
        try:
            operation = input_data.get("operation", "unknown")
            
            if operation == "initialize":
                # Initialize all data sources
                rag_tool = input_data.get("rag_tool")
                results = await self.initialize_all_data_sources(rag_tool)
                return {
                    "status": "success",
                    "operation": "initialize",
                    "results": results
                }
            
            elif operation == "check_status":
                # Check status of specific data source
                source_name = input_data.get("source_name")
                if source_name:
                    source_config = None
                    for category in self.data_sources.values():
                        if source_name in category:
                            source_config = category[source_name]
                            break
                    
                    if source_config:
                        status = await self._check_data_source_status(source_name, source_config)
                        return {
                            "status": "success",
                            "operation": "check_status",
                            "source_name": source_name,
                            "status_info": status.to_dict()
                        }
                    else:
                        return {
                            "status": "error",
                            "operation": "check_status",
                            "error": f"Unknown source: {source_name}"
                        }
                else:
                    return {
                        "status": "error",
                        "operation": "check_status",
                        "error": "source_name is required"
                    }
            
            elif operation == "get_summary":
                # Get summary of all data sources
                summary = await self.get_data_source_summary()
                return {
                    "status": "success",
                    "operation": "get_summary",
                    "summary": summary
                }
            
            elif operation == "ensure_ready":
                # Ensure a specific data source is ready
                source_name = input_data.get("source_name")
                if source_name:
                    is_ready = await self.ensure_data_source_ready(source_name)
                    return {
                        "status": "success",
                        "operation": "ensure_ready",
                        "source_name": source_name,
                        "is_ready": is_ready
                    }
                else:
                    return {
                        "status": "error",
                        "operation": "ensure_ready",
                        "error": "source_name is required"
                    }
            
            else:
                return {
                    "status": "error",
                    "operation": operation,
                    "error": f"Unknown operation: {operation}"
                }
                
        except Exception as e:
            self.logger.error(f"Process operation failed: {e}")
            return {
                "status": "error",
                "operation": input_data.get("operation", "unknown"),
                "error": str(e)
            } 