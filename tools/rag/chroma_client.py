#!/usr/bin/env python3
"""
Async ChromaDB HTTP Client

Provides async HTTP client for ChromaDB server with concurrency limiting.
Handles connection pooling and error recovery.
"""

import asyncio
import aiohttp
import json
import logging
from typing import Dict, List, Any, Optional, Union
import time
from dataclasses import dataclass

@dataclass
class ChromaConfig:
    """Configuration for ChromaDB client"""
    base_url: str = "http://localhost:8000"
    max_concurrent: int = 32
    timeout: int = 30
    retry_attempts: int = 3
    retry_delay: float = 1.0

class AsyncChromaClient:
    """Async HTTP client for ChromaDB server with concurrency control"""
    
    def __init__(self, config: Optional[ChromaConfig] = None):
        self.config = config or ChromaConfig()
        self.base_url = self.config.base_url.rstrip('/')
        self.semaphore = asyncio.Semaphore(self.config.max_concurrent)
        self.logger = logging.getLogger(__name__)
        self._session: Optional[aiohttp.ClientSession] = None
        self._connector: Optional[aiohttp.TCPConnector] = None
        self._api_version = "v2"  # Default to v2, will be detected
    
    async def __aenter__(self):
        """Async context manager entry"""
        await self._ensure_session()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit"""
        await self.close()
    
    async def _ensure_session(self):
        """Ensure HTTP session is created"""
        if self._session is None or self._session.closed:
            self._connector = aiohttp.TCPConnector(
                limit=self.config.max_concurrent,
                limit_per_host=self.config.max_concurrent,
                ttl_dns_cache=300,
                use_dns_cache=True,
            )
            
            timeout = aiohttp.ClientTimeout(total=self.config.timeout)
            self._session = aiohttp.ClientSession(
                connector=self._connector,
                timeout=timeout,
                headers={"Content-Type": "application/json"}
            )
    
    async def close(self):
        """Close HTTP session and connector"""
        if self._session and not self._session.closed:
            await self._session.close()
        if self._connector:
            await self._connector.close()
    
    async def _make_request(self, method: str, endpoint: str, data: Optional[Dict] = None) -> Dict[str, Any]:
        """Make async HTTP request with concurrency limiting and retries"""
        await self._ensure_session()
        
        async with self.semaphore:
            url = f"{self.base_url}{endpoint}"
            
            for attempt in range(self.config.retry_attempts):
                try:
                    async with self._session.request(method, url, json=data) as response:
                        if response.status == 200:
                            return await response.json()
                        elif response.status == 404:
                            # Collection not found - return empty result
                            return {"documents": [], "metadatas": [], "distances": []}
                        else:
                            error_text = await response.text()
                            raise Exception(f"HTTP {response.status}: {error_text}")
                            
                except asyncio.TimeoutError:
                    self.logger.warning(f"Request timeout (attempt {attempt + 1}/{self.config.retry_attempts})")
                    if attempt < self.config.retry_attempts - 1:
                        await asyncio.sleep(self.config.retry_delay * (2 ** attempt))
                        continue
                    raise
                except Exception as e:
                    self.logger.warning(f"Request failed (attempt {attempt + 1}/{self.config.retry_attempts}): {e}")
                    if attempt < self.config.retry_attempts - 1:
                        await asyncio.sleep(self.config.retry_delay * (2 ** attempt))
                        continue
                    raise
            
            raise Exception("All retry attempts failed")
    
    async def _detect_api_version(self) -> str:
        """Detect which API version the server supports"""
        try:
            # Try v2 first
            await self._make_request("GET", "/api/v2/heartbeat")
            return "v2"
        except Exception:
            try:
                # Try v1 as fallback
                await self._make_request("GET", "/api/v1/heartbeat")
                return "v1"
            except Exception:
                # Default to v2 if detection fails
                return "v2"
    
    async def health_check(self) -> bool:
        """Check if ChromaDB server is healthy"""
        try:
            # Detect API version if not already detected
            if not hasattr(self, '_api_version') or self._api_version is None:
                self._api_version = await self._detect_api_version()
            
            await self._make_request("GET", f"/api/{self._api_version}/heartbeat")
            return True
        except Exception:
            return False
    
    def _get_api_endpoint(self, endpoint: str) -> str:
        """Get the correct API endpoint based on detected version"""
        if not hasattr(self, '_api_version') or self._api_version is None:
            self._api_version = "v2"  # Default
        return f"/api/{self._api_version}{endpoint}"
    
    async def list_collections(self) -> List[Dict[str, Any]]:
        """List all collections - handle subdirectory structure"""
        try:
            response = await self._make_request("GET", self._get_api_endpoint("/collections"))
            return response.get("collections", [])
        except Exception as e:
            # If server doesn't find collections, try to discover them from subdirectories
            self.logger.warning(f"Failed to list collections from server: {e}")
            return []
    
    async def create_collection(self, name: str, metadata: Optional[Dict] = None) -> Dict[str, Any]:
        """Create a new collection"""
        data = {
            "name": name,
            "metadata": metadata or {},
            "get_or_create": True
        }
        return await self._make_request("POST", self._get_api_endpoint("/collections"), data)
    
    async def get_collection(self, name: str) -> Dict[str, Any]:
        """Get collection information"""
        return await self._make_request("GET", self._get_api_endpoint(f"/collections/{name}"))
    
    async def delete_collection(self, name: str) -> Dict[str, Any]:
        """Delete a collection"""
        return await self._make_request("DELETE", self._get_api_endpoint(f"/collections/{name}"))
    
    async def add_to_collection(self, collection_name: str, ids: List[str], 
                              documents: List[str], metadatas: List[Dict], 
                              embeddings: List[List[float]]) -> Dict[str, Any]:
        """Add documents to collection"""
        data = {
            "ids": ids,
            "documents": documents,
            "metadatas": metadatas,
            "embeddings": embeddings
        }
        return await self._make_request("POST", self._get_api_endpoint(f"/collections/{collection_name}/add"), data)
    
    async def query_collection(self, collection_name: str, query_embeddings: List[List[float]], 
                             n_results: int = 10, where: Optional[Dict] = None,
                             include: Optional[List[str]] = None) -> Dict[str, Any]:
        """Query a collection with embeddings"""
        if include is None:
            include = ["documents", "metadatas", "distances"]
            
        data = {
            "query_embeddings": query_embeddings,
            "n_results": n_results,
            "include": include
        }
        
        if where:
            data["where"] = where
            
        return await self._make_request("POST", self._get_api_endpoint(f"/collections/{collection_name}/query"), data)
    
    async def upsert_to_collection(self, collection_name: str, ids: List[str], 
                                 documents: List[str], metadatas: List[Dict], 
                                 embeddings: List[List[float]]) -> Dict[str, Any]:
        """Upsert documents to collection (add or update)"""
        data = {
            "ids": ids,
            "documents": documents,
            "metadatas": metadatas,
            "embeddings": embeddings
        }
        return await self._make_request("POST", self._get_api_endpoint(f"/collections/{collection_name}/upsert"), data)
    
    async def count_collection(self, collection_name: str) -> int:
        """Get document count in collection"""
        response = await self._make_request("GET", self._get_api_endpoint(f"/collections/{collection_name}/count"))
        return response.get("count", 0)
    
    async def get_collection_stats(self, collection_name: str) -> Dict[str, Any]:
        """Get collection statistics"""
        try:
            collection_info = await self.get_collection(collection_name)
            count = await self.count_collection(collection_name)
            
            return {
                "name": collection_name,
                "count": count,
                "metadata": collection_info.get("metadata", {}),
                "created_at": collection_info.get("created_at"),
                "updated_at": collection_info.get("updated_at")
            }
        except Exception as e:
            self.logger.warning(f"Failed to get stats for collection {collection_name}: {e}")
            return {"name": collection_name, "count": 0, "error": str(e)}
