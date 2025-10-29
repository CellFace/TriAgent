#!/usr/bin/env python3
"""
RAG Server Manager

Manages ChromaDB server lifecycle and provides client access for RAG operations.
Implements single writer, multiple readers pattern to avoid concurrency issues.
"""

import asyncio
import logging
from pathlib import Path
from typing import Dict, Any, Optional, List
import os
import atexit

# Handle both relative and absolute imports
try:
    from .chroma_server import ChromaDBServer
    from .chroma_client import AsyncChromaClient, ChromaConfig
except ImportError:
    # Fallback for when run as subprocess
    import sys
    sys.path.append(str(Path(__file__).parent))
    from chroma_server import ChromaDBServer
    from chroma_client import AsyncChromaClient, ChromaConfig

class RAGServerManager:
    """Manages ChromaDB server lifecycle and provides client access"""
    
    def __init__(self, data_dir: str, port: int = 8000, host: str = "0.0.0.0", 
                 max_concurrent: int = 32):
        self.data_dir = Path(data_dir)
        self.port = port
        self.host = host
        self.max_concurrent = max_concurrent
        
        # Use the main vector databases directory as the server data directory
        # This allows the server to access all existing collections
        self.server_data_dir = self.data_dir
        
        self.server = ChromaDBServer(str(self.server_data_dir), port, host)
        self.client: Optional[AsyncChromaClient] = None
        self.logger = logging.getLogger(__name__)
        self._is_running = False
        self._client_lock = asyncio.Lock()
        
        # Register cleanup
        atexit.register(self.stop)
    
    async def start_server(self) -> bool:
        """Start ChromaDB server and initialize client"""
        try:
            if self._is_running:
                self.logger.info("RAG server already running")
                return True
            
            self.logger.info("Starting RAG server...")
            
            # Start ChromaDB server
            if not self.server.start():
                self.logger.error("Failed to start ChromaDB server")
                return False
            
            # Initialize async client
            await self._initialize_client()
            
            self._is_running = True
            self.logger.info(f"RAG server started successfully on {self.host}:{self.port}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to start RAG server: {e}")
            await self.stop_server()
            return False
    
    async def _initialize_client(self):
        """Initialize the async ChromaDB client"""
        try:
            config = ChromaConfig(
                base_url=f"http://{self.host}:{self.port}",
                max_concurrent=self.max_concurrent,
                timeout=30,
                retry_attempts=3
            )
            
            self.client = AsyncChromaClient(config)
            await self.client._ensure_session()
            
            # Test connection
            if await self.client.health_check():
                self.logger.info("ChromaDB client initialized successfully")
            else:
                raise Exception("Health check failed")
                
        except Exception as e:
            self.logger.error(f"Failed to initialize ChromaDB client: {e}")
            raise
    
    async def stop_server(self):
        """Stop ChromaDB server and cleanup client"""
        try:
            if self.client:
                await self.client.close()
                self.client = None
            
            if self._is_running:
                self.server.stop()
                self._is_running = False
                self.logger.info("RAG server stopped")
                
        except Exception as e:
            self.logger.error(f"Error stopping RAG server: {e}")
    
    def stop(self):
        """Synchronous stop method for cleanup"""
        try:
            if self._is_running:
                self.server.stop()
                self._is_running = False
        except Exception as e:
            self.logger.error(f"Error in synchronous stop: {e}")
    
    async def get_client(self) -> Optional[AsyncChromaClient]:
        """Get the async client for making requests"""
        async with self._client_lock:
            if not self._is_running or not self.client:
                await self.start_server()
            return self.client
    
    def is_healthy(self) -> bool:
        """Check if server is healthy"""
        return self._is_running and self.server.is_healthy()
    
    async def get_server_status(self) -> Dict[str, Any]:
        """Get comprehensive server status"""
        status = self.server.get_status()
        
        if self.client:
            try:
                health_check = await self.client.health_check()
                status["client_healthy"] = health_check
                
                if health_check:
                    collections = await self.client.list_collections()
                    status["collections"] = [col["name"] for col in collections]
                else:
                    status["collections"] = []
            except Exception as e:
                status["client_error"] = str(e)
                status["collections"] = []
        else:
            status["client_healthy"] = False
            status["collections"] = []
        
        return status
    
    async def ensure_collection_exists(self, collection_name: str, metadata: Optional[Dict] = None) -> bool:
        """Ensure a collection exists, create if it doesn't"""
        try:
            client = await self.get_client()
            if not client:
                return False
            
            # Try to get collection first
            try:
                await client.get_collection(collection_name)
                return True
            except Exception:
                # Collection doesn't exist, create it
                await client.create_collection(collection_name, metadata)
                self.logger.info(f"Created collection: {collection_name}")
                return True
                
        except Exception as e:
            self.logger.error(f"Failed to ensure collection {collection_name} exists: {e}")
            return False
    
    async def batch_query(self, queries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Execute multiple queries concurrently"""
        if not queries:
            return []
        
        client = await self.get_client()
        if not client:
            raise Exception("ChromaDB client not available")
        
        # Execute queries concurrently
        tasks = []
        for query_data in queries:
            task = self._execute_single_query(client, query_data)
            tasks.append(task)
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Handle exceptions
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                self.logger.error(f"Query {i} failed: {result}")
                processed_results.append({"error": str(result), "query_index": i})
            else:
                processed_results.append(result)
        
        return processed_results
    
    async def _execute_single_query(self, client: AsyncChromaClient, query_data: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a single query"""
        collection_name = query_data["collection_name"]
        query_embeddings = query_data["query_embeddings"]
        n_results = query_data.get("n_results", 10)
        where = query_data.get("where")
        include = query_data.get("include", ["documents", "metadatas", "distances"])
        
        result = await client.query_collection(
            collection_name=collection_name,
            query_embeddings=query_embeddings,
            n_results=n_results,
            where=where,
            include=include
        )
        
        return {
            "collection_name": collection_name,
            "result": result,
            "query_embeddings_count": len(query_embeddings)
        }
    
    async def batch_add(self, collection_name: str, batch_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Add multiple documents to collection in batches"""
        if not batch_data:
            return {"added_count": 0, "errors": []}
        
        client = await self.get_client()
        if not client:
            raise Exception("ChromaDB client not available")
        
        # Ensure collection exists
        await self.ensure_collection_exists(collection_name)
        
        # Process in batches to avoid memory issues
        batch_size = 1000
        total_added = 0
        errors = []
        
        for i in range(0, len(batch_data), batch_size):
            batch = batch_data[i:i + batch_size]
            
            try:
                # Extract data from batch
                ids = [item["id"] for item in batch]
                documents = [item["document"] for item in batch]
                metadatas = [item["metadata"] for item in batch]
                embeddings = [item["embedding"] for item in batch]
                
                await client.add_to_collection(
                    collection_name=collection_name,
                    ids=ids,
                    documents=documents,
                    metadatas=metadatas,
                    embeddings=embeddings
                )
                
                total_added += len(batch)
                self.logger.debug(f"Added batch {i//batch_size + 1}: {len(batch)} documents")
                
            except Exception as e:
                error_msg = f"Batch {i//batch_size + 1} failed: {e}"
                self.logger.error(error_msg)
                errors.append(error_msg)
        
        return {
            "added_count": total_added,
            "total_requested": len(batch_data),
            "errors": errors
        }
