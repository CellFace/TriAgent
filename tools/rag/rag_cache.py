#!/usr/bin/env python3
"""
RAG Cache Layer

Provides Redis-based caching for RAG queries to reduce database load.
Implements query result caching with configurable TTL.
"""

import asyncio
import hashlib
import json
import logging
import pickle
from typing import Dict, Any, Optional, List, Union
from dataclasses import dataclass
import time

try:
    import redis.asyncio as redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False

@dataclass
class CacheConfig:
    """Configuration for RAG cache"""
    redis_url: str = "redis://localhost:6379"
    default_ttl: int = 300  # 5 minutes
    max_ttl: int = 3600     # 1 hour
    key_prefix: str = "rag"
    compression: bool = True
    fallback_to_memory: bool = True

class MemoryCache:
    """In-memory fallback cache when Redis is not available"""
    
    def __init__(self, max_size: int = 1000):
        self.cache: Dict[str, Dict[str, Any]] = {}
        self.max_size = max_size
        self.access_times: Dict[str, float] = {}
    
    def _cleanup_expired(self):
        """Remove expired entries"""
        current_time = time.time()
        expired_keys = [
            key for key, data in self.cache.items()
            if current_time > data.get("expires_at", 0)
        ]
        for key in expired_keys:
            self.cache.pop(key, None)
            self.access_times.pop(key, None)
    
    def _evict_lru(self):
        """Evict least recently used entries"""
        if len(self.cache) >= self.max_size:
            # Sort by access time and remove oldest
            sorted_items = sorted(self.access_times.items(), key=lambda x: x[1])
            for key, _ in sorted_items[:len(self.cache) - self.max_size + 1]:
                self.cache.pop(key, None)
                self.access_times.pop(key, None)
    
    async def get(self, key: str) -> Optional[Any]:
        """Get value from cache"""
        self._cleanup_expired()
        
        if key in self.cache:
            data = self.cache[key]
            if time.time() <= data.get("expires_at", 0):
                self.access_times[key] = time.time()
                return data["value"]
            else:
                # Expired
                self.cache.pop(key, None)
                self.access_times.pop(key, None)
        
        return None
    
    async def set(self, key: str, value: Any, ttl: int) -> bool:
        """Set value in cache with TTL"""
        self._cleanup_expired()
        self._evict_lru()
        
        expires_at = time.time() + ttl
        self.cache[key] = {
            "value": value,
            "expires_at": expires_at
        }
        self.access_times[key] = time.time()
        return True
    
    async def delete(self, key: str) -> bool:
        """Delete key from cache"""
        existed = key in self.cache
        self.cache.pop(key, None)
        self.access_times.pop(key, None)
        return existed
    
    async def clear(self):
        """Clear all cache entries"""
        self.cache.clear()
        self.access_times.clear()

class RAGCache:
    """Redis-based cache for RAG queries with memory fallback"""
    
    def __init__(self, config: Optional[CacheConfig] = None):
        self.config = config or CacheConfig()
        self.logger = logging.getLogger(__name__)
        
        # Initialize Redis client
        self.redis_client: Optional[redis.Redis] = None
        self.memory_cache: Optional[MemoryCache] = None
        
        # Connection status
        self._redis_connected = False
        self._connection_lock = asyncio.Lock()
    
    async def connect(self) -> bool:
        """Connect to Redis cache"""
        if not REDIS_AVAILABLE:
            self.logger.warning("Redis not available, using memory cache")
            self.memory_cache = MemoryCache()
            return True
        
        async with self._connection_lock:
            if self._redis_connected:
                return True
            
            try:
                self.redis_client = redis.from_url(
                    self.config.redis_url,
                    decode_responses=False,  # We'll handle encoding ourselves
                    socket_connect_timeout=5,
                    socket_timeout=5,
                    retry_on_timeout=True,
                    health_check_interval=30
                )
                
                # Test connection
                await self.redis_client.ping()
                self._redis_connected = True
                self.logger.info("Connected to Redis cache")
                return True
                
            except Exception as e:
                self.logger.warning(f"Redis connection failed: {e}")
                self._redis_connected = False
                
                # Fallback to memory cache
                if self.config.fallback_to_memory:
                    self.memory_cache = MemoryCache()
                    self.logger.info("Using memory cache as fallback")
                    return True
                
                return False
    
    async def disconnect(self):
        """Disconnect from Redis"""
        if self.redis_client:
            await self.redis_client.close()
            self._redis_connected = False
    
    def _get_cache_key(self, query: str, collection: str, k: int, 
                      additional_params: Optional[Dict] = None) -> str:
        """Generate cache key for query"""
        # Create deterministic key from query parameters
        key_data = {
            "query": query,
            "collection": collection,
            "k": k
        }
        
        if additional_params:
            key_data.update(additional_params)
        
        # Sort keys for consistent hashing
        key_str = json.dumps(key_data, sort_keys=True)
        hash_key = hashlib.md5(key_str.encode()).hexdigest()
        
        return f"{self.config.key_prefix}:{hash_key}"
    
    def _serialize_value(self, value: Any) -> bytes:
        """Serialize value for storage"""
        if self.config.compression:
            return pickle.dumps(value)
        else:
            return json.dumps(value).encode('utf-8')
    
    def _deserialize_value(self, data: bytes) -> Any:
        """Deserialize value from storage"""
        try:
            if self.config.compression:
                return pickle.loads(data)
            else:
                return json.loads(data.decode('utf-8'))
        except Exception as e:
            self.logger.warning(f"Deserialization failed: {e}")
            return None
    
    async def get_cached_results(self, query: str, collection: str, k: int,
                               additional_params: Optional[Dict] = None) -> Optional[List[Dict[str, Any]]]:
        """Get cached results for query"""
        await self.connect()
        
        cache_key = self._get_cache_key(query, collection, k, additional_params)
        
        try:
            if self._redis_connected and self.redis_client:
                data = await self.redis_client.get(cache_key)
                if data:
                    result = self._deserialize_value(data)
                    if result:
                        self.logger.debug(f"Cache hit (Redis): {query[:50]}...")
                        return result
            
            elif self.memory_cache:
                result = await self.memory_cache.get(cache_key)
                if result:
                    self.logger.debug(f"Cache hit (Memory): {query[:50]}...")
                    return result
            
        except Exception as e:
            self.logger.warning(f"Cache get failed: {e}")
        
        return None
    
    async def cache_results(self, query: str, collection: str, k: int, 
                           results: List[Dict[str, Any]], ttl: Optional[int] = None,
                           additional_params: Optional[Dict] = None) -> bool:
        """Cache query results"""
        await self.connect()
        
        if not results:
            return False
        
        cache_key = self._get_cache_key(query, collection, k, additional_params)
        cache_ttl = min(ttl or self.config.default_ttl, self.config.max_ttl)
        
        try:
            serialized_data = self._serialize_value(results)
            
            if self._redis_connected and self.redis_client:
                await self.redis_client.setex(cache_key, cache_ttl, serialized_data)
                self.logger.debug(f"Cached results (Redis): {len(results)} items, TTL={cache_ttl}s")
                return True
            
            elif self.memory_cache:
                await self.memory_cache.set(cache_key, results, cache_ttl)
                self.logger.debug(f"Cached results (Memory): {len(results)} items, TTL={cache_ttl}s")
                return True
            
        except Exception as e:
            self.logger.warning(f"Cache set failed: {e}")
        
        return False
    
    async def invalidate_collection(self, collection: str) -> int:
        """Invalidate all cached results for a collection"""
        await self.connect()
        
        if not self._redis_connected or not self.redis_client:
            # For memory cache, we can't efficiently invalidate by pattern
            self.logger.warning("Collection invalidation not supported for memory cache")
            return 0
        
        try:
            pattern = f"{self.config.key_prefix}:*"
            keys = await self.redis_client.keys(pattern)
            
            # Filter keys that belong to this collection
            collection_keys = []
            for key in keys:
                try:
                    data = await self.redis_client.get(key)
                    if data:
                        result = self._deserialize_value(data)
                        if result and isinstance(result, list) and len(result) > 0:
                            # Check if any result has the collection name
                            if any(item.get("collection") == collection for item in result):
                                collection_keys.append(key)
                except Exception:
                    continue
            
            if collection_keys:
                deleted_count = await self.redis_client.delete(*collection_keys)
                self.logger.info(f"Invalidated {deleted_count} cache entries for collection {collection}")
                return deleted_count
            
        except Exception as e:
            self.logger.warning(f"Collection invalidation failed: {e}")
        
        return 0
    
    async def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        await self.connect()
        
        stats = {
            "redis_connected": self._redis_connected,
            "memory_cache_active": self.memory_cache is not None,
            "config": {
                "default_ttl": self.config.default_ttl,
                "max_ttl": self.config.max_ttl,
                "compression": self.config.compression
            }
        }
        
        if self._redis_connected and self.redis_client:
            try:
                info = await self.redis_client.info()
                stats["redis_info"] = {
                    "used_memory": info.get("used_memory_human"),
                    "connected_clients": info.get("connected_clients"),
                    "total_commands_processed": info.get("total_commands_processed")
                }
            except Exception as e:
                stats["redis_error"] = str(e)
        
        if self.memory_cache:
            stats["memory_cache_size"] = len(self.memory_cache.cache)
        
        return stats
    
    async def clear_cache(self) -> bool:
        """Clear all cached data"""
        await self.connect()
        
        try:
            if self._redis_connected and self.redis_client:
                pattern = f"{self.config.key_prefix}:*"
                keys = await self.redis_client.keys(pattern)
                if keys:
                    await self.redis_client.delete(*keys)
                    self.logger.info(f"Cleared {len(keys)} cache entries from Redis")
            
            if self.memory_cache:
                await self.memory_cache.clear()
                self.logger.info("Cleared memory cache")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Cache clear failed: {e}")
            return False
