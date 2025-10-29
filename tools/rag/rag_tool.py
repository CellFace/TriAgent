"""
Enhanced RAG Tool for TriAgent v2.0 Framework

This tool provides Retrieval-Augmented Generation capabilities with integration to:
- BioRxiv/MedRxiv scrapers for literature data
- Fetch articles tool for full-text retrieval
- Vector database management for multiple sources
- Intelligent document processing and retrieval
"""

import uuid
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional, Union, Tuple
from datetime import datetime
import json
import os
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError

# Use absolute imports to avoid relative import issues
try:
    from base_tool import RetrievalTool
except ImportError:
    # Fallback for when running as module
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from base_tool import RetrievalTool

# Import integrated tools
try:
    from scrapers.scraper_factory import ScraperFactory
    from scrapers.biorxiv_scraper import BioRxivScraper
    from scrapers.medrxiv_scraper import MedRxivScraper
    from fetch_articles.fetch_articles import FullTextDownloader
    TOOLS_AVAILABLE = True
except ImportError as e:
    logging.warning(f"Some integrated tools not available: {e}")
    TOOLS_AVAILABLE = False

# Optional: LangChain splitters
try:
    from langchain.text_splitter import RecursiveCharacterTextSplitter  # type: ignore
    from langchain.text_splitter import RecursiveJsonSplitter  # type: ignore
    LANGCHAIN_SPLITTERS_AVAILABLE = True
except Exception:
    LANGCHAIN_SPLITTERS_AVAILABLE = False

# Optional: Vector DBs
try:
    import chromadb  # type: ignore
    CHROMADB_AVAILABLE = True
except Exception:
    CHROMADB_AVAILABLE = False

try:
    import faiss  # type: ignore
    import numpy as np  # type: ignore
    FAISS_AVAILABLE = True
except Exception:
    FAISS_AVAILABLE = False

# Optional: Cohere Reranker
try:
    from langchain_cohere import CohereRerank  # type: ignore
    COHERE_RERANK_AVAILABLE = True
except Exception:
    COHERE_RERANK_AVAILABLE = False


# Optional: Sentence-Transformers model
try:
    from sentence_transformers import SentenceTransformer  # type: ignore
    ST_AVAILABLE = True
except Exception:
    ST_AVAILABLE = False

# Optional: WebSearch Tool
try:
    from websearch.websearch_tool import EnhancedWebSearchTool  # type: ignore
    WEBSEARCH_AVAILABLE = True
except Exception:
    WEBSEARCH_AVAILABLE = False

class EnhancedRAGTool(RetrievalTool):
    """
    Enhanced RAG Tool for comprehensive document retrieval and processing.
    
    This tool provides:
    - Literature scraping from BioRxiv/MedRxiv
    - Full-text article fetching and processing
    - Multi-source vector database management
    - Intelligent document chunking and indexing
    - Context-aware retrieval for research queries
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize the Enhanced RAG tool."""
        default_config = {
            "chunk_size": 1000,
            "chunk_overlap": 200,
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "vector_db_type": "chroma",
            "max_results": 10,
            "similarity_threshold": 0.7,
            "enable_scraping": False,
            "enable_fetch_articles": True,
            "enable_integrated_tools": True,  # New flag to control integrated tools
            "enable_full_text_retrieval": False,  # New flag for full text retrieval
            "data_sources": ["biorxiv", "medrxiv"],
            "cache_dir": "data/rag_cache",
            "vector_db_dir": "data/vector_databases",
            # Directories for different sources (can be overridden by caller)
            "scraped_biorxiv_dir": os.path.join("data", "scraping", "scraped", "biorxiv"),
            "scraped_medrxiv_dir": os.path.join("data", "scraping", "scraped", "medrxiv"),
            "fetched_articles_dir": os.path.join("data", "fetched_full_text"),
            "external_resources_dir": os.path.join("data", "external_resources"),
            "websearch_dir": os.path.join("data", "websearch"),
            # Per-source retrieval sizes (used later; placeholders for now)
            "per_source_M": 50,
            "per_source_N": 10,
            # Limit processing for testing/development
            "max_articles_per_source": 0,  # 0 means no limit
            "integrated_tools_timeout_seconds": 30,
            # Server mode configuration
            "server_mode": False,
            "chroma_server_url": "http://localhost:8000",
            "max_concurrent_requests": 32,
            "enable_cache": True,
            "cache_ttl": 300,
            "redis_url": "redis://localhost:6379"
        }
        
        if config:
            default_config.update(config)
        
        super().__init__("enhanced_rag_tool", default_config)
        
        # Initialize components
        self.vector_dbs = {}
        self.chroma_clients = {}
        self.embedding_model = None
        self.chunked_documents = {}
        self.scraper_factory = None
        self.full_text_downloader = None
        self.websearch_tool = None
        self._st_model = None
        self._emb_dim = 384
        self._ingest_state_file = Path(self.config["cache_dir"]) / "ingest_state.json"
        self._ingest_state: Dict[str, float] = self._load_ingest_state()
        
        # Server mode components
        self.server_mode = self.config.get("server_mode", False)
        self.chroma_server_url = self.config.get("chroma_server_url", "http://localhost:8000")
        self.max_concurrent_requests = self.config.get("max_concurrent_requests", 32)
        self.chroma_client = None
        self.cache = None
        
        # Initialize server mode components
        if self.server_mode:
            try:
                # Handle both relative and absolute imports
                try:
                    from .chroma_client import AsyncChromaClient, ChromaConfig
                    from .rag_cache import RAGCache, CacheConfig
                except ImportError:
                    # Fallback for when run as subprocess
                    import sys
                    sys.path.append(str(Path(__file__).parent))
                    from chroma_client import AsyncChromaClient, ChromaConfig
                    from rag_cache import RAGCache, CacheConfig
                
                # Initialize ChromaDB client
                chroma_config = ChromaConfig(
                    base_url=self.chroma_server_url,
                    max_concurrent=self.max_concurrent_requests,
                    timeout=30,
                    retry_attempts=3
                )
                self.chroma_client = AsyncChromaClient(chroma_config)
                
                # Initialize cache if enabled
                if self.config.get("enable_cache", True):
                    cache_config = CacheConfig(
                        redis_url=self.config.get("redis_url", "redis://localhost:6379"),
                        default_ttl=self.config.get("cache_ttl", 300)
                    )
                    self.cache = RAGCache(cache_config)
                
                self.logger.info(f"RAG Tool initialized in server mode: {self.chroma_server_url}")
            except Exception as e:
                self.logger.warning(f"Failed to initialize server mode components: {e}")
                self.server_mode = False
                self.chroma_client = None
                self.cache = None
        else:
            self.logger.info("RAG Tool initialized in local mode")
        
        # Setup directories FIRST (before initializing tools that need them)
        self._setup_directories()

        # Initialize embedding model if available
        if ST_AVAILABLE:
            try:
                model_name = self.config.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
                self._st_model = SentenceTransformer(model_name)
                probe = self._st_model.encode(["dim_probe"], normalize_embeddings=True)
                try:
                    self._emb_dim = int(probe.shape[1])  # type: ignore[attr-defined]
                except Exception:
                    self._emb_dim = 384
                print(f"🧠 Embedding model loaded: {model_name} (dim={self._emb_dim})")
            except Exception as e:
                self._st_model = None
                print(f"⚠️ Failed to load SentenceTransformer model: {e}")
        
        # Initialize websearch tool (without internal RAG integration to avoid recursion)
        if WEBSEARCH_AVAILABLE:
            try:
                self.websearch_tool = EnhancedWebSearchTool({
                    "enable_rag_integration": False,
                    "cache_dir": os.path.join(self.config["cache_dir"], "websearch_cache"),
                    "vector_db_dir": os.path.join(self.config["vector_db_dir"], "websearch"),
                })
                self.logger.info("Websearch tool initialized")
            except Exception as e:
                self.websearch_tool = None
                self.logger.warning(f"Failed to initialize websearch tool: {e}")

        # Initialize integrated tools if available and enabled (with timeout protection)
        if TOOLS_AVAILABLE and self.config.get("enable_integrated_tools", True):
            timeout_seconds = self.config.get("integrated_tools_timeout_seconds", 30)
            self.logger.info("Initializing integrated tools...")

            # Run initialization in a background worker so we can enforce a timeout without signals
            executor = ThreadPoolExecutor(max_workers=1)
            future = executor.submit(self._initialize_integrated_tools)
            try:
                if timeout_seconds and timeout_seconds > 0:
                    future.result(timeout=timeout_seconds)
                else:
                    future.result()
            except FuturesTimeoutError:
                self.logger.warning("Integrated tools initialization timed out, continuing without them")
                self.scraper_factory = None
                self.full_text_downloader = None
                future.cancel()
            except Exception as e:
                self.logger.warning(f"Failed to initialize integrated tools: {e}")
                self.scraper_factory = None
                self.full_text_downloader = None
            finally:
                executor.shutdown(wait=False, cancel_futures=True)
        else:
            if not TOOLS_AVAILABLE:
                self.logger.info("Integrated tools not available, setting to None")
            else:
                self.logger.info("Integrated tools disabled by configuration, setting to None")
            self.scraper_factory = None
            self.full_text_downloader = None
        
        self.logger.info("Enhanced RAG Tool initialized")
    
    def _initialize_integrated_tools(self):
        """Initialize integrated scrapers and fetch articles tools."""
        try:
            if self.config.get("enable_scraping", False):
                self.logger.info("Initializing scraper factory...")
                # Provide correct configuration to avoid path issues
                scraper_config = {
                    "data_dir": self.config["cache_dir"],  # Use our cache directory
                    "enable_biorxiv": True,
                    "enable_medrxiv": True,
                    "biorxiv_max_results": 100,
                    "medrxiv_max_results": 100
                }
                self.scraper_factory = ScraperFactory(config=scraper_config)
                self.logger.info("Scraper factory initialized")
            
            if self.config.get("enable_fetch_articles", True):
                self.logger.info("Initializing full text downloader...")
                # Ensure the output directory exists and is writable (use data/fetched_full_text)
                output_dir = self.config.get("fetched_articles_dir", os.path.join("data", "fetched_full_text"))
                os.makedirs(output_dir, exist_ok=True)

                # Test if the directory is writable
                test_file = os.path.join(output_dir, ".test_write")
                try:
                    with open(test_file, 'w') as f:
                        f.write("test")
                    os.remove(test_file)
                    self.logger.info(f"Output directory {output_dir} is writable")
                except Exception as e:
                    self.logger.warning(f"Output directory {output_dir} is not writable: {e}")
                    # Use a fallback directory
                    output_dir = os.path.join(os.getcwd(), "temp_fetched_articles")
                    os.makedirs(output_dir, exist_ok=True)
                    self.logger.info(f"Using fallback directory: {output_dir}")

                # Always initialize the downloader with the resolved output_dir
                self.full_text_downloader = FullTextDownloader(output_dir=output_dir)
                self.logger.info("Full text downloader initialized")
            
            self.logger.info("Integrated tools initialized successfully")
        except Exception as e:
            self.logger.warning(f"Failed to initialize integrated tools: {e}")
            # Set to None to avoid issues later
            self.scraper_factory = None
            self.full_text_downloader = None
    
    def _setup_directories(self):
        """Setup necessary directories for data storage."""
        dirs_to_create = [
            self.config["cache_dir"],  # only for ingest_state.json
            self.config["vector_db_dir"],
            os.path.join(self.config["vector_db_dir"], "fetched_articles"),
            os.path.join(self.config["vector_db_dir"], "websearch"),
            os.path.join(self.config["vector_db_dir"], "scraped_articles"),
            os.path.join(self.config["vector_db_dir"], "external"),
            # Target directory for storing fetched PDFs/content
            self.config.get("fetched_articles_dir", os.path.join("data", "fetched_full_text")),
        ]
        
        for dir_path in dirs_to_create:
            Path(dir_path).mkdir(parents=True, exist_ok=True)

    def _load_ingest_state(self) -> Dict[str, float]:
        try:
            if self._ingest_state_file.exists():
                with open(self._ingest_state_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
        except Exception:
            pass
        return {}

    def _save_ingest_state(self):
        try:
            with open(self._ingest_state_file, 'w', encoding='utf-8') as f:
                json.dump(self._ingest_state, f, indent=2)
        except Exception as e:
            self.logger.warning(f"Failed to save ingest state: {e}")
    
    async def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute enhanced RAG operations.
        
        Args:
            input_data: Dictionary containing:
                - operation: Type of operation (scrape, fetch, chunk, index, search, retrieve)
                - query: Research query for literature search
                - keywords: Keywords for scraping
                - documents: Documents to process (for chunk/index)
                - context: Additional context
                
        Returns:
            Dictionary containing RAG operation results
        """
        try:
            self.logger.info("Starting enhanced RAG operation")
            
            operation = input_data.get("operation", "search")
            
            if operation == "scrape_literature":
                result = await self._scrape_literature(input_data)
            elif operation == "fetch_full_text":
                result = await self._fetch_full_text_articles(input_data)
            elif operation == "chunk":
                result = await self._chunk_documents(input_data)
            elif operation == "chunk_scraped_json":
                # New operation: chunk BioRxiv/MedRxiv JSON articles into scraped_articles chunks
                result = await self._chunk_scraped_json(input_data)
            elif operation == "chunk_unstructured":
                # New operation: chunk fetched/external/websearch documents using recursive character splitter
                result = await self._chunk_unstructured_documents(input_data)
            elif operation == "index":
                result = await self._index_documents(input_data)
            elif operation == "search":
                result = await self._search_documents(input_data)
            elif operation == "retrieve":
                result = await self._retrieve_documents(input_data)
            elif operation == "sync_sources":
                result = await self._sync_sources()
            elif operation == "retrieve_per_source":
                result = await self._retrieve_per_source(input_data)
            elif operation == "websearch_and_index":
                result = await self._websearch_and_index(input_data)
            elif operation == "integrated_search":
                result = await self._integrated_literature_search(input_data)
            else:
                raise ValueError(f"Unknown operation: {operation}")
            
            # Record successful execution
            self._record_usage(success=True)
            
            self.logger.info(f"Enhanced RAG operation '{operation}' completed successfully")
            
            return {
                "status": "success",
                "tool_id": self.tool_id,
                "operation": operation,
                "result": result,
                "output_directory": str(self.output_dir)
            }
            
        except Exception as e:
            self.logger.error(f"Enhanced RAG operation failed: {e}")
            self._record_usage(success=False)
            raise

    async def _sync_sources(self) -> Dict[str, Any]:
        """Scan configured source directories, chunk and index per data source.

        Sources handled:
          - scraped_articles: BioRxiv/MedRxiv JSON in scraped directories
          - fetched_articles: documents under fetched_articles_dir
          - external: documents under external_resources_dir
          - websearch: documents under websearch_dir
        """
        summary: Dict[str, Any] = {"indexed": {}, "errors": []}
        
        print("🔄 Starting source synchronization...")
        
        try:
            # Scraped JSON
            print("📄 Processing scraped articles (BioRxiv/MedRxiv)...")
            scraped_chunks = await self._chunk_scraped_json({})
            if scraped_chunks.get("chunks"):
                print(f"✅ Found {len(scraped_chunks['chunks'])} chunks from scraped articles")
                print("💾 Indexing scraped articles into vector database...")
                idx_res = await self._index_documents({
                    "chunked_documents": scraped_chunks["chunks"],
                    "vector_db_name": "scraped_articles"
                })
                print(f"✅ Indexed {idx_res.get('indexed_count', 0)} scraped articles")
                summary["indexed"]["scraped_articles"] = idx_res
            else:
                print("⚠️ No scraped articles found")
                summary["indexed"]["scraped_articles"] = {"indexed_count": 0}
        except Exception as e:
            print(f"❌ Scraped sync failed: {e}")
            self.logger.warning(f"Scraped sync failed: {e}")
            summary["errors"].append(str(e))

        # Helper to process unstructured directory per source
        async def process_dir(dir_key: str, db_name: str):
            d = self.config.get(dir_key)
            if not d:
                print(f"⚠️ No directory configured for {db_name}")
                summary["indexed"][db_name] = {"indexed_count": 0}
                return
            try:
                print(f"📁 Processing {db_name} from directory: {d}")
                chunks = await self._chunk_unstructured_documents({
                    "directories": [d],
                    "source": db_name
                })
                if chunks.get("chunks"):
                    print(f"✅ Found {len(chunks['chunks'])} chunks from {db_name}")
                    print(f"💾 Indexing {db_name} into vector database...")
                    idx_res = await self._index_documents({
                        "chunked_documents": chunks["chunks"],
                        "vector_db_name": db_name
                    })
                    print(f"✅ Indexed {idx_res.get('indexed_count', 0)} documents for {db_name}")
                    summary["indexed"][db_name] = idx_res
                else:
                    print(f"⚠️ No documents found in {db_name}")
                    summary["indexed"][db_name] = {"indexed_count": 0}
            except Exception as e:
                print(f"❌ Sync failed for {db_name}: {e}")
                self.logger.warning(f"Sync failed for {db_name}: {e}")
                summary["errors"].append(f"{db_name}: {e}")

        print("📁 Processing fetched articles...")
        await process_dir("fetched_articles_dir", "fetched_articles")
        
        print("📁 Processing external resources...")
        await process_dir("external_resources_dir", "external")
        
        print("📁 Processing websearch results...")
        await process_dir("websearch_dir", "websearch")

        # Save ingest state timestamp for directories
        try:
            now_ts = datetime.now().timestamp()
            for key in [
                "scraped_biorxiv_dir", "scraped_medrxiv_dir",
                "fetched_articles_dir", "external_resources_dir", "websearch_dir"]:
                d = self.config.get(key)
                if d and Path(d).exists():
                    self._ingest_state[d] = now_ts
            self._save_ingest_state()
        except Exception:
            pass

        # Print summary
        print("\n" + "="*60)
        print("📊 SYNCHRONIZATION SUMMARY")
        print("="*60)
        total_indexed = 0
        for source, result in summary["indexed"].items():
            count = result.get("indexed_count", 0)
            total_indexed += count
            print(f"  {source}: {count} documents indexed")
        
        if summary["errors"]:
            print(f"\n⚠️ Errors encountered: {len(summary['errors'])}")
            for error in summary["errors"]:
                print(f"  - {error}")
        
        print(f"\n🎯 Total documents indexed: {total_indexed}")
        print("="*60)

        return summary

    async def _retrieve_per_source(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Retrieve M results per source, then re-rank per source, and return top N per source.

        Args:
            input_data: {query: str, M: int, N: int, sources?: List[str]}
        """
        try:
            query = input_data.get("query", "")
            if not query:
                return {"status": "error", "error": "Query required"}
            M = int(input_data.get("M", self.config.get("per_source_M", 20)))
            N = int(input_data.get("N", self.config.get("per_source_N", 5)))
            sources = input_data.get("sources", [
                "scraped_articles", "fetched_articles", "external", "websearch"
            ])

            source_results: Dict[str, List[Dict[str, Any]]] = {}
            for src in sources:
                try:
                    res = await self._search_documents({
                        "query": query,
                        "vector_db_name": src,
                        "max_results": M
                    })
                    docs = res.get("documents", []) if isinstance(res, dict) else []
                    source_results[src] = docs
                except Exception as e:
                    self.logger.warning(f"Search failed for source {src}: {e}")
                    source_results[src] = []

            ranked = await self.re_rank_per_source(query, source_results, top_k=N)

            # If scraped_articles has relevant hits, attempt full-text fetching via DOIs, then re-index and re-query fetched_articles
            try:
                scraped_hits = source_results.get("scraped_articles", [])
                dois: List[str] = []
                for hit in scraped_hits:
                    meta = hit.get("metadata", {})
                    if meta.get("doi"):
                        dois.append(str(meta["doi"]))
                # Fetch only if we need more fetched_articles to meet M
                fetched_hits = source_results.get("fetched_articles", [])
                need = max(0, M - len(fetched_hits))
                if dois and need > 0 and self.full_text_downloader is not None:
                    print(f"📑 Fetching full-text for up to {min(len(dois), need)} DOIs from scraped results...")
                    resp = self.full_text_downloader.fetch_articles_by_dois(dois[:need])
                    docs: List[Dict[str, Any]] = []
                    for r in resp.get("results", []):
                        if r.get("status") == "success" and r.get("full_text"):
                            docs.append({
                                "id": r.get("doi"),
                                "title": r.get("title") or r.get("doi", "Fetched Article"),
                                "content": r.get("full_text", ""),
                                "source": "fetched_articles",
                                "metadata": {
                                    "doi": r.get("doi", ""),
                                    "url": r.get("url", ""),
                                }
                            })
                    if docs:
                        chunked = await self._chunk_unstructured_documents({"documents": docs, "source": "fetched_articles"})
                        if chunked.get("chunks"):
                            await self._index_documents({"chunked_documents": chunked["chunks"], "vector_db_name": "fetched_articles"})
                            # Re-query fetched_articles to include the new additions
                            fres = await self._search_documents({
                                "query": query,
                                "vector_db_name": "fetched_articles",
                                "max_results": M
                            })
                            source_results["fetched_articles"] = fres.get("documents", [])
                            ranked = await self.re_rank_per_source(query, source_results, top_k=N)
            except Exception as e:
                self.logger.warning(f"Full-text fetch pipeline failed: {e}")
            return {
                "status": "success",
                "query": query,
                "per_source_results": ranked,
                "params": {"M": M, "N": N}
            }
        except Exception as e:
            self.logger.error(f"_retrieve_per_source failed: {e}")
            return {"status": "error", "error": str(e)}

    async def _chunk_scraped_json(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Chunk BioRxiv/MedRxiv scraped JSON articles.

        Expects either:
          - directories: List[str] of directories to scan for *.json
          - files: List[str] of JSON file paths

        Each article is chunked as "title + abstract" using a recursive text splitter
        with ~10% overlap if exceeding chunk_size. Chunks are assigned to the
        "scraped_articles" source and enriched with metadata including uuid, url, doi.
        """
        try:
            directories: List[str] = input_data.get("directories", [])
            files: List[str] = input_data.get("files", [])

            if not directories and not files:
                # Use defaults for scraped literature locations
                directories = [
                    self.config.get("scraped_biorxiv_dir", ""),
                    self.config.get("scraped_medrxiv_dir", "")
                ]

                # Robust fallback: derive data root from vector_db_dir and look under
                # triagent_framework/data/scraping/scraped/{biorxiv,medrxiv}
                try:
                    data_root = Path(self.config.get("vector_db_dir", "data/vector_databases")).resolve().parent
                    fallback_dirs = [
                        str(data_root / "scraping" / "scraped" / "biorxiv"),
                        str(data_root / "scraping" / "scraped" / "medrxiv"),
                    ]
                    for d in fallback_dirs:
                        if d and d not in directories:
                            directories.append(d)
                except Exception:
                    pass

            # Log scanned directories for observability
            try:
                printable_dirs = ", ".join([str(d) for d in directories if d])
                print(f"🔎 Scanning scraped JSON directories: {printable_dirs}")
            except Exception:
                pass

            json_paths: List[Path] = []
            for d in directories:
                if d and Path(d).exists():
                    # Discover all JSON files recursively regardless of filename
                    last_ts = self._ingest_state.get(d)
                    for p in Path(d).glob("**/*.json"):
                        try:
                            if last_ts is not None and p.stat().st_mtime <= float(last_ts):
                                continue  # skip already ingested files
                        except Exception:
                            pass
                        json_paths.append(p)
            for f in files:
                p = Path(f)
                if p.exists() and p.suffix.lower() == ".json":
                    json_paths.append(p)

            # Deduplicate paths
            try:
                json_paths = list(dict.fromkeys([p.resolve() for p in json_paths]))
            except Exception:
                pass

            if not json_paths:
                return {"chunks": [], "chunk_count": 0, "source": "scraped_articles"}

            chunk_size = int(self.config.get("chunk_size", 1000))
            overlap = max(1, int(0.10 * chunk_size))
            splitter: Optional[RecursiveCharacterTextSplitter] = None
            if LANGCHAIN_SPLITTERS_AVAILABLE:
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=chunk_size,
                    chunk_overlap=overlap,
                    separators=["\n\n", "\n", ". ", " "]
                )

            all_chunks: List[Dict[str, Any]] = []
            chunk_id_counter = 0
            max_articles = self.config.get("max_articles_per_source", 0)
            processed_articles = 0

            for json_file in json_paths:
                try:
                    with open(json_file, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                except Exception as e:
                    self.logger.warning(f"Failed to read {json_file}: {e}")
                    continue

                # Normalize to list of articles
                articles: List[Dict[str, Any]] = []
                if isinstance(data, dict) and "articles" in data and isinstance(data["articles"], list):
                    articles = [a for a in data["articles"] if isinstance(a, dict)]
                elif isinstance(data, list):
                    articles = [a for a in data if isinstance(a, dict)]
                else:
                    # Attempt RecursiveJsonSplitter as a last resort to yield article-like objects
                    if LANGCHAIN_SPLITTERS_AVAILABLE:
                        try:
                            rjs = RecursiveJsonSplitter(max_chunk_size=1_000_000)
                            for obj in rjs.split_json(data):
                                if isinstance(obj, dict) and ("title" in obj or "abstract" in obj):
                                    articles.append(obj)
                        except Exception:
                            pass

                for article in articles:
                    # Check if we've hit the limit
                    if max_articles > 0 and processed_articles >= max_articles:
                        print(f"⚠️ Reached limit of {max_articles} articles per source, stopping processing")
                        break
                    
                    title = str(article.get("title", "")).strip()
                    abstract = str(article.get("abstract", "")).strip()
                    if not title and not abstract:
                        continue
                    
                    processed_articles += 1

                    base_text = (title + "\n\n" + abstract).strip() if abstract else title

                    parts: List[str]
                    if splitter and len(base_text) > chunk_size:
                        parts = splitter.split_text(base_text)
                    else:
                        parts = []
                        start = 0
                        while start < len(base_text):
                            end = min(len(base_text), start + chunk_size)
                            parts.append(base_text[start:end])
                            if end == len(base_text):
                                break
                            start = end - overlap

                    if not parts:
                        parts = [base_text]

                    for idx, part in enumerate(parts):
                        article_id = str(article.get('id') or article.get('doi') or uuid.uuid4())
                        chunk_id = f"scraped_{article_id}_{idx}"
                        metadata = {
                            "title": title,
                            "doi": article.get("doi", ""),
                            "url": article.get("url", ""),
                            "uuid": article.get("id", ""),
                            "authors": article.get("authors", []),
                            "date": article.get("date", ""),
                            "search_term": article.get("search_term", ""),
                            "scraped_at": article.get("scraped_at", ""),
                            "chunk_index": idx,
                            "total_chunks": len(parts),
                            "chunk_size": len(part),
                            "original_doc": title,
                            "source": (article.get("source") or "scraped_articles")
                        }

                        all_chunks.append({
                            "chunk_id": chunk_id,
                            "title": title or "Untitled",
                            "content": part if part.startswith(title) else f"{title}\n\n{part}",
                            "source": "scraped_articles",
                            "metadata": metadata,
                        })

            return {
                "chunks": all_chunks,
                "chunk_count": len(all_chunks),
                "original_docs": len(all_chunks),
                "target_db": "scraped_articles",
                "chunking_config": {"chunk_size": chunk_size, "chunk_overlap": overlap}
            }

        except Exception as e:
            self.logger.error(f"Scraped JSON chunking failed: {e}")
            raise

    async def _chunk_unstructured_documents(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Chunk fetched full articles, external resources, and websearch results.

        Expects:
          - documents: List[Dict[str, Any]] with fields {id,title,content,source,metadata}
            OR
          - directories: List[str] to scan and extract text from supported files

        Uses RecursiveCharacterTextSplitter when available. Adds citation metadata:
        uuid, title, section (when derivable), url, doi.
        """
        try:
            documents: List[Dict[str, Any]] = input_data.get("documents", [])
            directories: List[str] = input_data.get("directories", [])
            chunk_size = int(self.config.get("chunk_size", 1000))
            overlap = max(1, int(0.10 * chunk_size))

            if not documents and directories:
                supported_ext = {".pdf", ".docx", ".doc", ".txt", ".md", ".json"}
                for d in directories:
                    p = Path(d)
                    if not p.exists():
                        continue
                    for fp in p.glob("**/*"):
                        if fp.is_file() and fp.suffix.lower() in supported_ext:
                            text = self._extract_text_from_file(str(fp))
                            if text:
                                documents.append({
                                    "id": f"doc_{uuid.uuid4()}",
                                    "title": fp.stem,
                                    "content": text,
                                    "source": input_data.get("source", "external_resources"),
                                    "metadata": {
                                        "file_path": str(fp),
                                        "title": fp.stem,
                                    }
                                })

            if not documents:
                return {"chunks": [], "chunk_count": 0}

            splitter: Optional[RecursiveCharacterTextSplitter] = None
            if LANGCHAIN_SPLITTERS_AVAILABLE:
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=chunk_size,
                    chunk_overlap=overlap,
                    separators=["\n\n", "\n", ". ", " "]
                )

            chunked_docs: List[Dict[str, Any]] = []
            chunk_id_counter = 0

            for doc in documents:
                title = str(doc.get("title", "Unknown"))
                source = doc.get("source", "external_resources")
                content = doc.get("content", "")
                if not content:
                    continue

                parts: List[str]
                if splitter and len(content) > chunk_size:
                    parts = splitter.split_text(content)
                else:
                    parts = []
                    start = 0
                    while start < len(content):
                        end = min(len(content), start + chunk_size)
                        parts.append(content[start:end])
                        if end == len(content):
                            break
                        start = end - overlap
                if not parts:
                    parts = [content]

                # Attempt to derive a simple section label using heading-like lines
                def guess_section(text: str) -> Optional[str]:
                    try:
                        lines = text.splitlines()
                        for ln in lines[:5]:
                            s = ln.strip()
                            if 3 <= len(s) <= 120 and s.isupper():
                                return s[:120]
                            if s.endswith(":") and len(s) <= 120:
                                return s[:-1]
                            # Common academic headers
                            low = s.lower()
                            common = ["abstract", "introduction", "methods", "materials and methods", "results", "discussion", "conclusion", "references"]
                            if low in common:
                                return s
                        return None
                    except Exception:
                        return None

                for idx, part in enumerate(parts):
                    chunk_id = f"{title.replace(' ', '_')}_{chunk_id_counter}"
                    chunk_id_counter += 1
                    section = guess_section(part)
                    meta_in = doc.get("metadata", {}) or {}
                    metadata = {
                        **meta_in,
                        "uuid": meta_in.get("id") or doc.get("id") or str(uuid.uuid4()),
                        "title": title,
                        "section": section,
                        "url": meta_in.get("url", ""),
                        "doi": meta_in.get("doi", ""),
                        "chunk_index": idx,
                        "total_chunks": len(parts),
                        "chunk_size": len(part),
                        "original_doc": title,
                    }

                    chunked_docs.append({
                        "chunk_id": chunk_id,
                        "title": title,
                        "content": part if part.startswith(title) else f"{title}\n\n{part}",
                        "source": source,
                        "metadata": metadata
                    })

            return {
                "chunks": chunked_docs,
                "chunk_count": len(chunked_docs),
                "original_docs": len(documents),
                "chunking_config": {"chunk_size": chunk_size, "chunk_overlap": overlap}
            }

        except Exception as e:
            self.logger.error(f"Unstructured documents chunking failed: {e}")
            raise
    
    async def _scrape_literature(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Scrape literature from BioRxiv/MedRxiv using integrated scrapers."""
        if not self.scraper_factory:
            raise RuntimeError("Scraper factory not available. Set 'enable_integrated_tools': True in config to enable scraping.")
        
        try:
            keywords = input_data.get("keywords", [])
            sources = input_data.get("sources", self.config["data_sources"])
            output_dir = os.path.join(self.config["cache_dir"], "scraped_literature")
            
            scraped_data = {}
            
            for source in sources:
                if source == "biorxiv":
                    scraper = BioRxivScraper()
                elif source == "medrxiv":
                    scraper = MedRxivScraper()
                else:
                    continue
                
                # Set output file
                output_file = Path(output_dir) / f"{source}_articles.json"
                scraper.set_output_file(output_file)
                
                # Perform scraping
                articles = await scraper.scrape_by_keywords(keywords)
                scraped_data[source] = {
                    "articles": articles,
                    "output_file": str(output_file),
                    "count": len(articles)
                }
            
            return {
                "scraped_sources": list(scraped_data.keys()),
                "total_articles": sum(data["count"] for data in scraped_data.values()),
                "output_files": [data["output_file"] for data in scraped_data.values()],
                "scraped_data": scraped_data
            }
            
        except Exception as e:
            self.logger.error(f"Literature scraping failed: {e}")
            raise
    
    async def _fetch_full_text_articles(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Fetch full-text articles using DOIs from scraped literature."""
        if not self.full_text_downloader:
            raise RuntimeError("Full text downloader not available. Set 'enable_integrated_tools': True in config to enable article fetching.")
        
        try:
            doi_list = input_data.get("dois", [])
            if not doi_list:
                # Try to extract DOIs from scraped literature
                literature_dir = os.path.join(self.config["cache_dir"], "scraped_literature")
                doi_list = self._extract_dois_from_literature(literature_dir)
            
            if not doi_list:
                return {"fetched_articles": [], "total_fetched": 0}
            
            # Fetch articles
            fetch_response = await self.full_text_downloader.fetch_articles_by_dois(
                doi_list, 
                max_articles=min(len(doi_list), 50)  # Limit to 50 articles
            )
            
            return {
                "fetch_id": fetch_response["fetch_id"],
                "total_requests": fetch_response["total_requests"],
                "successful_fetches": fetch_response["successful_fetches"],
                "failed_fetches": fetch_response["failed_fetches"],
                "results": fetch_response["results"]
            }
            
        except Exception as e:
            self.logger.error(f"Full text fetching failed: {e}")
            raise
    
    def _extract_dois_from_literature(self, literature_dir: str) -> List[str]:
        """Extract DOIs from scraped literature JSON files."""
        doi_list = []
        literature_path = Path(literature_dir)
        
        if not literature_path.exists():
            return doi_list
        
        for json_file in literature_path.glob("*.json"):
            try:
                with open(json_file, 'r') as f:
                    data = json.load(f)
                
                if isinstance(data, list):
                    for article in data:
                        if isinstance(article, dict) and "doi" in article:
                            doi_list.append(article["doi"])
                elif isinstance(data, dict) and "doi" in data:
                    doi_list.append(data["doi"])
                    
            except Exception as e:
                self.logger.warning(f"Failed to extract DOIs from {json_file}: {e}")
        
        return list(set(doi_list))  # Remove duplicates
    
    async def _integrated_literature_search(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Perform integrated literature search using scrapers and RAG."""
        try:
            query = input_data.get("query", "")
            keywords = input_data.get("keywords", [])
            
            if not query and not keywords:
                raise ValueError("Either query or keywords must be provided")
            
            # Step 1: Scrape literature if not already done
            literature_data = await self._scrape_literature({
                "keywords": keywords or query.split(),
                "sources": self.config["data_sources"]
            })
            
            # Step 2: Extract DOIs and fetch full text
            fetch_data = await self._fetch_full_text_articles({
                "dois": self._extract_dois_from_literature(
                    os.path.join(self.config["cache_dir"], "scraped_literature")
                )
            })
            
            # Step 3: Process and index documents
            processed_docs = await self._process_literature_documents(literature_data, fetch_data)
            
            # Step 4: Index in vector database
            index_result = await self._index_literature_documents(processed_docs)
            
            # Step 5: Search the indexed documents
            search_result = await self._search_literature_documents(query)
            
            return {
                "literature_scraped": literature_data,
                "full_text_fetched": fetch_data,
                "documents_processed": len(processed_docs),
                "indexing_result": index_result,
                "search_results": search_result
            }
            
        except Exception as e:
            self.logger.error(f"Integrated literature search failed: {e}")
            raise
    
    async def _process_literature_documents(self, literature_data: Dict[str, Any], 
                                          fetch_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Process scraped literature and fetched full text into structured documents."""
        processed_docs = []
        
        # Process scraped literature metadata
        for source, data in literature_data.get("scraped_data", {}).items():
            for article in data.get("articles", []):
                doc = {
                    "id": f"{source}_{article.get('doi', str(uuid.uuid4()))}",
                    "source": source,
                    "content": article.get("abstract", ""),
                    "metadata": {
                        "title": article.get("title", ""),
                        "doi": article.get("doi", ""),
                        "authors": article.get("authors", []),
                        "date": article.get("date", ""),
                        "type": "metadata"
                    }
                }
                processed_docs.append(doc)
        
        # Process fetched full text
        for result in fetch_data.get("results", []):
            if result.get("status") == "success":
                doc = {
                    "id": f"fulltext_{result.get('doi', str(uuid.uuid4()))}",
                    "source": "full_text",
                    "content": result.get("full_text", ""),
                    "metadata": {
                        "title": result.get("title", ""),
                        "doi": result.get("doi", ""),
                        "url": result.get("url", ""),
                        "type": "full_text"
                    }
                }
                processed_docs.append(doc)
        
        return processed_docs
    
    async def _index_literature_documents(self, documents: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Index literature documents in vector database."""
        try:
            # Chunk documents
            chunked_docs = await self._chunk_documents({
                "documents": documents,
                "chunk_size": self.config["chunk_size"],
                "chunk_overlap": self.config["chunk_overlap"]
            })
            
            # Index chunks
            index_result = await self._index_documents({
                "chunked_documents": chunked_docs["chunks"]
            })
            
            return {
                "chunked_documents": chunked_docs,
                "indexing_result": index_result,
                "total_documents": len(documents)
            }
            
        except Exception as e:
            self.logger.error(f"Literature document indexing failed: {e}")
            raise
    
    async def _search_literature_documents(self, query: str) -> Dict[str, Any]:
        """Search indexed literature documents."""
        return await self._search_documents({
            "query": query,
            "max_results": self.config["max_results"],
            "similarity_threshold": self.config["similarity_threshold"]
        })
    
    async def _chunk_documents(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Chunk documents into smaller pieces for vector database indexing."""
        try:
            documents = input_data.get("documents", [])
            chunk_size = self.config.get("chunk_size", 1000)
            chunk_overlap = self.config.get("chunk_overlap", 200)
            
            if not documents:
                return {"chunks": [], "chunk_count": 0}
            
            chunked_docs = []
            chunk_id_counter = 0
            
            for doc in documents:
                content = doc.get("content", "")
                if not content:
                    continue
                
                # Handle different content types
                if isinstance(content, str):
                    # Text content - chunk directly
                    chunks = self._create_text_chunks(content, chunk_size, chunk_overlap)
                elif isinstance(content, dict) and "file_path" in content:
                    # File-based content - extract text first
                    file_path = content["file_path"]
                    extracted_text = self._extract_text_from_file(file_path)
                    if extracted_text:
                        chunks = self._create_text_chunks(extracted_text, chunk_size, chunk_overlap)
                    else:
                        continue
                else:
                    # Unknown content type - skip
                    continue
                
                for i, chunk_text in enumerate(chunks):
                    chunk_id = f"{doc.get('title', 'doc')}_{chunk_id_counter}"
                    chunk_id_counter += 1
                    
                    chunked_doc = {
                        "chunk_id": chunk_id,
                        "title": doc.get("title", "Unknown"),
                        "content": chunk_text,
                        "source": doc.get("source", "unknown"),
                        "metadata": {
                            **doc.get("metadata", {}),
                            "chunk_index": i,
                            "total_chunks": len(chunks),
                            "chunk_size": len(chunk_text),
                            "original_doc": doc.get("title", "Unknown")
                        },
                        "provenance": {
                            "original_document": doc.get("title", "Unknown"),
                            "chunking_method": "text_split",
                            "chunk_size": chunk_size,
                            "chunk_overlap": chunk_overlap
                        }
                    }
                    chunked_docs.append(chunked_doc)
            
            return {
                "chunks": chunked_docs,
                "chunk_count": len(chunked_docs),
                "original_docs": len(documents),
                "chunking_config": {
                    "chunk_size": chunk_size,
                    "chunk_overlap": chunk_overlap
                }
            }
            
        except Exception as e:
            self.logger.error(f"Document chunking failed: {e}")
            raise
    
    def _create_text_chunks(self, text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
        """Create text chunks with overlap."""
        try:
            if len(text) <= chunk_size:
                return [text]
            
            chunks = []
            start = 0
            
            while start < len(text):
                end = start + chunk_size
                chunk = text[start:end]
                chunks.append(chunk)
                
                # Move start position with overlap
                start = end - chunk_overlap
                
                # Ensure we don't get stuck in infinite loop
                if start >= len(text):
                    break
            
            return chunks
            
        except Exception as e:
            self.logger.error(f"Text chunking failed: {e}")
            return [text]
    
    def _extract_text_from_file(self, file_path: str) -> str:
        """
        Extract text content from various file types (PDF, DOCX, TXT, etc.).
        
        Args:
            file_path: Path to the file to extract text from
            
        Returns:
            Extracted text content
        """
        try:
            file_path = Path(file_path)
            if not file_path.exists():
                self.logger.warning(f"File not found: {file_path}")
                return ""
            
            file_extension = file_path.suffix.lower()
            
            if file_extension == ".pdf":
                return self._extract_text_from_pdf(file_path)
            elif file_extension == ".docx":
                return self._extract_text_from_docx(file_path)
            elif file_extension == ".doc":
                return self._extract_text_from_doc(file_path)
            elif file_extension in [".txt", ".md", ".json"]:
                return self._extract_text_from_text_file(file_path)
            else:
                self.logger.warning(f"Unsupported file type: {file_extension}")
                return ""
                
        except Exception as e:
            self.logger.error(f"Failed to extract text from file {file_path}: {e}")
            return ""
    
    def _extract_text_from_pdf(self, pdf_file: Path) -> str:
        """Extract text content from PDF file."""
        try:
            # Try PyMuPDF first (better text extraction)
            try:
                import fitz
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
                import PyPDF2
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
    
    def _extract_text_from_docx(self, docx_file: Path) -> str:
        """Extract text content from DOCX file."""
        try:
            from docx import Document
            doc = Document(docx_file)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text.strip()
        except ImportError:
            self.logger.warning("python-docx not available for DOCX processing")
            return ""
        except Exception as e:
            self.logger.error(f"Error extracting text from DOCX {docx_file}: {e}")
            return ""
    
    def _extract_text_from_doc(self, doc_file: Path) -> str:
        """Extract text content from DOC file."""
        try:
            # Only available on Windows with pywin32; guard import
            if os.name != 'nt':
                self.logger.warning("DOC extraction via win32com not available on non-Windows platforms")
                return ""
            import win32com.client  # type: ignore
            import os
            
            # Convert DOC to DOCX first using Word COM object
            word = win32com.client.Dispatch("Word.Application")
            word.Visible = False
            
            doc = word.Documents.Open(str(doc_file.absolute()))
            docx_path = str(doc_file.with_suffix('.docx'))
            doc.SaveAs2(docx_path, FileFormat=16)  # 16 = DOCX format
            doc.Close()
            word.Quit()
            
            # Now extract text from the converted DOCX
            text = self._extract_text_from_docx(Path(docx_path))
            
            # Clean up temporary file
            try:
                os.remove(docx_path)
            except:
                pass
            
            return text
            
        except ImportError:
            self.logger.warning("pywin32 not available for DOC processing")
            return ""
        except Exception as e:
            self.logger.error(f"Error extracting text from DOC {doc_file}: {e}")
            return ""
    
    def _extract_text_from_text_file(self, text_file: Path) -> str:
        """Extract text content from text-based files."""
        try:
            with open(text_file, 'r', encoding='utf-8') as f:
                return f.read().strip()
        except UnicodeDecodeError:
            # Try with different encoding
            try:
                with open(text_file, 'r', encoding='latin-1') as f:
                    return f.read().strip()
            except Exception as e:
                self.logger.error(f"Error reading text file {text_file}: {e}")
                return ""
        except Exception as e:
            self.logger.error(f"Error reading text file {text_file}: {e}")
            return ""
    
    async def _index_documents(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Index chunked documents into vector database.

        This now supports two backends:
          - ChromaDB persistent collections per db_name
          - FAISS index (flat IP with L2-normalized vectors) per db_name
        """
        try:
            chunked_documents = input_data.get("chunked_documents", [])
            vector_db_name = input_data.get("vector_db_name", "default_vector_db")
            context = input_data.get("context", {})
            
            print(f"🔧 Indexing {len(chunked_documents)} documents into '{vector_db_name}' vector database...")
            
            if not chunked_documents:
                print(f"⚠️ No documents to index for {vector_db_name}")
                return {"indexed_count": 0, "vector_db": vector_db_name}
            
            indexed_count = 0
            vector_db_type = str(self.config.get("vector_db_type", "chroma")).lower()
            print(f"📊 Using vector database type: {vector_db_type}")

            # --- ChromaDB persistent collection ---
            use_chroma = CHROMADB_AVAILABLE and (str(self.config.get("vector_db_type", "chroma")).lower() in ["chroma", "both"]) 
            if use_chroma:
                print(f"🗄️ Indexing with ChromaDB for {vector_db_name}...")
                try:
                    if self.server_mode and self.chroma_client:
                        # Server mode: just ensure collection exists
                        await self._get_or_create_chroma_collection(vector_db_name)
                        print(f"📦 ChromaDB collection '{vector_db_name}' ready (server mode)")
                        collection = None  # We'll use chroma_client directly
                    else:
                        # Local mode: get collection object
                        collection = await self._get_or_create_chroma_collection(vector_db_name)
                        print(f"📦 ChromaDB collection '{vector_db_name}' ready (local mode)")
                    
                    # Streamed batching: build, embed and add in chunks so file size grows incrementally
                    total_chunks = len(chunked_documents)
                    print(f"🔄 Processing {total_chunks} chunks for ChromaDB (streamed batches)...")
                    batch_size = int(self.config.get("chroma_batch_size", 2000))  # safety < 5461
                    total_batches = (total_chunks + batch_size - 1) // batch_size
                    db_dir = Path(self.config["vector_db_dir"]) / vector_db_name
                    sqlite_file = db_dir / "chroma.sqlite3"

                    for batch_start in range(0, total_chunks, batch_size):
                        batch_end = min(batch_start + batch_size, total_chunks)
                        current_batch = (batch_start // batch_size) + 1
                        print(f"  📦 Batch {current_batch}/{total_batches}: chunks {batch_start+1}–{batch_end}")

                        b_ids: List[str] = []
                        b_docs: List[str] = []
                        b_metas: List[Dict[str, Any]] = []
                        b_embs: List[List[float]] = []

                        for i, chunk in enumerate(chunked_documents[batch_start:batch_end], start=batch_start):
                            try:
                                doc_id = str(chunk.get("chunk_id") or uuid.uuid4())
                                content = str(chunk.get("content", ""))
                                if not content:
                                    continue
                                meta = {
                                    **(chunk.get("metadata", {}) or {}),
                                    "title": chunk.get("title", "Untitled"),
                                    "source": chunk.get("source", vector_db_name),
                                    "indexed_at": datetime.now().isoformat()
                                }
                                # Clean metadata types for ChromaDB
                                cleaned_meta: Dict[str, Any] = {}
                                for k, v in meta.items():
                                    if v is None:
                                        continue
                                    if isinstance(v, (str, int, float, bool)):
                                        cleaned_meta[k] = v
                                    else:
                                        try:
                                            cleaned_meta[k] = json.dumps(v, ensure_ascii=False)
                                        except Exception:
                                            cleaned_meta[k] = str(v)
                                b_ids.append(doc_id)
                                b_docs.append(content)
                                b_metas.append(cleaned_meta)
                                # Embed per item (can later optimize to parallel)
                                emb = await self._create_embedding(content)
                                b_embs.append(emb)
                            except Exception as e:
                                self.logger.warning(f"Chroma prep failed for a chunk: {e}")
                                continue

                        if not b_ids:
                            print("  ⚠️ No valid documents in this batch")
                            continue

                        try:
                            if self.server_mode and self.chroma_client:
                                # Server mode: use async client
                                await self.chroma_client.add_to_collection(
                                    vector_db_name, b_ids, b_docs, b_metas, b_embs
                                )
                                print(f"  ✅ Batch {current_batch} added: {len(b_ids)} docs")
                            else:
                                # Local mode: use collection object
                                collection.add(ids=b_ids, documents=b_docs, metadatas=b_metas, embeddings=b_embs)
                                print(f"  ✅ Batch {current_batch} added: {len(b_ids)} docs")
                        except Exception as e:
                            print(f"  ⚠️ Batch {current_batch} add with embeddings failed, retrying without embeddings: {e}")
                            try:
                                if self.server_mode and self.chroma_client:
                                    # Server mode: use async client without embeddings
                                    await self.chroma_client.add_to_collection(
                                        vector_db_name, b_ids, b_docs, b_metas, []
                                    )
                                    print(f"  ✅ Batch {current_batch} added (without embeddings): {len(b_ids)} docs")
                                else:
                                    # Local mode: use collection object
                                    collection.add(ids=b_ids, documents=b_docs, metadatas=b_metas)
                                    print(f"  ✅ Batch {current_batch} added (without embeddings): {len(b_ids)} docs")
                            except Exception as e2:
                                print(f"  ❌ Batch {current_batch} failed: {e2}")
                                continue

                        indexed_count += len(b_ids)
                        # Report on-disk size for user observability
                        try:
                            if sqlite_file.exists():
                                size_mb = sqlite_file.stat().st_size / (1024 * 1024)
                                print(f"  💽 ChromaDB size: {size_mb:.2f} MB")
                        except Exception:
                            pass

                    print(f"✅ Successfully added {indexed_count} documents to ChromaDB (streamed)")
                except Exception as e:
                    print(f"❌ ChromaDB indexing failed for {vector_db_name}: {e}")
                    self.logger.warning(f"ChromaDB indexing failed for {vector_db_name}: {e}")

            # --- FAISS index per db_name ---
            use_faiss = FAISS_AVAILABLE and (str(self.config.get("vector_db_type", "chroma")).lower() in ["faiss", "both"]) 
            if use_faiss:
                print(f"🔍 Indexing with FAISS for {vector_db_name}...")
                try:
                    faiss_dir = Path(self.config["vector_db_dir"]) / vector_db_name
                    faiss_dir.mkdir(parents=True, exist_ok=True)
                    index_path = faiss_dir / "faiss.index"
                    meta_path = faiss_dir / "faiss_meta.json"
                    dim = getattr(self, "_emb_dim", 384)
                    
                    if index_path.exists():
                        print(f"📂 Loading existing FAISS index from {index_path}")
                        index = faiss.read_index(str(index_path))
                    else:
                        print(f"🆕 Creating new FAISS index with dimension {dim}")
                        index = faiss.IndexFlatIP(dim)
                    
                    # Load existing meta
                    id_to_meta: Dict[str, Dict[str, Any]] = {}
                    if meta_path.exists():
                        try:
                            with open(meta_path, 'r', encoding='utf-8') as f:
                                id_to_meta = json.load(f)
                            print(f"📋 Loaded {len(id_to_meta)} existing metadata entries")
                        except Exception:
                            id_to_meta = {}
                    
                    # Streamed batching for FAISS as well
                    total_chunks = len(chunked_documents)
                    print(f"🔄 Building FAISS vectors for {total_chunks} chunks (streamed batches)...")
                    faiss_batch_size = int(self.config.get("faiss_batch_size", 5000))

                    for batch_start in range(0, total_chunks, faiss_batch_size):
                        batch_end = min(batch_start + faiss_batch_size, total_chunks)
                        current_batch = (batch_start // faiss_batch_size) + 1
                        print(f"  🔢 FAISS batch {current_batch}: chunks {batch_start+1}–{batch_end}")

                        vecs: List[Any] = []
                        ids: List[str] = []
                        for i, chunk in enumerate(chunked_documents[batch_start:batch_end], start=batch_start):
                            try:
                                content = str(chunk.get("content", ""))
                                if not content:
                                    continue
                                emb = await self._create_embedding(content)
                                vecs.append(np.asarray(emb, dtype=np.float32))
                                cid = str(chunk.get("chunk_id") or uuid.uuid4())
                                ids.append(cid)
                                id_to_meta[cid] = {
                                    "metadata": chunk.get("metadata", {}),
                                    "content": content,
                                    "title": chunk.get("title", "Untitled")
                                }
                            except Exception as e:
                                self.logger.warning(f"FAISS prep failed for a chunk: {e}")
                                continue

                        if not vecs:
                            print("  ⚠️ No valid vectors in this FAISS batch")
                            continue

                        mat = np.vstack(vecs)
                        faiss.normalize_L2(mat)
                        index.add(mat)
                        # Persist after each batch so file size grows
                        faiss.write_index(index, str(index_path))
                        with open(meta_path, 'w', encoding='utf-8') as f:
                            json.dump(id_to_meta, f)
                        indexed_count += len(vecs)
                        try:
                            if index_path.exists():
                                size_mb = index_path.stat().st_size / (1024 * 1024)
                                print(f"  💽 FAISS index size: {size_mb:.2f} MB")
                        except Exception:
                            pass
                except Exception as e:
                    print(f"❌ FAISS indexing failed for {vector_db_name}: {e}")
                    self.logger.warning(f"FAISS indexing failed for {vector_db_name}: {e}")

            print(f"🎯 Indexing complete for {vector_db_name}: {indexed_count}/{len(chunked_documents)} documents indexed")
            
            return {
                "indexed_count": indexed_count,
                "vector_db": vector_db_name,
                "total_chunks": len(chunked_documents),
                "success_rate": indexed_count / len(chunked_documents) if chunked_documents else 0
            }
            
        except Exception as e:
            self.logger.error(f"Document indexing failed: {e}")
            raise
    
    async def _search_documents(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Search documents in vector database - server or local mode with caching"""
        try:
            query = input_data.get("query", "")
            vector_db_name = input_data.get("vector_db_name", "default_vector_db")
            max_results = input_data.get("max_results", self.config.get("max_results", 10))
            context = input_data.get("context", {})
            
            # Optional: run websearch on-the-fly for websearch source
            if vector_db_name == "websearch" and input_data.get("auto_websearch", False):
                try:
                    await self._websearch_and_index({"query": query, "max_results": max_results})
                except Exception as e:
                    self.logger.warning(f"Auto websearch failed: {e}")
            
            if not query:
                return {"documents": [], "total_found": 0}
            
            # Check cache first
            if self.cache:
                try:
                    cached_results = await self.cache.get_cached_results(query, vector_db_name, max_results)
                    if cached_results:
                        self.logger.info(f"Cache hit for query: {query[:50]}...")
                        return {
                            "documents": cached_results,
                            "total_found": len(cached_results),
                            "vector_db": vector_db_name,
                            "query": query,
                            "cached": True,
                            "mode": "cache"
                        }
                except Exception as e:
                    self.logger.warning(f"Cache get failed: {e}")
            
            # Try FAISS first (more stable than ChromaDB)
            if FAISS_AVAILABLE and str(self.config.get("vector_db_type", "chroma")).lower() in ["faiss", "both"]:
                try:
                    self.logger.info(f"Using FAISS for retrieval: {vector_db_name}")
                    result = await self._search_faiss(query, vector_db_name, max_results)
                    if result["total_found"] > 0:
                        # Cache results
                        if self.cache and result["documents"]:
                            try:
                                await self.cache.cache_results(query, vector_db_name, result["documents"])
                            except Exception as e:
                                self.logger.warning(f"Cache set failed: {e}")
                        return result
                except Exception as e:
                    self.logger.warning(f"FAISS search failed: {e}")
            
            # Fallback to ChromaDB local mode (with concurrency protection)
            if CHROMADB_AVAILABLE:
                try:
                    self.logger.info(f"Using ChromaDB local mode for retrieval: {vector_db_name}")
                    result = await self._search_chroma_local(query, vector_db_name, max_results)
                    if result["total_found"] > 0:
                        # Cache results
                        if self.cache and result["documents"]:
                            try:
                                await self.cache.cache_results(query, vector_db_name, result["documents"])
                            except Exception as e:
                                self.logger.warning(f"Cache set failed: {e}")
                        return result
                except Exception as e:
                    self.logger.warning(f"ChromaDB local search failed: {e}")
            
            # If all else fails, return empty results
            self.logger.warning(f"All retrieval methods failed for {vector_db_name}")
            return {
                "documents": [],
                "total_found": 0,
                "vector_db": vector_db_name,
                "query": query,
                "cached": False,
                "mode": "failed"
            }
            
            # Legacy server mode search (disabled due to concurrency issues)
            if self.server_mode and self.chroma_client:
                try:
                    # For existing collections, try local mode first
                    # This handles the case where collections are in subdirectories
                    local_collection = self._get_or_create_chroma_collection_local(vector_db_name)
                    if local_collection.count() > 0:
                        # Use local mode for existing collections
                        self.logger.info(f"Using local mode for existing collection: {vector_db_name}")
                        qemb = await self._create_embedding(query)
                        results = local_collection.query(
                            query_embeddings=[qemb],
                            n_results=max_results,
                            include=["documents", "metadatas", "distances"]
                        )
                        
                        documents = []
                        if results.get("documents") and results["documents"][0]:
                            for i, (doc, metadata, distance) in enumerate(zip(
                                results["documents"][0],
                                results["metadatas"][0],
                                results["distances"][0]
                            )):
                                similarity_score = 1.0 - (float(distance) / 2.0)
                                documents.append({
                                    "chunk_id": f"{vector_db_name}_chunk_{i}",
                                    "title": metadata.get("title", "Untitled"),
                                    "content": doc,
                                    "similarity_score": similarity_score,
                                    "metadata": metadata,
                                    "source": metadata.get("source", vector_db_name),
                                    "vector_db": vector_db_name
                                })
                        
                        return {
                            "documents": documents,
                            "total_found": len(documents),
                            "vector_db": vector_db_name,
                            "query": query,
                            "cached": False,
                            "mode": "local_fallback"
                        }
                    
                    # If local collection is empty, try server mode
                    # Ensure collection exists
                    await self.chroma_client.create_collection(
                        vector_db_name,
                        metadata={"description": f"Vector DB for {vector_db_name}"}
                    )
                    
                    # Create query embedding
                    query_embedding = await self._create_embedding(query)
                    
                    # Query collection
                    results = await self.chroma_client.query_collection(
                        vector_db_name,
                        [query_embedding],
                        n_results=max_results
                    )
                    
                    documents = []
                    if results.get("documents") and results["documents"][0]:
                        for i, (doc, metadata, distance) in enumerate(zip(
                            results["documents"][0],
                            results["metadatas"][0],
                            results["distances"][0]
                        )):
                            similarity_score = 1.0 - (float(distance) / 2.0)
                            documents.append({
                                "chunk_id": f"{vector_db_name}_chunk_{i}",
                                "title": metadata.get("title", "Untitled"),
                                "content": doc,
                                "similarity_score": similarity_score,
                                "metadata": metadata,
                                "source": metadata.get("source", vector_db_name),
                                "vector_db": vector_db_name
                            })
                    
                    # Cache results
                    if self.cache and documents:
                        await self.cache.cache_results(query, vector_db_name, max_results, documents)
                    
                    return {
                        "documents": documents,
                        "total_found": len(documents),
                        "vector_db": vector_db_name,
                        "query": query,
                        "cached": False,
                        "mode": "server"
                    }
                    
                except Exception as e:
                    self.logger.warning(f"Server mode search failed, falling back to local: {e}")
                    # Fall through to local mode
            
            # Local mode search (existing implementation)
            # Initialize vector database if not exists
            if vector_db_name not in self.vector_dbs:
                await self._initialize_vector_db(vector_db_name)
            
            vector_db = self.vector_dbs[vector_db_name]
            
            # Try ChromaDB local
            chroma_results: List[Dict[str, Any]] = []
            use_chroma = CHROMADB_AVAILABLE and (str(self.config.get("vector_db_type", "chroma")).lower() in ["chroma", "both"]) 
            if use_chroma:
                try:
                    collection = self._get_or_create_chroma_collection_local(vector_db_name)
                    # Use our own query embedding since collection has no embedding function
                    qemb = await self._create_embedding(query)
                    results = collection.query(
                        query_embeddings=[qemb],
                        n_results=max_results,
                        include=["documents", "metadatas", "distances"]
                    )
                    if results.get("documents") and results["documents"][0]:
                        for i, (doc, metadata, distance) in enumerate(zip(
                            results["documents"][0],
                            results["metadatas"][0],
                            results["distances"][0]
                        )):
                            similarity_score = 1.0 - (float(distance) / 2.0)
                            chroma_results.append({
                                "chunk_id": f"{vector_db_name}_chunk_{i}",
                                "title": metadata.get("title", "Untitled"),
                                "content": doc,
                                "similarity_score": similarity_score,
                                "metadata": metadata,
                                "source": metadata.get("source", vector_db_name),
                                "vector_db": vector_db_name
                            })
                except Exception as e:
                    self.logger.warning(f"ChromaDB search failed for {vector_db_name}: {e}")

            # Try FAISS local index
            faiss_results: List[Dict[str, Any]] = []
            use_faiss = FAISS_AVAILABLE and (str(self.config.get("vector_db_type", "chroma")).lower() in ["faiss", "both"]) 
            if use_faiss:
                try:
                    faiss_dir = Path(self.config["vector_db_dir"]) / vector_db_name
                    index_path = faiss_dir / "faiss.index"
                    meta_path = faiss_dir / "faiss_meta.json"
                    if index_path.exists() and meta_path.exists():
                        index = faiss.read_index(str(index_path))
                        with open(meta_path, 'r', encoding='utf-8') as f:
                            id_to_meta = json.load(f)
                        # Embed query
                        query_embedding = await self._create_embedding(query)
                        query_vec = np.array([query_embedding], dtype=np.float32)
                        faiss.normalize_L2(query_vec)
                        scores, indices = index.search(query_vec, min(max_results, index.ntotal))
                        id_list = list(id_to_meta.keys())
                        for score, idx in zip(scores[0], indices[0]):
                            if int(idx) == -1:
                                break
                            chunk_id = id_list[int(idx)] if int(idx) < len(id_list) else f"chunk_{idx}"
                            chunk_data = id_to_meta.get(chunk_id, {})
                            faiss_results.append({
                                "chunk_id": chunk_id,
                                "title": chunk_data.get("title", "Untitled"),
                                "content": chunk_data.get("content", ""),
                                "similarity_score": float(score),
                                "metadata": chunk_data.get("metadata", {}),
                                "source": chunk_data.get("metadata", {}).get("source", vector_db_name),
                                "vector_db": f"{vector_db_name}_faiss"
                            })
                except Exception as e:
                    self.logger.warning(f"FAISS search failed for {vector_db_name}: {e}")

            # Fallback to in-memory simple store (legacy)
            legacy_results: List[Dict[str, Any]] = []
            try:
                if vector_db_name not in self.vector_dbs:
                    await self._initialize_vector_db(vector_db_name)
                vector_db = self.vector_dbs[vector_db_name]
                if vector_db:
                    query_embedding = await self._create_embedding(query)
                    for doc_id, doc_data in vector_db.items():
                        sim = self._calculate_similarity(query_embedding, doc_data.get("embedding", [0.0] * getattr(self, "_emb_dim", 384)))
                        legacy_results.append({
                            "chunk_id": doc_id,
                            "title": doc_data.get("title", "Untitled"),
                            "content": doc_data.get("content", ""),
                            "similarity_score": sim,
                            "metadata": doc_data.get("metadata", {}),
                            "source": doc_data.get("metadata", {}).get("source", vector_db_name),
                            "vector_db": vector_db_name
                        })
                    legacy_results.sort(key=lambda x: x.get("similarity_score", 0.0), reverse=True)
                    legacy_results = legacy_results[:max_results]
            except Exception as e:
                self.logger.warning(f"Legacy search failed for {vector_db_name}: {e}")

            # Prefer FAISS, then Chroma, then legacy
            search_results = faiss_results or chroma_results or legacy_results
            
            # Cache results
            if self.cache and search_results:
                await self.cache.cache_results(query, vector_db_name, max_results, search_results)
            
            # Apply full text retrieval if enabled
            if self.config.get("enable_full_text_retrieval", False):
                self.logger.info("📄 Applying full text retrieval to search results...")
                processed_results = []
                for result in search_results:
                    processed_result = await self._retrieve_full_document(result, vector_db_name)
                    processed_results.append(processed_result)
                
                # Log retrieval statistics
                full_docs = sum(1 for r in processed_results if r.get("is_full_document", False))
                chunks = len(processed_results) - full_docs
                self.logger.info(f"📊 Search results: {full_docs} full documents, {chunks} chunks")
                
                return {
                    "documents": processed_results,
                    "total_found": len(processed_results),
                    "vector_db": vector_db_name,
                    "query": query,
                    "context": context,
                    "cached": False,
                    "mode": "local"
                }
            
            return {
                "documents": search_results,
                "total_found": len(search_results),
                "vector_db": vector_db_name,
                "query": query,
                "context": context,
                "cached": False,
                "mode": "local"
            }
            
        except Exception as e:
            self.logger.error(f"Document search failed: {e}")
            raise
    
    async def _retrieve_full_document(self, chunk_result: Dict[str, Any], vector_db_name: str) -> Dict[str, Any]:
        """Retrieve the full document if full text retrieval is enabled.
        
        Args:
            chunk_result: The chunk result from search
            vector_db_name: Name of the vector database
            
        Returns:
            The result with either full content or chunk content
        """
        if not self.config.get("enable_full_text_retrieval", False):
            return chunk_result
        
        try:
            # Get the full document content from the vector database
            full_content = await self._get_full_document_content(chunk_result, vector_db_name)
            
            if full_content:
                # Return full document
                self.logger.info(f"📄 Returning full document for {vector_db_name}")
                return {
                    **chunk_result,
                    "content": full_content,
                    "is_full_document": True,
                    "original_chunk_content": chunk_result.get("content", ""),
                    "retrieval_type": "full_document"
                }
            else:
                # Return chunk with flag
                return {
                    **chunk_result,
                    "is_full_document": False,
                    "retrieval_type": "relevant_section"
                }
                
        except Exception as e:
            self.logger.warning(f"⚠️ Failed to retrieve full document for {vector_db_name}: {e}")
            # Return original chunk on error
            return {
                **chunk_result,
                "is_full_document": False,
                "retrieval_type": "relevant_section",
                "error": str(e)
            }
    
    async def _get_full_document_content(self, chunk_result: Dict[str, Any], vector_db_name: str) -> Optional[str]:
        """Get the full document content from the vector database.
        
        Args:
            chunk_result: The chunk result from search
            vector_db_name: Name of the vector database
            
        Returns:
            Full document content if available, None otherwise
        """
        try:
            if vector_db_name not in self.vector_dbs:
                return None
            
            vector_db = self.vector_dbs[vector_db_name]
            
            # Try to find the original document that contains this chunk
            chunk_id = chunk_result.get("chunk_id", "")
            chunk_index = chunk_result.get("metadata", {}).get("chunk_index", 0)
            title = chunk_result.get("title", "")
            
            # Look for documents with the same title but different chunk indices
            full_content = ""
            for doc_id, doc_data in vector_db.items():
                if (doc_data.get("title") == title and 
                    doc_data.get("metadata", {}).get("chunk_index") == 0):  # First chunk usually contains full content
                    full_content = doc_data.get("content", "")
                    break
            
            if full_content:
                self.logger.debug(f"📄 Found full document content for {title}")
                return full_content
            
            return None
            
        except Exception as e:
            self.logger.warning(f"⚠️ Failed to get full document content for {vector_db_name}: {e}")
            return None
    
    async def _retrieve_documents(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Retrieve documents with additional processing."""
        try:
            # This is essentially the same as search but with additional processing
            search_result = await self._search_documents(input_data)
            
            # Add any additional retrieval processing here
            # For example, document expansion, context enhancement, etc.
            
            return search_result
            
        except Exception as e:
            self.logger.error(f"Document retrieval failed: {e}")
            raise
    
    async def _initialize_vector_db(self, db_name: str):
        """Initialize a vector database."""
        try:
            if db_name not in self.vector_dbs:
                self.vector_dbs[db_name] = {}
                self.logger.info(f"Initialized vector database: {db_name}")
            # Also prepare Chroma collection
            if CHROMADB_AVAILABLE:
                _ = await self._get_or_create_chroma_collection(db_name)
        except Exception as e:
            self.logger.error(f"Failed to initialize vector database {db_name}: {e}")
            raise

    async def _websearch_and_index(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Run websearch for query, save results under data/websearch, chunk and index."""
        query = input_data.get("query", "").strip()
        max_results = int(input_data.get("max_results", 20))
        if not query:
            return {"status": "error", "error": "Query required"}
        if not self.websearch_tool:
            return {"status": "skipped", "reason": "websearch tool unavailable"}
        # Ensure websearch dir exists
        try:
            Path(self.config.get("websearch_dir", os.path.join("data", "websearch"))).mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        # Execute websearch
        ws_res = await self.websearch_tool.execute({
            "query": query,
            "search_type": "web",
            "max_results": max_results,
            "save_to_json": True,
            "store_in_vector_db": False
        })
        saved_path = ws_res.get("json_file_path")
        total = ws_res.get("total_results", 0)
        print(f"🌐 Websearch fetched {total} results; saved to {saved_path}")
        # Convert results to documents and chunk/index
        docs: List[Dict[str, Any]] = []
        for r in ws_res.get("results", [])[:max_results]:
            title = r.get("title", "")
            snippet = r.get("full_content") or r.get("snippet", "")
            content = (title + "\n\n" + snippet).strip() if title else snippet
            if not content:
                continue
            docs.append({
                "id": r.get("id") or f"ws_{uuid.uuid4().hex}",
                "title": title or "Web Result",
                "content": content,
                "source": "websearch",
                "metadata": {
                    "url": r.get("url", ""),
                    "domain": r.get("domain", ""),
                    "doi": r.get("metadata", {}).get("doi", ""),
                    "credibility_score": r.get("credibility_score", 0.0),
                    "search_query": query,
                }
            })
        chunked = await self._chunk_unstructured_documents({"documents": docs})
        if chunked.get("chunks"):
            idx = await self._index_documents({"chunked_documents": chunked["chunks"], "vector_db_name": "websearch"})
        else:
            idx = {"indexed_count": 0}
        return {"status": "success", "saved": saved_path, "indexed": idx, "total_results": total}

    async def _get_or_create_chroma_collection(self, db_name: str):
        """Get or create collection - server mode or local mode"""
        if self.server_mode and self.chroma_client:
            try:
                # Try to get existing collection
                return await self.chroma_client.get_collection(db_name)
            except Exception:
                # Create if doesn't exist
                return await self.chroma_client.create_collection(
                    db_name, 
                    metadata={"description": f"Vector DB for {db_name}"}
                )
        else:
            # Fallback to local mode
            return self._get_or_create_chroma_collection_local(db_name)

    async def _search_faiss(self, query: str, vector_db_name: str, max_results: int = 10) -> Dict[str, Any]:
        """Search using FAISS (more stable than ChromaDB)"""
        try:
            import faiss
            import numpy as np
            
            # Load FAISS index
            faiss_path = Path(self.config["vector_db_dir"]) / vector_db_name
            index_file = faiss_path / "faiss.index"
            meta_file = faiss_path / "faiss_meta.json"
            
            if not index_file.exists() or not meta_file.exists():
                self.logger.warning(f"FAISS files not found for {vector_db_name}")
                return {"documents": [], "total_found": 0, "vector_db": vector_db_name, "query": query, "mode": "faiss_not_found"}
            
            # Load index and metadata
            index = faiss.read_index(str(index_file))
            with open(meta_file, 'r') as f:
                id_to_meta = json.load(f)
            
            # Create query embedding
            query_embedding = await self._create_embedding(query)
            query_vector = np.array([query_embedding], dtype=np.float32)
            faiss.normalize_L2(query_vector)
            
            # Search
            scores, indices = index.search(query_vector, min(max_results, index.ntotal))
            
            documents = []
            id_list = list(id_to_meta.keys())
            
            for score, idx in zip(scores[0], indices[0]):
                if int(idx) == -1:  # Invalid index
                    break
                    
                if int(idx) < len(id_list):
                    chunk_id = id_list[int(idx)]
                    chunk_data = id_to_meta.get(chunk_id, {})
                    similarity_score = float(score)
                    
                    documents.append({
                        "chunk_id": chunk_id,
                        "title": chunk_data.get("title", "Untitled"),
                        "content": chunk_data.get("content", ""),
                        "similarity_score": similarity_score,
                        "metadata": chunk_data.get("metadata", {}),
                        "source": chunk_data.get("metadata", {}).get("source", vector_db_name),
                        "vector_db": vector_db_name
                    })
            
            return {
                "documents": documents,
                "total_found": len(documents),
                "vector_db": vector_db_name,
                "query": query,
                "cached": False,
                "mode": "faiss"
            }
            
        except Exception as e:
            self.logger.warning(f"FAISS search failed: {e}")
            return {"documents": [], "total_found": 0, "vector_db": vector_db_name, "query": query, "mode": "faiss_error"}
    
    async def _search_chroma_local(self, query: str, vector_db_name: str, max_results: int = 10) -> Dict[str, Any]:
        """Search using ChromaDB local mode with concurrency protection"""
        try:
            collection = self._get_or_create_chroma_collection_local(vector_db_name)
            qemb = await self._create_embedding(query)
            results = collection.query(
                query_embeddings=[qemb],
                n_results=max_results,
                include=["documents", "metadatas", "distances"]
            )
            
            documents = []
            if results.get("documents") and results["documents"][0]:
                for i, (doc, metadata, distance) in enumerate(zip(
                    results["documents"][0],
                    results["metadatas"][0],
                    results["distances"][0]
                )):
                    similarity_score = 1.0 - (float(distance) / 2.0)
                    documents.append({
                        "chunk_id": f"{vector_db_name}_chunk_{i}",
                        "title": metadata.get("title", "Untitled"),
                        "content": doc,
                        "similarity_score": similarity_score,
                        "metadata": metadata,
                        "source": metadata.get("source", vector_db_name),
                        "vector_db": vector_db_name
                    })
            
            return {
                "documents": documents,
                "total_found": len(documents),
                "vector_db": vector_db_name,
                "query": query,
                "cached": False,
                "mode": "chroma_local"
            }
            
        except Exception as e:
            self.logger.warning(f"ChromaDB local search failed: {e}")
            return {"documents": [], "total_found": 0, "vector_db": vector_db_name, "query": query, "mode": "chroma_error"}

    def _get_or_create_chroma_collection_local(self, db_name: str):
        """Original local ChromaDB implementation"""
        if not CHROMADB_AVAILABLE:
            raise RuntimeError("ChromaDB not available")
        if db_name in self.chroma_clients:
            return self.chroma_clients[db_name]
        db_path = Path(self.config["vector_db_dir"]) / db_name
        db_path.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(db_path))
        try:
            collection = client.get_collection(name=db_name)
        except Exception:
            collection = client.create_collection(name=db_name, metadata={"description": f"Vector DB for {db_name}"})
        self.chroma_clients[db_name] = collection
        return collection
    
    async def _create_embedding(self, text: str) -> List[float]:
        """Create embedding for text using SentenceTransformers if available."""
        try:
            if self._st_model is not None:
                vec = self._st_model.encode([text], normalize_embeddings=True)
                row = vec[0]
                # Handle numpy array or list
                emb_list = row.tolist() if hasattr(row, "tolist") else row
                return [float(x) for x in emb_list]
            # Fallback: zero vector of expected dimension
            return [0.0] * getattr(self, "_emb_dim", 384)
        except Exception as e:
            self.logger.error(f"Embedding creation failed: {e}")
            return [0.0] * getattr(self, "_emb_dim", 384)
    
    def _calculate_similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """Calculate similarity between two embeddings (cosine similarity)."""
        try:
            if len(embedding1) != len(embedding2):
                return 0.0
            
            # Calculate cosine similarity
            dot_product = sum(a * b for a, b in zip(embedding1, embedding2))
            norm1 = sum(a * a for a in embedding1) ** 0.5
            norm2 = sum(b * b for b in embedding2) ** 0.5
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            similarity = dot_product / (norm1 * norm2)
            return max(0.0, min(1.0, similarity))  # Clamp to [0, 1]
            
        except Exception as e:
            self.logger.error(f"Similarity calculation failed: {e}")
            return 0.0

    async def re_rank_per_source(self, query: str, source_to_results: Dict[str, List[Dict[str, Any]]], top_k: int) -> Dict[str, List[Dict[str, Any]]]:
        """Re-rank results per data source using CohereRerank if available, otherwise cosine similarity.

        Do NOT mix sources. For each source in source_to_results, re-rank its list and
        return the top_k for that source.
        """
        try:
            ranked: Dict[str, List[Dict[str, Any]]] = {}
            # Cohere reranker (LangChain integration) optional
            reranker = None
            if COHERE_RERANK_AVAILABLE:
                try:
                    reranker = CohereRerank()  # relies on COHERE_API_KEY env var
                except Exception as e:
                    self.logger.warning(f"CohereRerank initialization failed: {e}")
                    reranker = None

            for source, results in source_to_results.items():
                if not results:
                    ranked[source] = []
                    continue
                # Use reranker if available
                if reranker is not None:
                    try:
                        docs = [r.get("content", "") for r in results]
                        # LangChain reranker expects a query and list of documents
                        reranked = reranker.rerank(query, docs)
                        # reranked returns list of (doc, score, index) depending on implementation
                        # Build mapping by original index
                        scored: List[Tuple[int, float]] = []
                        for item in reranked:
                            try:
                                idx = getattr(item, 'index', None)
                                score = float(getattr(item, 'relevance_score', 0.0))
                                if idx is None:
                                    # fallback: attempt to align
                                    idx = reranked.index(item)
                                scored.append((int(idx), score))
                            except Exception:
                                continue
                        # Sort by score desc
                        scored.sort(key=lambda x: x[1], reverse=True)
                        top_items: List[Dict[str, Any]] = []
                        for idx, score in scored[:top_k]:
                            if 0 <= idx < len(results):
                                enriched = {**results[idx], "re_rank_score": score}
                                top_items.append(enriched)
                        ranked[source] = top_items
                        continue
                    except Exception as e:
                        self.logger.warning(f"Cohere re-ranking failed for {source}: {e}")
                        # fall through to cosine ranking

                # Fallback: cosine with our embedding
                try:
                    query_emb = await self._create_embedding(query)
                    scored_local: List[Tuple[float, Dict[str, Any]]] = []
                    for r in results:
                        content = r.get("content", "")
                        emb = await self._create_embedding(content)
                        sim = self._calculate_similarity(query_emb, emb)
                        scored_local.append((sim, r))
                    scored_local.sort(key=lambda x: x[0], reverse=True)
                    ranked[source] = [{**r, "re_rank_score": s} for s, r in scored_local[:top_k]]
                except Exception as e:
                    self.logger.warning(f"Cosine re-ranking failed for {source}: {e}")
                    ranked[source] = results[:top_k]

            return ranked
        except Exception as e:
            self.logger.error(f"Per-source re-ranking failed: {e}")
            return {source: results[:top_k] for source, results in source_to_results.items()}
    
    def get_capabilities(self) -> Dict[str, Any]:
        """Get tool capabilities and configuration."""
        operations = [
            "chunk",
            "chunk_scraped_json",
            "chunk_unstructured",
            "index",
            "search",
            "retrieve"
        ]
        
        # Add integrated tool operations if available
        if self.scraper_factory:
            operations.append("scrape_literature")
        if self.full_text_downloader:
            operations.append("fetch_full_text")
        
        return {
            "tool_name": self.tool_name,
            "tool_type": self.tool_type,
            "operations": operations,
            "config": self.config,
            "integrated_tools_enabled": self.config.get("enable_integrated_tools", True),
            "scraper_available": self.scraper_factory is not None,
            "fetch_articles_available": self.full_text_downloader is not None,
            "status": "active"
        }
    
    def has_integrated_tools(self) -> bool:
        """Check if integrated tools are available and enabled."""
        return (self.config.get("enable_integrated_tools", True) and 
                TOOLS_AVAILABLE and 
                (self.scraper_factory is not None or self.full_text_downloader is not None)) 
