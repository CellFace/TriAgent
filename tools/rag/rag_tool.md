## TriAgent RAG: Tooling and Usage

### Overview
- **Core logic**: `rag_tool.py` defines `EnhancedRAGTool` that performs chunking, embedding, indexing (Chroma/FAISS), search, per-source re-ranking, optional full-text fetching from DOIs, and optional web search ingestion.
- **Runner interface**: `rag_tool_runner.py` is a thin wrapper that sets paths/config, syncs/indexes sources, optionally runs web search for the query, runs retrieval, and returns the retrieval dictionary. It also silently saves a copy under `data/retrieval/<uuid>/retrieval.json`.

### Data directories (resolved under `framework/triagent_framework/data` by default)
- `scraping/scraped/biorxiv`, `scraping/scraped/medrxiv`: scraped JSON article files.
- `fetched_full_text`: locally stored full-text articles.
- `external_resources`: user-provided documents (pdf, docx, txt, json, …).
- `websearch`: JSON files saved by web search integration.
- `vector_databases`: persistent vector DB roots
  - `scraped_articles`, `fetched_articles`, `external`, `websearch`, `literature`
- `rag_cache`: internal caches (e.g., ingest state file).
- `retrieval/<uuid>/retrieval.json`: saved retrieval outputs per run (silent).

You can override the data root with `TRIAGENT_DATA_DIR` or by passing paths via the runner config.

### Embeddings
- Model: `sentence-transformers/all-MiniLM-L6-v2` (auto-loaded if available).
- Dimension detected dynamically (typically 384) with L2-normalized vectors.

### Chunking strategies
- Scraped JSON (BioRxiv/MedRxiv):
  - Recursively discovers all `.json` files in `scraping/scraped/{biorxiv,medrxiv}`.
  - Each article is chunked as "title + abstract"; if too long, split with ~10% overlap and title prepended to each part.
  - Rich metadata: `uuid/id`, `title`, `doi`, `url`, `authors`, `date`, `search_term`, `scraped_at`, `chunk_index`, etc.
  - Stored under the `scraped_articles` vector database.
- Unstructured documents (fetched_full_text, external_resources, websearch):
  - Uses a recursive character splitter with ~10% overlap.
  - Light section header detection (e.g., ABSTRACT, INTRODUCTION, RESULTS, DISCUSSION).
  - Metadata includes: `uuid`, `title`, `section`, `url`, `doi`, `chunk_index`, `total_chunks`.

### Vector databases
- Default: **ChromaDB** persistent collections (one per source). Query uses explicit `query_embeddings`; indexing uses precomputed embeddings and batched `.add()`.
- Optional: **FAISS** (IndexFlatIP with normalized vectors). Saved to `vector_databases/<source>/faiss.index` with `faiss_meta.json` for content/metadata.
- Select via `TRIAGENT_VECTOR_DB` env var: `chroma` (default) | `faiss` | `both`.

### Retrieval and re-ranking
- Retrieval is performed per source. For each source:
  - Retrieve top `M` chunks, then re-rank within that source.
  - Re-ranker: Cohere (if `COHERE_API_KEY` set); otherwise cosine similarity via the embedding model.
  - Return top `N` per source.
- Parameters: `M` and `N` controlled via env `PER_SOURCE_M`, `PER_SOURCE_N` or runner config.

### Full-text fetch pipeline (scraped → full text → re-query)
- When `scraped_articles` returns results containing DOIs, the tool attempts to fetch full-text for up to `M - current_fetched_hits` articles.
- Each DOI is attempted up to 3 times (with ~1s delay between attempts), then chunked/indexed under `fetched_articles` and the source is re-queried.

### Web search integration
- The runner triggers `websearch_and_index` for the query before retrieval.
- Results are saved as JSON under `data/websearch`, then chunked and indexed under the `websearch` vector DB.
- Requires a configured web search tool (e.g., Tavily; set `TAVILY_API_KEY`).

### Incremental sync
- On each run, the runner calls `sync_sources`, which scans configured folders and indexes discovered content into the appropriate vector DBs. A lightweight ingest checkpoint is stored under `rag_cache/ingest_state.json`.

---

## File structure and key APIs

### `rag_tool.py`
- Class: `EnhancedRAGTool`
  - `execute({operation, ...})` routes to the operations below and returns a dictionary result.
  - Operations used by the runner:
    - `sync_sources`: scan, chunk, and index all configured sources.
    - `websearch_and_index`: run web search for the query, save JSON, chunk and index into `websearch` DB.
    - `retrieve_per_source`: retrieve `M` per source, re-rank per source, return top `N` per source. If DOIs found in `scraped_articles`, attempt full-text fetch, index into `fetched_articles`, and re-query.
  - Output schema of `retrieve_per_source`:
    - `{ "status": "success", "query": str, "per_source_results": {<source>: [<chunk> ...]}, "params": {"M": int, "N": int} }`
  - Chunk schema:
    - `{ "chunk_id": str, "title": str, "content": str, "source": str, "metadata": { ... }, "re_rank_score": float? }`

### `rag_tool_runner.py`
- Responsibilities:
  - Resolve paths, ensure directories exist, load `.env`.
  - Configure and instantiate `EnhancedRAGTool`.
  - Execute: `sync_sources` → `websearch_and_index(query)` → `retrieve_per_source(query, M, N)`.
  - Return the retrieval dictionary, and print a concise per-source summary to stdout.
  - Save a copy of the full retrieval payload to `data/retrieval/<uuid>/retrieval.json` (no path print).
- Programmatic API:
  - `run_rag(query: str) -> dict` — synchronous helper that returns the retrieval dictionary.

---

## How to use

### Command line
```bash
python framework/triagent_framework/tools/rag/rag_tool_runner.py "Your research query here"
```

Environment overrides (optional):
- `TRIAGENT_DATA_DIR` — override data root (`framework/triagent_framework/data` by default)
- `TRIAGENT_VECTOR_DB` — `chroma` | `faiss` | `both`
- `PER_SOURCE_M` — retrieval per source (default 20)
- `PER_SOURCE_N` — return per source (default 5)
- `TRIAGENT_MAX_ARTICLES` — limit JSON articles processed per source (0 = no limit)
- `COHERE_API_KEY` — enables Cohere Reranker
- `TAVILY_API_KEY` — enables web search

### Programmatic
```python
from framework.triagent_framework.tools.rag.rag_tool_runner import run_rag

query = "Patients having bacterial infections likely to have higher amounts of platelet micro aggregates"
result = run_rag(query)

# Access chunks per source
per_source = result["per_source_results"]
for source, items in per_source.items():
    for doc in items:
        text = doc["content"]
        title = doc.get("title")
        meta = doc.get("metadata", {})
        doi = meta.get("doi")
        url = meta.get("url")
        section = meta.get("section")
        score = doc.get("re_rank_score")
        # use as needed
```

### Expected return shape
```json
{
  "status": "success",
  "query": "...",
  "per_source_results": {
    "scraped_articles": [
      {
        "chunk_id": "...",
        "title": "...",
        "content": "...",
        "metadata": {"doi": "...", "url": "...", "uuid": "...", "authors": [...], "date": "...", "section": "..."},
        "source": "scraped_articles",
        "re_rank_score": 0.91
      }
    ],
    "fetched_articles": [ ... ],
    "external": [ ... ],
    "websearch": [ ... ]
  },
  "params": {"M": 20, "N": 5}
}
```

---

## Notes and tips
- ChromaDB indexing is batched to respect backend limits; large corpora may take time on first run.
- The runner always performs `sync_sources` first to ensure new files are processed.
- Full-text fetch uses DOIs from `scraped_articles`; each DOI is attempted up to 3 times with ~1s delay.
- For macOS/Linux, `.doc` extraction via `win32com.client` is disabled (Windows-only); PDFs and DOCX are supported cross-platform.

