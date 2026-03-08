# Trademarkia — Semantic Search System

A lightweight semantic search system over the [20 Newsgroups dataset](https://archive.ics.uci.edu/dataset/113/twenty+newsgroups) with four components:

1. **Embedding & Vector Database** — sentence-transformer embeddings persisted in ChromaDB  
2. **Fuzzy Clustering** — soft document assignments via Fuzzy C-Means (FCM)  
3. **Semantic Cache** — cluster-indexed similarity cache, built from first principles  
4. **FastAPI Service** — live REST API with proper state management  

---

## Quick Start

### Local (venv)

```bash
# 1. Clone and create virtual environment
git clone <repo-url>
cd semantic-search
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run ingestion (one-time, ~5–10 min on CPU)
python -m scripts.ingest

# 4. Start the API
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The API is now live at **http://localhost:8000**.  
Interactive docs: **http://localhost:8000/docs**

### Docker

```bash
# Build and start (ingestion runs automatically on first launch)
docker compose up --build

# Or without compose (recommended: Docker named volume)
docker build -t semantic-search .
docker volume create semantic-search-data
docker run -p 8000:8000 -v semantic-search-data:/app/data semantic-search

# Optional bind mount (ensure host directory is writable by UID 1001 first)
mkdir -p data && sudo chown -R 1001:1001 data
docker run -p 8000:8000 -v $(pwd)/data:/app/data semantic-search
```

---

## API Endpoints

### `POST /query`

Embed a natural-language query, check the semantic cache, and return results.

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the arguments for and against gun control?"}'
```

**Cache miss** response:
```json
{
  "query": "What are the arguments for and against gun control?",
  "cache_hit": false,
  "matched_query": null,
  "similarity_score": null,
  "result": {
    "query": "...",
    "top_results": [
      {"text": "...", "category": "talk.politics.guns", "cosine_similarity": 0.87},
      ...
    ],
    "result_count": 5
  },
  "dominant_cluster": 4
}
```

**Cache hit** response (after a semantically similar query):
```json
{
  "query": "What are people saying about firearm legislation?",
  "cache_hit": true,
  "matched_query": "What are the arguments for and against gun control?",
  "similarity_score": 0.8831,
  "result": { ... },
  "dominant_cluster": 4
}
```

---

### `GET /cache/stats`

```bash
curl http://localhost:8000/cache/stats
```

```json
{
  "total_entries": 42,
  "hit_count": 17,
  "miss_count": 25,
  "hit_rate": 0.405
}
```

---

### `DELETE /cache`

```bash
curl -X DELETE http://localhost:8000/cache
```

```json
{"status": "ok", "message": "Cache flushed and statistics reset."}
```

---

### Bonus endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Service readiness, doc count, cache size |
| `POST` | `/cache/threshold` | Update similarity threshold at runtime |
| `POST` | `/cache/threshold/explain` | Show threshold sweep for a query |

**Threshold sweep** (diagnostic — shows what each threshold value would return):
```bash
curl -X POST http://localhost:8000/cache/threshold/explain \
  -H "Content-Type: application/json" \
  -d '{"query": "firearm legislation"}'
```
```json
{
  "query": "firearm legislation",
  "current_threshold": 0.82,
  "threshold_sweep": {
    "0.7":  "What are the arguments for and against gun control?",
    "0.75": "What are the arguments for and against gun control?",
    "0.80": "What are the arguments for and against gun control?",
    "0.82": "What are the arguments for and against gun control?",
    "0.85": null,
    "0.90": null,
    "0.95": null
  }
}
```

---

## Design Decisions

### Embedding Model: `all-MiniLM-L6-v2`

- **384-dim** output — rich enough to distinguish "gun legislation" from "space exploration"; compact enough for fast cosine search
- Distilled from a larger model: preserves semantic quality at ~1/3 compute
- Trained on 1B+ sentence pairs with a **contrastive objective** calibrated for cosine similarity — exactly what ChromaDB and the cache use
- ~22M parameters, runs well on CPU, ~4000 docs/sec inference

Rejected: `all-mpnet-base-v2` (3× slower, overkill), `ada-002` (API dependency, cost), TF-IDF (no semantic understanding).

### Vector Store: ChromaDB (local persistent)

- Zero infrastructure — no server process, just files on disk
- Built-in HNSW indexing with cosine distance
- Rich metadata filtering (by cluster, by newsgroup category)
- Handles 20k docs easily; scales to 1M+ without a rewrite

### Data Cleaning

| Decision | Rationale |
|----------|-----------|
| `remove=('headers', 'footers', 'quotes')` | Email metadata and quoted replies distort semantic clusters — a post about rockets shouldn't cluster differently because it was sent from `.mil` |
| Strip email addresses | Personal identifiers, not topic signal |
| Strip URLs | 30-year-old dead links add rare token noise |
| Min-length ≥ 50 chars | Empty replies after stripping destabilise cluster centroids |
| **Keep** punctuation, numbers | "9mm", "AK-47", "486DX" carry genuine topic signal |

### Fuzzy Clustering: FCM with k=15

The 20 newsgroup labels are not 20 distinct topics. Substantial semantic overlap exists:

```
comp.sys.ibm.pc.hardware + comp.sys.mac.hardware  →  "computer hardware"
rec.sport.baseball + rec.sport.hockey             →  "sport"  
talk.religion.misc + soc.religion.christian       →  "religion"
talk.politics.guns + talk.politics.misc           →  "politics"
```

The elbow analysis (`data/elbow_results.json`) sweeps k ∈ {5,7,…,23} and records the FCM objective (within-cluster variance) and silhouette score at each k. The objective plateaus between k=13–17; the silhouette score peaks at **k=15**. This is the evidence — not a convenience choice.

**Fuzziness parameter m=2**: standard value. m→1 approaches hard k-means (defeats the point); m→∞ makes all memberships equal (no discrimination).

**PCA to 64 dims before FCM**: (1) speed — ~6× fewer FLOPs per iteration; (2) denoising — the last ~300 PCA components of sentence-transformer embeddings carry very little variance and add distance noise.

### Semantic Cache

Built entirely from scratch: no Redis, no Memcached, no caching library.

**Data structures:**
- `List[CacheEntry]` — flat storage of all cached entries
- `Dict[cluster_id → List[entry_index]]` — inverted cluster index for O(N/k) lookup

**Similarity metric:** cosine similarity = dot product (because embeddings are L2-normalised). A cache hit requires `similarity ≥ threshold`.

**Cluster-aware lookup:**
1. Compute the query's dominant cluster
2. Only compare against cached entries in that cluster → O(N/k) instead of O(N)
3. Fallback: include the second cluster if its membership > 0.20 (catches boundary queries like "gun legislation" which sits between firearms and politics clusters)

**Threshold = 0.82 (default, tunable at runtime):**

| Threshold | Behaviour |
|-----------|-----------|
| 0.70 | Too permissive — false hits across unrelated topics |
| 0.80 | Solid paraphrase matching with minor false-positive risk |
| **0.82** | **Default** — catches rewrites, avoids cross-topic collisions |
| 0.85 | Conservative — misses many legitimate paraphrase matches |
| 0.90 | Near-duplicate detector only |
| 0.95 | Effectively a hash match |

The `/cache/threshold/explain` endpoint lets you observe this sweep live.

---

## Project Structure

```
semantic-search/
├── app/
│   ├── __init__.py
│   └── main.py              # FastAPI app, all endpoints
├── src/
│   ├── __init__.py
│   ├── config.py            # All constants and tunables
│   ├── preprocess.py        # Dataset loading and cleaning
│   ├── embedder.py          # sentence-transformer wrapper (singleton)
│   ├── vector_store.py      # ChromaDB wrapper
│   ├── clustering.py        # FCM from scratch + analysis utilities
│   ├── cache.py             # Semantic cache from scratch
│   └── search.py            # SearchService orchestrator
├── scripts/
│   └── ingest.py            # One-time ingestion pipeline
├── data/                    # Generated artefacts (not committed)
│   ├── embeddings.npy
│   ├── chroma_db/
│   ├── clusters/
│   │   └── pipeline.pkl
│   ├── elbow_results.json
│   └── cluster_analysis.json
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── docker-entrypoint.sh
└── README.md
```

---

## Artefacts produced by ingestion

| File | Contents |
|------|----------|
| `data/embeddings.npy` | (n, 384) float32 array of all document embeddings |
| `data/chroma_db/` | Persistent ChromaDB HNSW index |
| `data/clusters/pipeline.pkl` | Fitted PCA + FCM pipeline |
| `data/elbow_results.json` | k vs. objective + silhouette (cluster count evidence) |
| `data/cluster_analysis.json` | Per-cluster core documents, label distributions, boundary cases |
