# TKB Agentic RAG

Minimal Agentic RAG pipeline for an enterprise technical knowledge base.

The project combines:

- LangGraph agent orchestration
- Qwen OpenAI-compatible API
- Qdrant vector search
- BM25 lexical retrieval
- RRF fusion
- Cross-Encoder reranking
- Product-aware filtering across `product_family`, `product_line`, and `product_tags`

## Architecture

```text
User question
      |
      v
LangGraph agent (Qwen)
      |
      +--> search_knowledge(query, top_k, product?, doc_type?)
      |          |
      |          +--> Qdrant vector recall
      |          +--> BM25 recall
      |                   |
      |                   v
      |                RRF fusion
      |                   |
      |                   v
      |             Cross-Encoder rerank
      |                   |
      |                   v
      |          JSON list of evidence pages
      |
      +--> Sufficient evidence? -- no --> call search_knowledge again
      |
      +--> Final answer with source titles and URLs
```

The agent can search at most five rounds. After the limit, it must answer from the evidence already collected.

## Project layout

```text
agent_pipeline.py       LangGraph agent and CLI
tools/search_query.py   Hybrid retrieval tool
ingest_title_vectors.py Build the Qdrant title-only vector baseline
build_answer_text.py    Clean Confluence storage-format page content
tag_products.py         Add product metadata to page JSON files
.env.example            Configuration template
```

## Requirements

- Python 3.10+
- Qdrant server
- A Qwen API key
- A local BGE embedding model cache
- A local cross-encoder reranker model cache

Install Python dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For faster setup on a machine with existing PyTorch and Transformers:

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Configuration

```bash
cp .env.example .env
```

Fill in:

```dotenv
QWEN_API_KEY=your-key
```

The default Qwen endpoint is the DashScope OpenAI-compatible endpoint and the default model is `qwen-plus`. Override `QWEN_BASE_URL` and `QWEN_MODEL` when needed.

The retrieval defaults can also be configured:

```dotenv
QDRANT_URL=http://127.0.0.1:6333
QDRANT_COLLECTION=tkb_title_baseline
EMBEDDING_MODEL=BAAI/bge-small-zh-v1.5
RERANK_MODEL=mixedbread-ai/mxbai-rerank-xsmall-v1
MAX_SEARCHES=5
```

## Start Qdrant

Use the official Qdrant Docker image:

```bash
docker run --rm -p 6333:6333 -p 6334:6334 \
  -v "$PWD/qdrant_storage:/qdrant/storage" \
  qdrant/qdrant
```

Or run a local Qdrant binary with persistent storage:

```bash
QDRANT__STORAGE__STORAGE_PATH="$PWD/qdrant_storage" \
QDRANT__SERVICE__HTTP_PORT=6333 \
QDRANT__SERVICE__GRPC_PORT=6334 \
QDRANT__TELEMETRY_DISABLED=true \
qdrant
```

## Data preparation

This repository does not include the source knowledge-base data, the Qdrant storage directory, or the BM25 cache.

Provide your own compliant page JSON files with fields similar to:

```json
{
  "id": "123456",
  "title": "Example page title",
  "url": "https://example.com/pages/viewpage.action?pageId=123456",
  "space": {"key": "KB"},
  "path": ["Product", "Category"],
  "product_family": "ZWCAD",
  "product_line": "ZWCAD Mechanical",
  "product_tags": ["ZWCAD"],
  "answer_text": "Cleaned page content..."
}
```

Typical preparation flow:

```bash
python tag_products.py
python build_answer_text.py
python ingest_title_vectors.py
```

The actual ingest commands and paths depend on your data. The retrieval tool builds a local BM25 corpus from the Qdrant payload and caches it under `.cache/`.

If the Qdrant collection changes but the point count stays the same, delete `.cache/tkb_bm25_corpus.json.gz` to rebuild the BM25 cache.

## Run

```bash
python agent_pipeline.py "How do I fix missing fonts in a drawing?"
```

Or start the interactive prompt:

```bash
python agent_pipeline.py
```

## Retrieval details

The tool is named `search_knowledge` and lives in `tools/search_query.py`.

1. Vector recall: BGE title embedding against Qdrant.
2. BM25 recall: tokenized title plus answer text.
3. RRF: fuse both ranked lists.
4. Cross-Encoder: rerank the fused candidates.
5. Return the final top-k pages, including `answer_text`, source URL, product metadata, and retrieval diagnostics.

`doc_type` is accepted for compatibility but is currently inactive because the Qdrant payload does not include that field.

## Data and license

The source code is released under the MIT License. No enterprise knowledge-base data is included in this repository. Do not add internal, confidential, or third-party content unless you have the right to publish it.

This project is an independent technical example and is not affiliated with any product vendor.
