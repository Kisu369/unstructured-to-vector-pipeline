# Unstructured-to-Vector Data Pipeline (`u2v`)

[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-blue)](#testing--ci)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB)](#quickstart)
[![Vector%20DB](https://img.shields.io/badge/Vector%20DB-Qdrant%20%7C%20ChromaDB-dc244c)](#architecture)

An **AI Data Engineering & Enterprise RAG Ingestion Pipeline** that bridges traditional ETL reliability (idempotent content hashing, SQLite lineage manifests, parallel worker pools, dead-letter queues, and tombstone deletion) with modern vector infrastructure (automated PII redaction, structure-aware semantic chunking, local ONNX / cloud embeddings, and filtered Qdrant retrieval).

---

## Architecture

```mermaid
flowchart LR
    Repo["Monitored Document Repository\n(PDF / HTML / MD / TXT)"] --> Watcher["Watchdog Monitor + Scanner\n(Debounced Events + Reconciler)"]
    Watcher --> HashCheck{"SHA-256 File Hash\n& Config Fingerprint\nUnchanged?"}
    HashCheck -- "Yes (Skip)" --> Catalog[("SQLite WAL Catalog\ndocuments · chunks · runs")]
    HashCheck -- "No (New / Modified)" --> Pool["Parallel Parser Pool\nPyMuPDF + BeautifulSoup/lxml"]
    Pool -- "Parse Failure" --> DLQ[("Dead-Letter Queue\nReplayable Errors")]
    Pool -- "ParsedBlocks" --> PII["Hybrid PII Redactor\nRegex + Luhn/IBAN + Optional Presidio"]
    PII -- "Salted HMAC Audit" --> Catalog
    PII -- "Redacted Text" --> Chunker["Structure-Aware Semantic Chunker\nSection Breadcrumbs + Topic Shifts"]
    Chunker --> Diff{"Chunk-Level\nSHA-256 Diff"}
    Diff -- "Reused Chunks" --> Qdrant[("Qdrant Vector DB\nCosine + Payload Filters")]
    Diff -- "New / Modified Chunks" --> Embed["Batch Embedder\nFastEmbed ONNX / OpenAI / Gemini"]
    Embed --> Qdrant
    Qdrant --> API["FastAPI REST API + RAG Explorer UI"]
```

---

## Key Engineering Highlights

1. **Two-Tier Incremental Content Hashing (Document + Chunk Granularity)**
   - Computes streaming SHA-256 file digests paired with an ETL `config_fingerprint()` covering chunking parameters, PII settings, and embedding model.
   - Unchanged documents bypass parsing and embedding completely; when a single section of a multi-section document is modified, unchanged `chunk_hash` vectors are preserved/reused and stale chunk IDs are pruned from Qdrant.
2. **Parallel Extraction with Fault Isolation (DLQ + Tombstones)**
   - Parses PDFs (preserving page numbers and font-size headings via PyMuPDF) and HTMLs (stripping `<script>`, `<style>`, `<nav>`, `<footer>` while keeping DOM heading hierarchies and tables via BeautifulSoup + `lxml`) across parallel workers.
   - Corrupt documents are isolated into a replayable SQLite Dead-Letter Queue (`u2v dlq replay`) without failing the batch; deleted source files trigger tombstone cleanup across both SQLite and Qdrant.
3. **Compliance-First PII Redaction + Salted Audit Trail**
   - Deterministic validators catch emails, SSNs, phone numbers, contextual DOBs, IPv4s, API keys/Bearer tokens, **Luhn-validated** credit cards, and **ISO-13616 mod-97** IBANs—avoiding false positives on invoice numbers or version strings (`v2.14.1.0`), with optional Microsoft Presidio NER support (`pip install -e ".[pii-ner]"`).
   - Stores salted HMAC-SHA256 digests in `pii_audit` so raw secrets never enter embeddings, vector payloads, or logs.
4. **Structure-Aware Semantic Chunking**
   - Segments documents along heading hierarchies (`[Document: ... | Section: ...]`), then detects semantic topic shifts across non-overlapping adjacent sentence windows using stopword-filtered TF-IDF cosine similarity (or custom embedding similarity) with bounded token sizes and sentence overlap.

---

## Measured Benchmarks & Evaluation

Reproducible via `.venv/bin/python scripts/benchmark.py` on the 5-document synthetic enterprise corpus (`2` multi-page PDFs, `2` HTML runbooks/policies, `1` Markdown note; `18` semantic chunks; `14` PII entities) using local **`BAAI/bge-small-en-v1.5`** (FastEmbed ONNX) and embedded **Qdrant** on macOS Apple Silicon:

### 1. Incremental ETL & Cost Avoidance (`BAAI/bge-small-en-v1.5`)

| Scenario | Files Skipped / Processed | Chunks Embedded / Reused | Latency | Speedup / Savings |
|---|---:|---:|---:|---|
| **Cold Full Sync** | `0 / 5` | `18 / 0` | `2821.66 ms` | Baseline |
| **Incremental No-Op Sync** | `5 / 0` | `0 / 0` | `16.03 ms` | **176.0x faster** (`100%` embeddings avoided) |
| **Single-Section HTML Edit** | `4 / 1` | `1 / 3` | `132.75 ms` | **75.0%** edited-doc chunks reused (`94.4%` corpus-wide) |

### 2. RAG Retrieval Quality (8-Query Annotated Evaluation Set)

| Chunking & Indexing Strategy | Hit@1 | Recall@3 | MRR@3 | nDCG@3 | Raw PII Leaks |
|---|---:|---:|---:|---:|---:|
| **Fixed-Window Baseline (85 words)** | `0.625` | `0.875` | `0.7500` | `0.7827` | `0` |
| **Structure-Aware Semantic Chunking + Qdrant** | **`0.750`** | `0.875` | **`0.8125`** | **`0.8289`** | **`0`** |

- Mean query latency (local FastEmbed + Qdrant): **`24.17 ms`**
- PII Redactor evaluation (`9` PII entity types + `4` non-PII decoys such as Luhn-invalid IDs and version strings): **`Precision = 1.0`**, **`Recall = 1.0`**, **`F1 = 1.0`**

---

## Quickstart

### Option A: Local Python Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 1. Seed sample PDFs/HTMLs (with synthetic PII) and ingest into local Qdrant
u2v seed-demo --ingest

# 2. Verify incremental content hashing (skips unchanged documents)
u2v ingest

# 3. Run semantic search with metadata filters
u2v query "What is the SEV-1 response SLA?" --doc-type html --top-k 3

# 4. Launch the FastAPI observability dashboard + live file watcher
u2v serve --port 8000
```

Open **`http://127.0.0.1:8000`** for the interactive RAG Search, PII Audit Inspector, Upload Dropzone, and ETL Telemetry UI.

### Option B: Docker Compose (FastAPI Pipeline + Qdrant Server)

```bash
docker compose up --build
```

Services start Qdrant on `:6333` and the `u2v` pipeline + dashboard on `:8000`.

---

## CLI Reference

- `u2v seed-demo [--dir PATH] [--ingest]` — Generate realistic multi-page PDFs, HTML runbooks, and Markdown notes.
- `u2v ingest [REPO_DIR] [--workers 4] [--force] [--dry-run] [--backend qdrant|memory|chromadb] [--embedder fastembed|deterministic|openai|gemini]` — Run parallel incremental ETL sync.
- `u2v watch [REPO_DIR] [--debounce 0.8] [--reconcile 30]` — Monitor directory changes continuously with debounced upserts/deletes.
- `u2v query "<text>" [--top-k 5] [--doc-type pdf|html|markdown|text] [--prefix ...]` — Filtered cosine similarity search.
- `u2v status` — Print catalog, Qdrant collection, and PII summary metrics.
- `u2v dlq list` / `u2v dlq replay` — Inspect and retry failed artifacts.
- `u2v serve [--host 127.0.0.1] [--port 8000] [--watch/--no-watch]` — Launch FastAPI API and dashboard.

---

## Testing & CI

```bash
pytest -v
python scripts/benchmark.py --embedder deterministic
```

GitHub Actions (`.github/workflows/ci.yml`) runs the full 15-test `pytest` suite and deterministic evaluation smoke check across Python 3.12 and 3.13.

---

## Project Structure

```text
├── .github/workflows/ci.yml        # GitHub Actions CI matrix (Python 3.12, 3.13)
├── scripts/benchmark.py            # Reproducible ETL, RAG IR, and PII evaluation
├── src/u2v/
│   ├── api/app.py                  # FastAPI REST endpoints & lifespan watcher
│   ├── chunking/semantic_chunker.py# Structure-aware semantic boundary chunker
│   ├── embeddings/                 # FastEmbed ONNX, OpenAI, Gemini, Deterministic
│   ├── parsers/                    # PyMuPDF, BeautifulSoup+lxml, Markdown, parallel pool
│   ├── pii/redactor.py             # Deterministic checksum + optional Presidio redactor
│   ├── vectorstore/                # Qdrant (local/remote), ChromaDB, In-Memory adapters
│   ├── ui/index.html               # Single-page RAG Explorer & ETL Observability UI
│   ├── cli.py                      # Typer + Rich CLI entrypoint (`u2v`)
│   ├── config.py                   # Settings & deterministic ETL config fingerprint
│   ├── pipeline.py                 # Incremental ETL orchestrator & chunk-diff upserts
│   ├── state_store.py              # SQLite WAL metadata, lineage, DLQ & PII audit store
│   └── watcher.py                  # Debounced Watchdog monitor + periodic reconciler
├── tests/                          # Unit & integration tests (15 tests)
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```
