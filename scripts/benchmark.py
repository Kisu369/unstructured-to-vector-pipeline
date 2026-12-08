"""Reproducible ETL, PII Redaction, and RAG Retrieval Evaluation Benchmark."""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from u2v.config import PipelineSettings
from u2v.demo import seed_demo_repository
from u2v.embeddings.fastembed_provider import FastEmbedProvider
from u2v.hashing import make_chunk_id, sha256_text
from u2v.models import SemanticChunk
from u2v.parsers import parse_document_file
from u2v.pii import PIIRedactor
from u2v.pipeline import IngestionPipeline
from u2v.vectorstore.memory_store import InMemoryVectorStore

console = Console()

# Annotated retrieval benchmark: (query, expected_rel_path, expected_answer_keyword)
EVAL_QUERIES: list[tuple[str, str, str]] = [
    (
        "What is the response SLA for SEV-1 incidents?",
        "runbooks/incident_response_playbook.html",
        "15 minutes",
    ),
    (
        "How does incremental content hashing avoid re-embedding unchanged PDFs?",
        "architecture/rag_vector_etl_spec.pdf",
        "SHA-256",
    ),
    (
        "How are corrupt PDFs handled without stalling an ETL batch?",
        "architecture/rag_vector_etl_spec.pdf",
        "dead-letter queue",
    ),
    (
        "What security controls are required on engineering laptops?",
        "policies/employee_onboarding_2026.pdf",
        "full-disk encryption",
    ),
    (
        "Within how many days must full-time staff choose medical and retirement benefits?",
        "policies/employee_onboarding_2026.pdf",
        "thirty days",
    ),
    (
        "How does GDPR erasure propagate deletions to Qdrant?",
        "compliance/gdpr_data_retention.html",
        "reconciler",
    ),
    (
        "How are compromised API credentials handled in incident response?",
        "runbooks/incident_response_playbook.html",
        "security-ops",
    ),
    (
        "Why does credit card redaction use Luhn validation?",
        "notes/release_notes_q4.md",
        "false-positive",
    ),
]


def _naive_fixed_chunks(
    doc_id: str,
    rel_path: str,
    doc_type,
    doc_hash: str,
    title: str,
    full_text: str,
    words_per_chunk: int = 85,
) -> list[SemanticChunk]:
    """Fixed-size word-window baseline without section breadcrumbs or semantic breaks."""
    words = full_text.split()
    chunks: list[SemanticChunk] = []
    for idx, start in enumerate(range(0, len(words), words_per_chunk)):
        slice_txt = " ".join(words[start : start + words_per_chunk])
        ch = sha256_text(slice_txt)
        chunks.append(
            SemanticChunk(
                chunk_id=make_chunk_id(doc_id, idx, ch),
                doc_id=doc_id,
                source_path=rel_path,
                relative_path=rel_path,
                doc_type=doc_type,
                doc_hash=doc_hash,
                chunk_hash=ch,
                chunk_index=idx,
                text=slice_txt,
                section_path="FixedWindow",
                token_estimate=len(slice_txt.split()),
                title=title,
            )
        )
    return chunks


def _score_ir(ranks: list[int | None], k: int = 3) -> dict[str, float]:
    n = len(ranks)
    hit1 = sum(1 for r in ranks if r == 1) / n
    recall_k = sum(1 for r in ranks if r is not None and r <= k) / n
    mrr_k = sum((1.0 / r) if (r is not None and r <= k) else 0.0 for r in ranks) / n
    ndcg_k = sum(
        (1.0 / math.log2(r + 1)) if (r is not None and r <= k) else 0.0 for r in ranks
    ) / n
    return {
        "hit@1": round(hit1, 4),
        f"recall@{k}": round(recall_k, 4),
        f"mrr@{k}": round(mrr_k, 4),
        f"ndcg@{k}": round(ndcg_k, 4),
    }


def evaluate_pii_redactor() -> dict[str, Any]:
    redactor = PIIRedactor(mode="deterministic")
    positives = [
        ("EMAIL", "alice.chen@enterprise.example"),
        ("PHONE", "(415) 555-0188"),
        ("SSN", "123-45-6789"),
        ("CREDIT_CARD", "4111-1111-1111-1111"),
        ("IBAN", "DE89370400440532013000"),
        ("API_KEY", "sk-demo0123456789abcdefghij"),
        ("API_KEY", "AKIAIOSFODNN7EXAMPLE"),
        ("IP_ADDRESS", "10.24.18.42"),
        ("DOB", "DOB: 1992-07-19"),
    ]
    negatives = [
        "Invoice #4111-1111-1111-1112",
        "Release v2.14.1.0",
        "Order ID 990011223344",
        "Quarterly SLA 99.95%",
    ]

    tp = 0
    fn = 0
    for expected_type, text in positives:
        res = redactor.redact_text(text)
        found_types = {f.entity_type for f in res.findings}
        if expected_type in found_types:
            tp += 1
        else:
            fn += 1

    fp = 0
    tn = 0
    for text in negatives:
        res = redactor.redact_text(text)
        if res.total_redactions > 0:
            fp += 1
        else:
            tn += 1

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2 * precision * recall) / max(1e-9, precision + recall)
    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def run_benchmark(embedder_provider: str = "fastembed") -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        inbox = root / "inbox"
        state_db = root / "state" / "manifest.db"
        qdrant_dir = root / "state" / "qdrant"

        seed_demo_repository(inbox)
        settings = PipelineSettings(
            watch_dir=inbox,
            state_db=state_db,
            qdrant_path=qdrant_dir,
            vector_backend="qdrant",
            embedder_provider=embedder_provider,  # type: ignore[arg-type]
        )

        # Warm embedder once so cold model-load isn't conflated with ETL throughput
        pipeline = IngestionPipeline(settings)
        try:
            _ = pipeline.embedder.embed_query("warmup")

            # 1. Cold full ingestion
            cold = pipeline.sync_repository(trigger="benchmark_cold")

            # 2. Incremental no-op sync
            noop = pipeline.sync_repository(trigger="benchmark_noop")

            # 3. Single-section partial edit
            html_target = inbox / "runbooks" / "incident_response_playbook.html"
            updated_html = html_target.read_text(encoding="utf-8").replace(
                "<li>Replay resolved files incrementally without re-embedding clean documents.</li>",
                "<li>Replay resolved files incrementally and audit vector parity with SQLite checkpoints.</li>",
            )
            html_target.write_text(updated_html, encoding="utf-8")
            partial = pipeline.sync_repository(trigger="benchmark_partial")

            # 4. Retrieval evaluation on semantic chunks in Qdrant
            sem_ranks: list[int | None] = []
            sem_latencies_ms: list[float] = []
            raw_pii_leaked = 0
            sensitive_literals = ("123-45-6789", "4111-1111-1111-1111", "sk-demo0123456789abcdefghij", "AKIAIOSFODNN7EXAMPLE")

            for query, exp_path, exp_kw in EVAL_QUERIES:
                t0 = time.perf_counter()
                hits = pipeline.search(query, top_k=3)
                sem_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                rank: int | None = None
                for idx, h in enumerate(hits, start=1):
                    for secret in sensitive_literals:
                        if secret in h.text:
                            raw_pii_leaked += 1
                    if (
                        rank is None
                        and h.relative_path == exp_path
                        and exp_kw.lower() in h.text.lower()
                    ):
                        rank = idx
                sem_ranks.append(rank)

            # 5. Baseline fixed-window evaluation using same embedder
            baseline_store = InMemoryVectorStore("baseline_fixed")
            redactor = PIIRedactor(mode=settings.pii_mode)
            for doc_path in pipeline.scan_repository(inbox):
                rel = doc_path.resolve().relative_to(inbox.resolve()).as_posix()
                parsed = parse_document_file(
                    doc_path, doc_id=rel, relative_path=rel, doc_hash="bench"
                )
                clean_doc, _, _ = redactor.redact_document(parsed)
                merged_text = "\n".join(b.text for b in clean_doc.blocks)
                fixed_chunks = _naive_fixed_chunks(
                    rel, rel, clean_doc.doc_type, "bench", clean_doc.title, merged_text
                )
                vecs = pipeline.embedder.embed_documents([c.text for c in fixed_chunks])
                baseline_store.upsert_chunks(fixed_chunks, vecs)

            base_ranks: list[int | None] = []
            for query, exp_path, exp_kw in EVAL_QUERIES:
                q_vec = pipeline.embedder.embed_query(query)
                hits = baseline_store.search(q_vec, top_k=3)
                rank = None
                for idx, h in enumerate(hits, start=1):
                    if h.relative_path == exp_path and exp_kw.lower() in h.text.lower():
                        rank = idx
                        break
                base_ranks.append(rank)

            speedup = round(cold.duration_ms / max(0.01, noop.duration_ms), 1)
            partial_total = max(1, partial.chunks_embedded + partial.chunks_reused)
            partial_savings_pct = round(
                (partial.chunks_reused / partial_total) * 100.0, 1
            )

            return {
                "embedder_model": pipeline.embedder.model_name,
                "etl": {
                    "cold_files": cold.files_processed,
                    "cold_chunks_embedded": cold.chunks_embedded,
                    "cold_pii_redacted": cold.pii_entities_redacted,
                    "cold_duration_ms": cold.duration_ms,
                    "noop_files_skipped": noop.files_skipped_unchanged,
                    "noop_chunks_embedded": noop.chunks_embedded,
                    "noop_duration_ms": noop.duration_ms,
                    "noop_speedup_x": speedup,
                    "partial_files_skipped": partial.files_skipped_unchanged,
                    "partial_chunks_embedded": partial.chunks_embedded,
                    "partial_chunks_reused": partial.chunks_reused,
                    "partial_embedding_savings_pct": partial_savings_pct,
                    "partial_duration_ms": partial.duration_ms,
                },
                "retrieval_semantic_qdrant": {
                    **_score_ir(sem_ranks, k=3),
                    "mean_query_latency_ms": round(
                        sum(sem_latencies_ms) / len(sem_latencies_ms), 2
                    ),
                    "raw_pii_leaks": raw_pii_leaked,
                },
                "retrieval_fixed_window_baseline": _score_ir(base_ranks, k=3),
                "pii_evaluation": evaluate_pii_redactor(),
            }
        finally:
            pipeline.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run u2v ETL, PII, and RAG retrieval benchmarks.")
    parser.add_argument(
        "--embedder",
        default="fastembed",
        choices=["fastembed", "deterministic"],
        help="Embedder backend to benchmark.",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON output.")
    args = parser.parse_args()

    results = run_benchmark(embedder_provider=args.embedder)
    if args.json:
        print(json.dumps(results, indent=2))
        return

    etl = results["etl"]
    t_etl = Table(title=f"Incremental ETL Benchmark ({results['embedder_model']})")
    t_etl.add_column("Scenario", style="cyan")
    t_etl.add_column("Files Skipped / Processed")
    t_etl.add_column("Embedded / Reused")
    t_etl.add_column("Latency (ms)")
    t_etl.add_row(
        "Cold Full Sync",
        f"0 / {etl['cold_files']}",
        f"{etl['cold_chunks_embedded']} / 0",
        f"{etl['cold_duration_ms']:.2f}",
    )
    t_etl.add_row(
        "Incremental No-Op Sync",
        f"{etl['noop_files_skipped']} / 0",
        f"{etl['noop_chunks_embedded']} / 0",
        f"{etl['noop_duration_ms']:.2f} ({etl['noop_speedup_x']}x faster)",
    )
    t_etl.add_row(
        "Single-Section Partial Edit",
        f"{etl['partial_files_skipped']} / 1",
        f"{etl['partial_chunks_embedded']} / {etl['partial_chunks_reused']} ({etl['partial_embedding_savings_pct']}% saved)",
        f"{etl['partial_duration_ms']:.2f}",
    )
    console.print(t_etl)

    sem = results["retrieval_semantic_qdrant"]
    base = results["retrieval_fixed_window_baseline"]
    t_ir = Table(title=f"RAG Retrieval Quality ({len(EVAL_QUERIES)} Queries)")
    t_ir.add_column("Strategy", style="cyan")
    t_ir.add_column("Hit@1")
    t_ir.add_column("Recall@3")
    t_ir.add_column("MRR@3")
    t_ir.add_column("nDCG@3")
    t_ir.add_row(
        "Fixed-Window Baseline",
        str(base["hit@1"]),
        str(base["recall@3"]),
        str(base["mrr@3"]),
        str(base["ndcg@3"]),
    )
    t_ir.add_row(
        "Semantic Chunking + Qdrant",
        str(sem["hit@1"]),
        str(sem["recall@3"]),
        str(sem["mrr@3"]),
        str(sem["ndcg@3"]),
    )
    console.print(t_ir)

    pii = results["pii_evaluation"]
    console.print(
        f"PII Evaluation: precision={pii['precision']} recall={pii['recall']} "
        f"f1={pii['f1']} (raw_pii_leaks_in_search={sem['raw_pii_leaks']})"
    )


if __name__ == "__main__":
    main()
