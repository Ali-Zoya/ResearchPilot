"""
Evaluation Script for Retrieval Quality in ResearchPilot.

Measures quantitative retrieval metrics (Recall@K, Precision@K, MRR, Latency)
against ground-truth question benchmarks.
Can be run via CLI or invoked directly within the UI Analytics Dashboard.
"""

from dataclasses import dataclass
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.retriever import Retriever
from evaluation.metrics import mean_reciprocal_rank, precision_at_k, recall_at_k, reciprocal_rank

logger = logging.getLogger(__name__)


@dataclass
class QueryEvalResult:
    """Detailed evaluation result for an individual benchmark question."""
    query_id: str
    question: str
    expected_doc: str
    expected_pages: List[int]
    retrieved_count: int
    relevant_hits: int
    precision: float
    recall: float
    reciprocal_rank: float
    latency_ms: float
    retrieved_passages_summary: List[Dict[str, Any]]


def run_retrieval_evaluation(
    retriever: Retriever,
    dataset_path: Optional[Path] = None,
    top_k: int = 4,
) -> Dict[str, Any]:
    """
    Runs automated retrieval benchmark against the vector store.
    
    Args:
        retriever: Configured Retriever instance.
        dataset_path: Path to test_dataset.json.
        top_k: Number of chunks to evaluate.
        
    Returns:
        Dictionary containing summary metrics and per-query details.
    """
    if dataset_path is None:
        dataset_path = Path(__file__).parent / "test_dataset.json"

    if not dataset_path.is_file():
        raise FileNotFoundError(f"Evaluation benchmark dataset not found at: {dataset_path}")

    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    samples = data.get("samples", [])
    if not samples:
        return {
            "total_queries": 0,
            "mean_precision": 0.0,
            "mean_recall": 0.0,
            "mean_mrr": 0.0,
            "mean_latency_ms": 0.0,
            "query_results": [],
        }

    query_results: List[QueryEvalResult] = []
    all_retrieved_identifiers: List[List[str]] = []
    all_relevant_identifiers: List[set] = []
    total_latency_ms = 0.0

    for sample in samples:
        q_id = sample.get("query_id", "")
        question = sample.get("question", "")
        exp_doc = sample.get("expected_document", "").lower()
        exp_pages = set(sample.get("expected_pages", []))
        key_phrases = [p.lower() for p in sample.get("key_phrases", [])]

        t0 = time.perf_counter()
        ctx = retriever.retrieve(query=question, top_k=top_k)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        total_latency_ms += latency_ms

        retrieved_ids = []
        retrieved_summaries = []
        relevant_hits = 0

        # Build ground-truth relevant identifiers for this query: doc_name + page
        relevant_identifiers = {f"{exp_doc}_p{p}" for p in exp_pages}

        for p in ctx.passages:
            chunk_id_key = f"{p.document_name.lower()}_p{p.page_number}"
            retrieved_ids.append(chunk_id_key)

            # Determine relevance by matching document name, page, or key phrase presence
            text_lower = p.text.lower()
            doc_match = (exp_doc in p.document_name.lower()) or (p.document_name.lower() in exp_doc)
            page_match = p.page_number in exp_pages
            phrase_match = any(kp in text_lower for kp in key_phrases)

            is_relevant = (doc_match and page_match) or (doc_match and phrase_match)
            if is_relevant:
                relevant_hits += 1

            retrieved_summaries.append({
                "chunk_id": p.chunk_id,
                "document": p.document_name,
                "page": p.page_number,
                "similarity": round(p.similarity_score, 3),
                "is_relevant": is_relevant,
                "preview": p.text[:120] + "...",
            })

        # Calculate metrics
        p_k = precision_at_k(retrieved_ids, relevant_identifiers, k=top_k)
        # If no specific page ground-truth was captured, calculate based on relevant hits
        if not relevant_identifiers and exp_doc:
            relevant_identifiers = {exp_doc}
            p_k = relevant_hits / float(top_k) if top_k > 0 else 0.0

        r_k = recall_at_k(retrieved_ids, relevant_identifiers, k=top_k)
        rr = reciprocal_rank(retrieved_ids, relevant_identifiers)

        all_retrieved_identifiers.append(retrieved_ids)
        all_relevant_identifiers.append(relevant_identifiers)

        query_results.append(
            QueryEvalResult(
                query_id=q_id,
                question=question,
                expected_doc=exp_doc,
                expected_pages=list(exp_pages),
                retrieved_count=len(ctx.passages),
                relevant_hits=relevant_hits,
                precision=round(p_k, 3),
                recall=round(r_k, 3),
                reciprocal_rank=round(rr, 3),
                latency_ms=round(latency_ms, 2),
                retrieved_passages_summary=retrieved_summaries,
            )
        )

    mrr = mean_reciprocal_rank(all_retrieved_identifiers, all_relevant_identifiers)
    mean_p = sum(q.precision for q in query_results) / float(len(query_results))
    mean_r = sum(q.recall for q in query_results) / float(len(query_results))
    avg_latency = total_latency_ms / float(len(query_results))

    return {
        "total_queries": len(query_results),
        "mean_precision": round(mean_p, 3),
        "mean_recall": round(mean_r, 3),
        "mean_mrr": round(mrr, 3),
        "mean_latency_ms": round(avg_latency, 2),
        "query_results": [q.__dict__ for q in query_results],
    }


if __name__ == "__main__":
    from core.embedding_manager import EmbeddingManager
    from core.vector_store import VectorStore

    print("Running ResearchPilot Retrieval Quality Evaluation...")
    emb_mgr = EmbeddingManager()
    v_store = VectorStore(persist_directory="data/chroma_db")
    retriever_inst = Retriever(embedding_manager=emb_mgr, vector_store=v_store)

    results = run_retrieval_evaluation(retriever_inst)
    print("\n--- Evaluation Summary ---")
    print(f"Total Benchmark Queries : {results['total_queries']}")
    print(f"Mean Precision@{4}      : {results['mean_precision']}")
    print(f"Mean Recall@{4}         : {results['mean_recall']}")
    print(f"Mean Reciprocal Rank    : {results['mean_mrr']}")
    print(f"Average Latency (ms)    : {results['mean_latency_ms']} ms")
