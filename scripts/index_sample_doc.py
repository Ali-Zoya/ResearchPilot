"""
Script to index sample_rag_primer.pdf and verify retrieval accuracy.
"""

import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.rag_pipeline import RAGPipeline
from evaluation.evaluate_retrieval import run_retrieval_evaluation


def main():
    pdf_path = Path("data/documents/sample_rag_primer.pdf")
    if not pdf_path.exists():
        print(f"Error: {pdf_path} not found.")
        return

    print("Initializing RAGPipeline...")
    pipeline = RAGPipeline()

    print(f"Ingesting '{pdf_path.name}' into persistent ChromaDB...")
    with open(pdf_path, "rb") as f:
        file_bytes = f.read()

    res = pipeline.ingest_pdf(file_bytes=file_bytes, filename=pdf_path.name, force_reindex=True)
    print(f"Ingestion result: success={res.success}, pages={res.total_pages}, chunks={res.total_chunks}")

    print("\nRunning Retrieval Quality Evaluation Benchmark...")
    eval_results = run_retrieval_evaluation(pipeline.retriever)

    print("\n================== BENCHMARK RESULTS ==================")
    print(f"Total Benchmark Queries : {eval_results['total_queries']}")
    print(f"Mean Precision@4        : {eval_results['mean_precision']:.3f}")
    print(f"Mean Recall@4           : {eval_results['mean_recall']:.3f}")
    print(f"Mean Reciprocal Rank    : {eval_results['mean_mrr']:.3f}")
    print(f"Average Latency (ms)    : {eval_results['mean_latency_ms']} ms")
    print("=======================================================")

    for q in eval_results["query_results"]:
        print(f"\n[Q: {q['query_id']}] {q['question']}")
        print(f"   Precision: {q['precision']} | Recall: {q['recall']} | RR: {q['reciprocal_rank']} | Latency: {q['latency_ms']}ms")
        for p in q["retrieved_passages_summary"][:2]:
            print(f"   -> Top Hit: {p['document']} (Page {p['page']}), Sim: {p['similarity']} | Rel: {p['is_relevant']}")


if __name__ == "__main__":
    main()
