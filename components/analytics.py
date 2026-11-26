"""
Analytics & RAG Evaluation Component for ResearchPilot.

Organized into 5 distinct, rigorous sections:
- Section A: Overview Metrics (Indexed documents, chunks, answered, rejected, average latency)
- Section B: Retrieval Performance (Precision@K, Recall@K, MRR metric cards & charts)
- Section C: Evaluation History (Persistent benchmark run history table)
- Section D: Diagnostic Retrieval Inspection (Live vector query inspection without LLM call)
- Section E: Latency Analysis (Retrieval latency vs LLM generation latency breakdown)
"""

from datetime import datetime
from typing import Any, Dict, List, Optional
import streamlit as st
from evaluation.evaluate_retrieval import run_retrieval_evaluation


def render_analytics_dashboard(
    pipeline,
    session_metrics: Dict[str, Any],
    eval_history: List[Dict[str, Any]],
    on_record_eval_run: Optional[Any] = None,
) -> None:
    """
    Renders quantitative evaluation dashboard, diagnostic search tools, and benchmark history.
    """
    st.markdown(
        """
        <div style="margin-bottom: 1.5rem;">
            <h2 style="font-size: 1.5rem; font-weight: 800; color: #0F172A; margin: 0 0 0.3rem 0;">
                📊 RAG Evaluation & Retrieval Analytics
            </h2>
            <p style="font-size: 0.88rem; color: #64748B; margin: 0;">
                Measure vector retrieval quality, benchmark Precision/Recall/MRR against ground-truth datasets, and inspect live embeddings.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    stats = pipeline.get_stats()
    total_docs = stats.get("total_documents", 0)
    total_chunks = stats.get("total_chunks", 0)
    q_answered = session_metrics.get("queries_answered", 0)
    q_rejected = session_metrics.get("queries_rejected", 0)
    avg_latency = session_metrics.get("avg_latency", 0.0)
    avg_ret_latency = session_metrics.get("avg_retrieval_latency", 0.0)
    avg_gen_latency = session_metrics.get("avg_generation_latency", 0.0)

    # =========================================================================
    # SECTION A: Overview Metrics (Live Session)
    # =========================================================================
    st.markdown("<h4 style='font-size: 1.1rem; font-weight: 700; color: #1E293B; margin-bottom: 0.6rem;'>A. Overview Metrics (Live Session)</h4>", unsafe_allow_html=True)
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.metric("Indexed Documents", total_docs)
    with m2:
        st.metric("Vector Chunks", total_chunks)
    with m3:
        st.metric("Queries Answered", q_answered)
    with m4:
        st.metric("Queries Rejected", q_rejected, help="Questions rejected due to low relevance threshold.")
    with m5:
        st.metric("Avg Total Latency", f"{avg_latency:.2f}s" if avg_latency > 0 else "—")

    st.markdown("<hr style='margin: 1.5rem 0; border: none; border-top: 1px solid #E2E8F0;'>", unsafe_allow_html=True)

    # =========================================================================
    # SECTION B: Retrieval Performance Benchmark
    # =========================================================================
    st.markdown("<h4 style='font-size: 1.1rem; font-weight: 700; color: #1E293B; margin-bottom: 0.4rem;'>B. Retrieval Performance Benchmark</h4>", unsafe_allow_html=True)
    st.markdown(
        "<p style='font-size: 0.85rem; color: #64748B; margin-bottom: 0.8rem;'>"
        "Measures quantitative Information Retrieval metrics (<b>Precision@K</b>, <b>Recall@K</b>, and <b>Mean Reciprocal Rank</b>) "
        "against the ground-truth benchmark dataset (<code>evaluation/test_dataset.json</code>)."
        "</p>",
        unsafe_allow_html=True,
    )

    if st.button("🚀 Run Benchmark Evaluation Suite", type="primary", key="run_benchmark_btn"):
        if total_chunks == 0:
            st.error("No documents indexed. Please index documents before running benchmarks.")
        else:
            with st.spinner("Evaluating retrieval quality across benchmark queries..."):
                eval_results = run_retrieval_evaluation(pipeline.retriever)

            # Record run in history
            run_record = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "total_queries": eval_results["total_queries"],
                "mean_precision": eval_results["mean_precision"],
                "mean_recall": eval_results["mean_recall"],
                "mean_mrr": eval_results["mean_mrr"],
                "mean_latency_ms": eval_results["mean_latency_ms"],
                "query_results": eval_results["query_results"],
            }
            eval_history.append(run_record)
            if on_record_eval_run:
                on_record_eval_run(run_record)

            st.toast("Benchmark evaluation completed!", icon="✅")

    # Display most recent benchmark results if available
    latest_run = eval_history[-1] if eval_history else None

    if latest_run:
        st.markdown(f"**Latest Benchmark Results ({latest_run['timestamp']}):**")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Mean Precision@4", f"{latest_run['mean_precision']:.3f}")
        with c2:
            st.metric("Mean Recall@4", f"{latest_run['mean_recall']:.3f}")
        with c3:
            st.metric("MRR (Reciprocal Rank)", f"{latest_run['mean_mrr']:.3f}")
        with c4:
            st.metric("Avg Retrieval Latency", f"{latest_run['mean_latency_ms']:.1f} ms")

        # Per-Query Drill-Down
        with st.expander(f"Inspect Detailed Query Breakdown ({latest_run['total_queries']} queries)", expanded=False):
            for q_res in latest_run["query_results"]:
                st.markdown(
                    f"**[{q_res['query_id']}] {q_res['question']}**\n"
                    f"- Expected: `{q_res['expected_doc']}` (Pages: `{q_res['expected_pages']}`)\n"
                    f"- Precision: `{q_res['precision']}` | Recall: `{q_res['recall']}` | RR: `{q_res['reciprocal_rank']}` | Latency: `{q_res['latency_ms']}ms`"
                )
                if q_res.get("retrieved_passages_summary"):
                    st.dataframe(
                        q_res["retrieved_passages_summary"],
                        column_config={
                            "document": "Document",
                            "page": "Page",
                            "similarity": "Similarity",
                            "is_relevant": "Target Match",
                            "preview": "Passage Snippet",
                        },
                        use_container_width=True,
                        hide_index=True,
                    )
                st.markdown("<hr style='margin: 0.5rem 0;'>", unsafe_allow_html=True)
    else:
        st.info("No benchmark run recorded yet in this session. Click 'Run Benchmark Evaluation Suite' above to execute.")

    st.markdown("<hr style='margin: 1.5rem 0; border: none; border-top: 1px solid #E2E8F0;'>", unsafe_allow_html=True)

    # =========================================================================
    # SECTION C: Evaluation History
    # =========================================================================
    st.markdown("<h4 style='font-size: 1.1rem; font-weight: 700; color: #1E293B; margin-bottom: 0.4rem;'>C. Benchmark Evaluation History</h4>", unsafe_allow_html=True)
    if eval_history:
        history_table = [
            {
                "Run Time": r["timestamp"],
                "Queries Evaluated": r["total_queries"],
                "Precision@4": f"{r['mean_precision']:.3f}",
                "Recall@4": f"{r['mean_recall']:.3f}",
                "MRR": f"{r['mean_mrr']:.3f}",
                "Latency (ms)": f"{r['mean_latency_ms']:.1f} ms",
            }
            for r in reversed(eval_history)
        ]
        st.dataframe(history_table, use_container_width=True, hide_index=True)
    else:
        st.caption("No historical evaluation runs recorded in this session.")

    st.markdown("<hr style='margin: 1.5rem 0; border: none; border-top: 1px solid #E2E8F0;'>", unsafe_allow_html=True)

    # =========================================================================
    # SECTION D: Diagnostic Retrieval Inspection
    # =========================================================================
    st.markdown("<h4 style='font-size: 1.1rem; font-weight: 700; color: #1E293B; margin-bottom: 0.4rem;'>D. Diagnostic Retrieval Inspection</h4>", unsafe_allow_html=True)
    st.markdown(
        "<p style='font-size: 0.85rem; color: #64748B; margin-bottom: 0.8rem;'>"
        "Directly test how ChromaDB embeds and ranks document chunks for arbitrary query strings without calling the LLM."
        "</p>",
        unsafe_allow_html=True,
    )

    col_q, col_k = st.columns([0.8, 0.2])
    with col_q:
        diag_query = st.text_input(
            "Test Query",
            placeholder="Type a research question to inspect retrieved candidate chunks...",
            key="diag_test_query_input",
            label_visibility="collapsed",
        )
    with col_k:
        diag_k = st.number_input("Top-K", min_value=1, max_value=10, value=4, key="diag_top_k_input")

    if st.button("Inspect Retrieval Candidates", type="secondary"):
        if not diag_query.strip():
            st.warning("Please enter a query string.")
        elif total_chunks == 0:
            st.error("Vector store is empty. Please upload documents first.")
        else:
            with st.spinner("Embedding query and querying ChromaDB..."):
                ctx = pipeline.retriever.retrieve(query=diag_query, top_k=diag_k)

            st.markdown(f"**Context Sufficient:** {'✅ Yes' if ctx.has_sufficient_context else '❌ No'}")
            if ctx.rejection_reason:
                st.info(f"**Rejection Reason:** {ctx.rejection_reason}")

            if ctx.passages:
                st.markdown(f"**Retrieved {len(ctx.passages)} Candidate Passages:**")
                for i, p in enumerate(ctx.passages, 1):
                    relevance_pct = int(round(p.similarity_score * 100))
                    with st.expander(f"Passage [{i}] • {p.document_name} (Page {p.page_number}) — Match: {relevance_pct}%"):
                        st.markdown(
                            f"- **Chunk ID:** `{p.chunk_id}`\n"
                            f"- **Cosine Distance:** `{p.distance:.4f}`\n"
                            f"- **Similarity Score:** `{p.similarity_score:.4f}`\n"
                        )
                        st.code(p.text, language="text")

    st.markdown("<hr style='margin: 1.5rem 0; border: none; border-top: 1px solid #E2E8F0;'>", unsafe_allow_html=True)

    # =========================================================================
    # SECTION E: Latency Analysis (Retrieval vs Generation)
    # =========================================================================
    st.markdown("<h4 style='font-size: 1.1rem; font-weight: 700; color: #1E293B; margin-bottom: 0.4rem;'>E. Latency Analysis</h4>", unsafe_allow_html=True)
    st.markdown(
        "<p style='font-size: 0.85rem; color: #64748B; margin-bottom: 0.8rem;'>"
        "Breakdown between vector embedding search latency in ChromaDB and context-grounded LLM synthesis latency with Gemini."
        "</p>",
        unsafe_allow_html=True,
    )

    col_l1, col_l2, col_l3 = st.columns(3)
    with col_l1:
        st.metric(
            "Avg Retrieval Latency",
            f"{avg_ret_latency:.2f}s" if avg_ret_latency > 0 else "—",
            help="Average time spent embedding query and searching ChromaDB vector space.",
        )
    with col_l2:
        st.metric(
            "Avg LLM Generation Latency",
            f"{avg_gen_latency:.2f}s" if avg_gen_latency > 0 else "—",
            help="Average time spent generating grounded answer with Gemini.",
        )
    with col_l3:
        st.metric(
            "Avg Total Latency",
            f"{avg_latency:.2f}s" if avg_latency > 0 else "—",
            help="Full end-to-end question answering pipeline time.",
        )
