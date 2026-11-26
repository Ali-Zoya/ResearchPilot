"""
Upload and Ingestion View Component for ResearchPilot.

Provides:
- Welcome hero screen with branding and 3-step RAG explanation.
- Multi-file PDF uploader with progress tracking and status indicators.
- Warning notices for duplicate / already-indexed documents.
- Preview option to inspect extracted text chunks.
- Post-upload indexing summary report.
- Clickable sample research questions.
"""

from typing import Any, Callable, Dict, List, Optional
import streamlit as st
from config import config


def render_upload_hero(on_sample_question_click: Callable[[str], None]) -> None:
    """
    Renders the welcome screen shown before documents are uploaded or as an introductory guide.
    """
    st.markdown(
        """
        <div style="background: linear-gradient(135deg, #F8FAFC 0%, #EFF6FF 50%, #F5F3FF 100%); border: 1px solid #E2E8F0; border-radius: 12px; padding: 2rem; margin-bottom: 2rem; box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.04);">
            <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 0.5rem;">
                <span style="background: #2563EB; color: white; padding: 4px 10px; border-radius: 6px; font-size: 0.75rem; font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase;">
                    AI Document Research
                </span>
                <span style="font-size: 0.8rem; color: #64748B;">Semantic Search • Dense Embeddings • Grounded Citations</span>
            </div>
            <h1 style="font-size: 2.2rem; font-weight: 800; color: #0F172A; margin: 0.2rem 0 0.6rem 0; letter-spacing: -0.03em;">
                ResearchPilot
            </h1>
            <p style="font-size: 1.05rem; color: #475569; max-width: 780px; margin: 0 0 1.5rem 0; line-height: 1.6;">
                Transform complex academic papers, technical documentation, and dense PDFs into an interactive knowledge base. 
                Ask natural questions and receive accurate, context-grounded answers backed by verified source citations and exact page numbers.
            </p>
            
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1rem; margin-top: 1rem;">
                <div style="background: white; border: 1px solid #E2E8F0; border-radius: 8px; padding: 1rem; box-shadow: 0 1px 3px rgba(0,0,0,0.05);">
                    <div style="color: #2563EB; font-weight: 700; font-size: 0.9rem; margin-bottom: 0.3rem;">1. Upload & Extract</div>
                    <div style="color: #64748B; font-size: 0.82rem; line-height: 1.4;">
                        PyPDF processes multi-page documents, extracting structured text while preserving page-level provenance.
                    </div>
                </div>
                <div style="background: white; border: 1px solid #E2E8F0; border-radius: 8px; padding: 1rem; box-shadow: 0 1px 3px rgba(0,0,0,0.05);">
                    <div style="color: #7C3AED; font-weight: 700; font-size: 0.9rem; margin-bottom: 0.3rem;">2. Chunk & Embed</div>
                    <div style="color: #64748B; font-size: 0.82rem; line-height: 1.4;">
                        Sliding-window chunker divides text; Sentence Transformers vectorizes passages into local ChromaDB.
                    </div>
                </div>
                <div style="background: white; border: 1px solid #E2E8F0; border-radius: 8px; padding: 1rem; box-shadow: 0 1px 3px rgba(0,0,0,0.05);">
                    <div style="color: #059669; font-weight: 700; font-size: 0.9rem; margin-bottom: 0.3rem;">3. Grounded Answer</div>
                    <div style="color: #64748B; font-size: 0.82rem; line-height: 1.4;">
                        Gemini generates answers strictly from retrieved passages, citing exact document names and pages.
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Clickable Sample Questions
    st.markdown(
        """
        <div style="margin-bottom: 0.8rem; font-weight: 600; font-size: 0.9rem; color: #334155;">
            💡 Example Research Inquiries to Try:
        </div>
        """,
        unsafe_allow_html=True,
    )

    sample_questions = [
        "What is the primary objective of Retrieval-Augmented Generation?",
        "What is the difference between dense embeddings and keyword search?",
        "How does the system ensure answers are grounded without hallucinations?",
        "What are the key technical limitations mentioned in the text?",
    ]

    cols = st.columns(2)
    for i, q in enumerate(sample_questions):
        with cols[i % 2]:
            if st.button(f"🔍 {q}", key=f"hero_sample_q_{i}", use_container_width=True):
                on_sample_question_click(q)


def render_upload_section(pipeline, on_ingestion_complete: Callable[[], None]) -> None:
    """
    Renders the file uploader widget, handles ingestion progress, and reports results.
    """
    st.markdown(
        """
        <div style="margin: 1.2rem 0 0.6rem 0; font-size: 1.1rem; font-weight: 700; color: #0F172A;">
            📄 Upload & Index PDF Documents
        </div>
        <p style="font-size: 0.85rem; color: #64748B; margin-bottom: 1rem;">
            Upload PDF files to parse pages, generate embeddings, and add them to your local ChromaDB vector store.
        </p>
        """,
        unsafe_allow_html=True,
    )

    uploaded_files = st.file_uploader(
        "Upload one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help=f"Upload PDF documents up to {config.MAX_UPLOAD_SIZE_MB}MB each.",
        label_visibility="collapsed",
    )

    if uploaded_files:
        st.markdown(f"**Selected {len(uploaded_files)} file(s) for processing:**")
        for uf in uploaded_files:
            file_mb = len(uf.getvalue()) / (1024 * 1024)
            st.caption(f"• `{uf.name}` ({file_mb:.2f} MB)")

        force_reindex = st.checkbox(
            "Force re-index (overwrite existing embeddings if document was already uploaded)",
            value=False,
            help="Check this if you modified the PDF content and want to re-embed all chunks.",
        )

        if st.button("🚀 Process & Index Documents", type="primary", use_container_width=True):
            progress_bar = st.progress(0.0)
            status_container = st.status("Processing uploaded documents...", expanded=True)
            results = []

            for idx, uploaded_file in enumerate(uploaded_files):
                file_bytes = uploaded_file.read()
                filename = uploaded_file.name
                status_container.write(f"📄 **Extracting & Chunking:** `{filename}` ({idx + 1}/{len(uploaded_files)})...")

                res = pipeline.ingest_pdf(file_bytes=file_bytes, filename=filename, force_reindex=force_reindex)
                results.append(res)
                progress_bar.progress((idx + 1) / len(uploaded_files))

            status_container.update(label="All documents processed!", state="complete", expanded=False)
            progress_bar.empty()

            # Render Ingestion Report
            st.markdown("### 📋 Ingestion Report")
            has_success = False
            for res in results:
                if res.success:
                    if res.already_indexed:
                        st.warning(
                            f"⚠️ **{res.filename}** is already indexed ({res.total_pages} pages, {res.total_chunks} chunks). "
                            "Skipped re-indexing to avoid duplicates. Enable 'Force re-index' above to overwrite."
                        )
                    else:
                        has_success = True
                        st.success(
                            f"✅ Successfully indexed **{res.filename}** — "
                            f"{res.total_pages} pages, {res.total_characters:,} characters, "
                            f"{res.total_chunks} vector chunks stored in ChromaDB."
                        )
                elif res.is_scanned_or_empty:
                    st.warning(f"⚠️ {res.warning_message}")
                else:
                    st.error(f"❌ Failed to process **{res.filename}**: {res.error_message}")

            if has_success:
                st.toast("Document indexing completed successfully!", icon="🎉")

            on_ingestion_complete()


def render_document_preview(pipeline, document_id: str, document_name: str) -> None:
    """
    Renders extracted chunk text for a document to allow user inspection.
    """
    previews = pipeline.vector_store.get_document_chunks_preview(document_id, limit=5)
    if not previews:
        st.info("No chunk text preview available for this document.")
        return

    st.markdown(f"**Extracted Text Sample ({len(previews)} chunks shown):**")
    for p in previews:
        with st.expander(f"Page {p['page_number']} • Chunk #{p['chunk_index']} ({p['char_count']} chars)"):
            st.code(p["text"], language="text")
