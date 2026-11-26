"""
Sidebar Component for ResearchPilot.

Provides:
- Application branding and versioning.
- Secure API connection status (no visible credentials or input fields).
- New conversation creation and session management (switch, rename, delete with confirmation).
- Document query scoping (query all or selected documents).
- Document management list with deletion confirmations.
- Refined RAG configuration controls with clear tooltips.
"""

from typing import Any, Callable, Dict, List, Optional
import streamlit as st
from config import config


def render_sidebar(
    pipeline,
    current_conversation_id: str,
    conversations: Dict[str, Any],
    on_new_conversation: Callable[[], None],
    on_switch_conversation: Callable[[str], None],
    on_rename_conversation: Callable[[str, str], None],
    on_delete_conversation: Callable[[str], None],
    on_delete_document: Callable[[str], None],
    on_clear_all_documents: Callable[[], None],
) -> Dict[str, Any]:
    """
    Renders the sidebar and returns current user configuration settings.
    Completely removes visible API key fields and loads credentials securely.
    """
    with st.sidebar:
        # Branding Header
        st.markdown(
            f"""
            <div style="padding: 0.5rem 0 1rem 0; text-align: left; border-bottom: 1px solid #E2E8F0; margin-bottom: 1rem;">
                <div style="display: flex; align-items: center; gap: 10px;">
                    <div style="background: linear-gradient(135deg, #2563EB, #7C3AED); width: 38px; height: 38px; border-radius: 9px; display: flex; align-items: center; justify-content: center; color: white; font-weight: 800; font-size: 1.15rem; box-shadow: 0 4px 6px -1px rgba(37, 99, 235, 0.25);">
                        RP
                    </div>
                    <div>
                        <h2 style="margin: 0; font-size: 1.25rem; font-weight: 700; color: #1E293B; letter-spacing: -0.02em;">
                            {config.APP_NAME}
                        </h2>
                        <span style="font-size: 0.73rem; color: #64748B; font-weight: 500;">
                            {config.TAGLINE}
                        </span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # New Conversation Button
        if st.button("➕ New Conversation", use_container_width=True, type="primary"):
            on_new_conversation()

        # Conversation History Section
        st.markdown("<p style='font-size: 0.85rem; font-weight: 700; color: #334155; margin: 1rem 0 0.4rem 0;'>💬 Conversations</p>", unsafe_allow_html=True)
        conv_ids = list(conversations.keys())

        with st.container():
            for cid in conv_ids:
                is_active = (cid == current_conversation_id)
                chat_data = conversations[cid]
                title = chat_data.get("title", f"Chat {cid[:6]}")
                msg_count = len(chat_data.get("messages", []))

                # Visual container for each conversation
                card_bg = "#EFF6FF" if is_active else "#F8FAFC"
                card_border = "#3B82F6" if is_active else "#E2E8F0"
                active_indicator = "● " if is_active else ""

                st.markdown(
                    f"""
                    <div style="background-color: {card_bg}; border: 1px solid {card_border}; border-radius: 6px; padding: 0.4rem 0.6rem; margin-bottom: 0.35rem;">
                        <div style="font-size: 0.82rem; font-weight: {'700' if is_active else '500'}; color: {'#1D4ED8' if is_active else '#334155'}; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">
                            {active_indicator}{title}
                        </div>
                        <div style="font-size: 0.68rem; color: #94A3B8;">
                            {msg_count} message{'s' if msg_count != 1 else ''}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                col_switch, col_rename, col_del = st.columns([0.5, 0.25, 0.25])
                with col_switch:
                    if not is_active:
                        if st.button("Open", key=f"switch_conv_{cid}", use_container_width=True):
                            on_switch_conversation(cid)
                    else:
                        st.caption("Active")

                with col_rename:
                    with st.popover("✏️", help="Rename conversation"):
                        st.caption("Rename Chat")
                        new_name = st.text_input("Title", value=title, key=f"rename_input_{cid}", label_visibility="collapsed")
                        if st.button("Save", key=f"save_rename_{cid}"):
                            if new_name.strip():
                                on_rename_conversation(cid, new_name.strip())
                                st.rerun()

                with col_del:
                    if len(conv_ids) > 1:
                        with st.popover("🗑️", help="Delete conversation"):
                            st.caption("Delete Chat Session?")
                            st.write("This cannot be undone.")
                            if st.button("Confirm Delete", key=f"confirm_del_conv_{cid}", type="primary"):
                                on_delete_conversation(cid)
                                st.rerun()

        st.markdown("<hr style='margin: 1rem 0; border: none; border-top: 1px solid #E2E8F0;'>", unsafe_allow_html=True)

        # Document Query Scoping & Management
        st.markdown("<h4 style='font-size: 0.95rem; font-weight: 700; color: #1E293B; margin-bottom: 0.4rem;'>📚 Indexed Documents</h4>", unsafe_allow_html=True)
        stats = pipeline.get_stats()
        docs = stats.get("documents", [])
        total_chunks = stats.get("total_chunks", 0)

        selected_doc_ids: Optional[List[str]] = None

        if not docs:
            st.markdown(
                """
                <div style="background-color: #F8FAFC; border: 1px dashed #CBD5E1; border-radius: 6px; padding: 0.75rem; text-align: center; color: #64748B; font-size: 0.82rem;">
                    No documents indexed yet.<br>Upload PDFs in the main dashboard.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<div style='font-size: 0.76rem; color: #64748B; margin-bottom: 0.5rem;'>"
                f"<b>{len(docs)}</b> documents | <b>{total_chunks}</b> vector chunks in ChromaDB"
                f"</div>",
                unsafe_allow_html=True,
            )

            # Query Scope selection
            doc_options = {d["document_name"]: d["document_id"] for d in docs}
            filter_mode = st.radio(
                "Query Scope",
                options=["All Documents", "Selected Documents"],
                horizontal=True,
                help="Choose whether queries search across all documents or a specific subset.",
            )

            if filter_mode == "Selected Documents":
                selected_names = st.multiselect(
                    "Scope query to:",
                    options=list(doc_options.keys()),
                    default=list(doc_options.keys())[:1],
                    label_visibility="collapsed",
                )
                selected_doc_ids = [doc_options[name] for name in selected_names]

            # List individual documents with delete confirmations
            with st.expander(f"Manage Files ({len(docs)})", expanded=False):
                for doc in docs:
                    d_id = doc["document_id"]
                    col_info, col_del = st.columns([0.75, 0.25])
                    with col_info:
                        st.markdown(
                            f"<div style='font-size: 0.8rem; font-weight: 600; color: #1E293B; word-break: break-all;'>"
                            f"📄 {doc['document_name']}</div>"
                            f"<div style='font-size: 0.7rem; color: #64748B;'>"
                            f"{doc['page_count']} pages • {doc['chunk_count']} chunks</div>",
                            unsafe_allow_html=True,
                        )
                    with col_del:
                        with st.popover("🗑️", help=f"Delete {doc['document_name']}"):
                            st.caption(f"Delete {doc['document_name']}?")
                            st.write("All chunks will be removed from ChromaDB.")
                            if st.button("Delete", key=f"del_confirm_btn_{d_id}", type="primary"):
                                on_delete_document(d_id)
                                st.rerun()

                st.markdown("<hr style='margin: 0.5rem 0;'>", unsafe_allow_html=True)
                with st.popover("🧹 Wipe All Documents", use_container_width=True):
                    st.warning("Are you sure? This will clear all documents from ChromaDB.")
                    if st.button("Yes, Wipe All Collections", key="confirm_wipe_all_btn", type="primary", use_container_width=True):
                        on_clear_all_documents()
                        st.rerun()

        st.markdown("<hr style='margin: 1rem 0; border: none; border-top: 1px solid #E2E8F0;'>", unsafe_allow_html=True)

        # Application & RAG Settings Section
        with st.expander("⚙️ RAG Settings & Parameters", expanded=False):
            st.markdown("<p style='font-size: 0.78rem; color: #64748B; margin-bottom: 0.6rem;'>Tune retrieval sensitivity and response parameters.</p>", unsafe_allow_html=True)

            selected_model = st.selectbox(
                "Gemini Model",
                options=config.AVAILABLE_MODELS,
                index=0,
                help="Google Gemini model used to synthesize grounded responses.",
            )

            chunk_size = st.slider(
                "Chunk Size (characters)",
                min_value=200,
                max_value=1500,
                value=config.DEFAULT_CHUNK_SIZE,
                step=50,
                help="Target length of each text chunk extracted from PDFs (~100-300 tokens).",
            )

            chunk_overlap = st.slider(
                "Chunk Overlap (characters)",
                min_value=0,
                max_value=300,
                value=config.DEFAULT_CHUNK_OVERLAP,
                step=25,
                help="Sliding-window overlap between chunks to preserve boundary context.",
            )

            top_k = st.slider(
                "Retrieved Passages (Top-K)",
                min_value=1,
                max_value=10,
                value=config.DEFAULT_TOP_K,
                step=1,
                help="Maximum candidate passages retrieved from ChromaDB.",
            )

            similarity_threshold = st.slider(
                "Similarity Threshold",
                min_value=0.0,
                max_value=1.0,
                value=config.DEFAULT_SIMILARITY_THRESHOLD,
                step=0.05,
                help="Minimum relevance cut-off. Passages with lower similarity are discarded to avoid hallucinations.",
            )

        # Clean API Connection Status (NO visible API Key input field)
        st.markdown("<hr style='margin: 1rem 0; border: none; border-top: 1px solid #E2E8F0;'>", unsafe_allow_html=True)
        is_api_ready = pipeline.llm_service.is_configured()

        if is_api_ready:
            st.markdown(
                f"""
                <div style="background-color: #ECFDF5; border: 1px solid #A7F3D0; border-radius: 8px; padding: 0.65rem 0.85rem; margin-bottom: 0.5rem;">
                    <div style="display: flex; align-items: center; gap: 8px;">
                        <span style="color: #10B981; font-size: 1rem; line-height: 1;">●</span>
                        <span style="font-size: 0.82rem; font-weight: 700; color: #065F46;">Gemini API Connected</span>
                    </div>
                    <div style="font-size: 0.72rem; color: #047857; margin-top: 4px;">
                        Active Model: <code>{pipeline.llm_service.model_name}</code>
                    </div>
                    <div style="font-size: 0.68rem; color: #64748B; margin-top: 2px;">
                        Loaded securely via environment (.env)
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div style="background-color: #FFFBEB; border: 1px solid #FDE68A; border-radius: 8px; padding: 0.65rem 0.85rem; margin-bottom: 0.5rem;">
                    <div style="display: flex; align-items: center; gap: 8px;">
                        <span style="color: #F59E0B; font-size: 1rem; line-height: 1;">⚠️</span>
                        <span style="font-size: 0.82rem; font-weight: 700; color: #92400E;">API Key Missing</span>
                    </div>
                    <div style="font-size: 0.72rem; color: #B45309; margin-top: 4px;">
                        Please configure <code>GEMINI_API_KEY</code> in your <code>.env</code> file or hosting environment.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            """
            <div style="font-size: 0.7rem; color: #94A3B8; margin-top: 0.8rem; text-align: center;">
                ResearchPilot v1.0 • Built with ChromaDB & Gemini
            </div>
            """,
            unsafe_allow_html=True,
        )

        return {
            "selected_model": selected_model,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "top_k": top_k,
            "similarity_threshold": similarity_threshold,
            "filter_document_ids": selected_doc_ids,
        }
