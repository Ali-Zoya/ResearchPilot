"""
ResearchPilot – AI-Powered Document Research Assistant using RAG and LLMs.
Main Streamlit Application Entrypoint.
"""

from datetime import datetime
import logging
import os
import uuid
import streamlit as st

# Configure root logger
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ResearchPilot")

from config import config
from core.llm_service import ChatMessage
from core.rag_pipeline import RAGPipeline
from components.sidebar import render_sidebar
from components.upload_section import render_document_preview, render_upload_hero, render_upload_section
from components.chat_interface import render_chat_interface
from components.analytics import render_analytics_dashboard

# Configure Streamlit page
st.set_page_config(
    page_title=f"{config.APP_NAME} – AI Document Research Assistant",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for modern SaaS aesthetic
st.markdown(
    """
    <style>
    /* Global Typography & Font System */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    
    /* Main container clean spacing */
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }
    
    /* Subtle rounded cards */
    .stMetric {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.02);
    }
    
    /* Hide Streamlit Deploy button and unnecessary toolbar controls cleanly */
    .stDeployButton,
    [data-testid="stDeployButton"],
    [data-testid="stToolbarActions"],
    header[data-testid="stHeader"] .stDeployButton {
        display: none !important;
    }

    header[data-testid="stHeader"] {
        background-color: transparent !important;
        z-index: 10 !important;
    }

    /* Top Navigation Bar Spacing & Alignment */
    .stTabs {
        margin-top: 18px !important;
        margin-bottom: 20px !important;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 12px !important;
        border-bottom: 1.5px solid #E2E8F0 !important;
        padding-top: 4px !important;
        padding-bottom: 0px !important;
        display: flex !important;
        align-items: center !important;
        flex-wrap: wrap !important;
        overflow-x: auto !important;
        overflow-y: hidden !important;
    }

    .stTabs [data-baseweb="tab"] {
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        gap: 8px !important;
        padding: 10px 22px !important;
        font-weight: 600 !important;
        font-size: 0.92rem !important;
        line-height: 1.4 !important;
        border-radius: 8px 8px 0 0 !important;
        color: #64748B !important;
        white-space: nowrap !important;
        border: none !important;
        background-color: transparent !important;
        transition: color 0.15s ease, background-color 0.15s ease, border-color 0.15s ease !important;
    }

    .stTabs [data-baseweb="tab"]:hover {
        color: #1E293B !important;
        background-color: #F8FAFC !important;
    }

    .stTabs [aria-selected="true"] {
        color: #2563EB !important;
        border-bottom: 2.5px solid #2563EB !important;
        background-color: #EFF6FF !important;
        border-radius: 8px 8px 0 0 !important;
    }

    .stTabs [data-baseweb="tab-highlight"] {
        background-color: #2563EB !important;
        height: 2.5px !important;
    }

    .stTabs [data-baseweb="tab-panel"] {
        padding-top: 1.25rem !important;
    }

    /* Responsive navigation behavior */
    @media (max-width: 768px) {
        .block-container {
            padding-top: 1.2rem !important;
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }
        .stTabs {
            margin-top: 12px !important;
        }
        .stTabs [data-baseweb="tab"] {
            padding: 8px 14px !important;
            font-size: 0.85rem !important;
            gap: 6px !important;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 6px !important;
        }
    }

    /* Primary buttons */
    button[kind="primary"] {
        background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%) !important;
        border: none !important;
        box-shadow: 0 2px 4px rgba(37, 99, 235, 0.2);
        font-weight: 600;
        border-radius: 8px;
    }

    button[kind="primary"]:hover {
        background: linear-gradient(135deg, #1D4ED8 0%, #1E40AF 100%) !important;
        box-shadow: 0 4px 6px rgba(37, 99, 235, 0.3);
    }

    /* Chat bubble enhancements */
    .stChatMessage {
        border-radius: 10px;
        padding: 0.85rem 1.1rem;
        margin-bottom: 0.85rem;
        border: 1px solid #E2E8F0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Initializing Vector Database & Embedding Model...")
def get_rag_pipeline() -> RAGPipeline:
    """Initializes and caches the singleton RAGPipeline instance."""
    logger.info("Initializing singleton RAGPipeline instance...")
    return RAGPipeline()


# Session state initialization
if "conversations" not in st.session_state:
    init_cid = str(uuid.uuid4())
    st.session_state.conversations = {
        init_cid: {
            "title": "Initial Research Chat",
            "messages": [],
            "created_at": datetime.now().isoformat(),
        }
    }
    st.session_state.current_conversation_id = init_cid

if "session_metrics" not in st.session_state:
    st.session_state.session_metrics = {
        "queries_answered": 0,
        "queries_rejected": 0,
        "total_latency": 0.0,
        "avg_latency": 0.0,
        "total_retrieval_latency": 0.0,
        "avg_retrieval_latency": 0.0,
        "total_generation_latency": 0.0,
        "avg_generation_latency": 0.0,
    }

if "eval_history" not in st.session_state:
    st.session_state.eval_history = []

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

pipeline = get_rag_pipeline()


# Sidebar Callback Handlers
def handle_new_conversation():
    new_cid = str(uuid.uuid4())
    st.session_state.conversations[new_cid] = {
        "title": f"Chat {len(st.session_state.conversations) + 1}",
        "messages": [],
        "created_at": datetime.now().isoformat(),
    }
    st.session_state.current_conversation_id = new_cid
    st.rerun()


def handle_switch_conversation(cid: str):
    st.session_state.current_conversation_id = cid
    st.rerun()


def handle_rename_conversation(cid: str, new_title: str):
    if cid in st.session_state.conversations and new_title.strip():
        st.session_state.conversations[cid]["title"] = new_title.strip()
        st.toast("Conversation renamed.", icon="✏️")


def handle_delete_conversation(cid: str):
    if cid in st.session_state.conversations and len(st.session_state.conversations) > 1:
        del st.session_state.conversations[cid]
        st.session_state.current_conversation_id = list(st.session_state.conversations.keys())[0]
        st.rerun()


def handle_delete_document(doc_id: str):
    try:
        pipeline.delete_document(doc_id)
        st.toast("Document removed from vector database.", icon="🗑️")
    except Exception as e:
        st.error(f"Failed to delete document: {e}")


def handle_clear_all_documents():
    try:
        pipeline.clear_all()
        st.toast("All indexed documents cleared.", icon="🧹")
    except Exception as e:
        st.error(f"Failed to clear database: {e}")


# Render Sidebar & collect live settings
settings = render_sidebar(
    pipeline=pipeline,
    current_conversation_id=st.session_state.current_conversation_id,
    conversations=st.session_state.conversations,
    on_new_conversation=handle_new_conversation,
    on_switch_conversation=handle_switch_conversation,
    on_rename_conversation=handle_rename_conversation,
    on_delete_conversation=handle_delete_conversation,
    on_delete_document=handle_delete_document,
    on_clear_all_documents=handle_clear_all_documents,
)

# Apply settings to pipeline
pipeline.update_settings(
    chunk_size=settings["chunk_size"],
    chunk_overlap=settings["chunk_overlap"],
    similarity_threshold=settings["similarity_threshold"],
    model_name=settings["selected_model"],
)

# Active conversation messages
current_cid = st.session_state.current_conversation_id
active_chat = st.session_state.conversations[current_cid]
messages = active_chat["messages"]


def handle_send_message(query_text: str):
    """Processes user query through the RAG pipeline with multi-stage status indicator."""
    if not query_text.strip():
        return

    # Add user message to state
    messages.append({"role": "user", "content": query_text})

    # Prepare conversation history for LLM context
    history_objs = [
        ChatMessage(role=m["role"], content=m["content"])
        for m in messages[:-1]
    ]

    with st.status("🔍 Processing query with ResearchPilot...", expanded=True) as status_box:
        status_box.write("1️⃣ **Searching ChromaDB...** Embedding question & retrieving vector candidates")

        query_result = pipeline.query(
            question=query_text,
            conversation_history=history_objs,
            top_k=settings["top_k"],
            similarity_threshold=settings["similarity_threshold"],
            filter_document_ids=settings["filter_document_ids"],
        )

        if not query_result.has_sufficient_context:
            status_box.update(label="⚠️ Insufficient document context found", state="error", expanded=False)
        else:
            status_box.write(f"2️⃣ **Verifying passages:** Found {len(query_result.sources)} relevant source passages")
            status_box.write("3️⃣ **Synthesizing grounded response:** Formulating cited answer with Gemini")
            status_box.update(label="✅ Response generated successfully!", state="complete", expanded=False)

    # Record message in conversation state
    messages.append({
        "role": "assistant",
        "content": query_result.answer,
        "sources": query_result.sources,
        "latency": query_result.latency_seconds,
        "retrieval_latency": query_result.retrieval_latency_seconds,
        "generation_latency": query_result.generation_latency_seconds,
        "has_context": query_result.has_sufficient_context,
    })

    # Update session metrics
    if query_result.has_sufficient_context:
        st.session_state.session_metrics["queries_answered"] += 1
    else:
        st.session_state.session_metrics["queries_rejected"] += 1

    st.session_state.session_metrics["total_latency"] += query_result.latency_seconds
    st.session_state.session_metrics["total_retrieval_latency"] += query_result.retrieval_latency_seconds
    st.session_state.session_metrics["total_generation_latency"] += query_result.generation_latency_seconds

    total_q = (
        st.session_state.session_metrics["queries_answered"]
        + st.session_state.session_metrics["queries_rejected"]
    )
    if total_q > 0:
        st.session_state.session_metrics["avg_latency"] = (
            st.session_state.session_metrics["total_latency"] / total_q
        )
        st.session_state.session_metrics["avg_retrieval_latency"] = (
            st.session_state.session_metrics["total_retrieval_latency"] / total_q
        )
        st.session_state.session_metrics["avg_generation_latency"] = (
            st.session_state.session_metrics["total_generation_latency"] / total_q
        )

    # Dynamically update conversation title if first exchange
    if len(messages) <= 2:
        clean_title = query_text[:30] + ("..." if len(query_text) > 30 else "")
        active_chat["title"] = clean_title

    st.rerun()


def handle_clear_chat():
    active_chat["messages"] = []


def on_sample_question_click(question: str):
    st.session_state.pending_prompt = question


# Main Application Navigation Tabs
tab_chat, tab_docs, tab_eval = st.tabs([
    "💬 Research & Chat",
    "📚 Document Ingestion & Status",
    "📊 Evaluation & Analytics",
])

with tab_chat:
    stats = pipeline.get_stats()
    has_docs = stats.get("total_chunks", 0) > 0

    if not has_docs:
        # Show introductory onboarding screen
        render_upload_hero(on_sample_question_click=on_sample_question_click)
        render_upload_section(pipeline=pipeline, on_ingestion_complete=lambda: st.rerun())
    else:
        # Handle pending prompt from sample chip clicks
        if st.session_state.pending_prompt:
            prompt_to_send = st.session_state.pending_prompt
            st.session_state.pending_prompt = None
            handle_send_message(prompt_to_send)

        render_chat_interface(
            messages=messages,
            on_send_message=handle_send_message,
            on_clear_chat=handle_clear_chat,
        )

with tab_docs:
    st.markdown("### 📚 Document Management & Vector Index")
    st.markdown("Upload new PDF documents, inspect indexed collections, or preview extracted text chunks.")

    # Upload section
    render_upload_section(pipeline=pipeline, on_ingestion_complete=lambda: st.rerun())

    st.markdown("<hr style='margin: 1.5rem 0;'>", unsafe_allow_html=True)
    st.markdown("### 📋 Currently Indexed Documents")

    stats = pipeline.get_stats()
    docs = stats.get("documents", [])

    if docs:
        for doc in docs:
            d_id = doc["document_id"]
            d_name = doc["document_name"]
            p_count = doc["page_count"]
            c_count = doc["chunk_count"]

            # Safe file size check from local documents storage
            doc_file = config.DOCUMENTS_DIRECTORY / d_name
            file_size_str = "—"
            if doc_file.exists():
                size_mb = doc_file.stat().st_size / (1024 * 1024)
                file_size_str = f"{size_mb:.2f} MB"

            with st.container():
                col_info, col_preview, col_action = st.columns([0.6, 0.2, 0.2])
                with col_info:
                    st.markdown(
                        f"""
                        <div style="background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; padding: 0.75rem 1rem;">
                            <div style="display: flex; align-items: center; justify-content: space-between;">
                                <span style="font-weight: 700; color: #1E293B; font-size: 0.95rem;">📄 {d_name}</span>
                                <span style="background: #ECFDF5; color: #059669; font-size: 0.75rem; font-weight: 700; padding: 2px 8px; border-radius: 9999px;">
                                    ● Indexed & Active
                                </span>
                            </div>
                            <div style="font-size: 0.78rem; color: #64748B; margin-top: 4px;">
                                {p_count} page{'s' if p_count != 1 else ''} • {c_count} vector chunks • File size: {file_size_str}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with col_preview:
                    with st.popover(f"👁️ Preview Text", use_container_width=True):
                        st.markdown(f"**Extracted Text: {d_name}**")
                        render_document_preview(pipeline, d_id, d_name)
                with col_action:
                    with st.popover("🗑️ Delete", use_container_width=True):
                        st.caption(f"Delete {d_name}?")
                        st.write("All vector chunks will be permanently removed from ChromaDB.")
                        if st.button("Confirm Delete", key=f"tab_del_doc_{d_id}", type="primary", use_container_width=True):
                            handle_delete_document(d_id)
                            st.rerun()

                st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
    else:
        st.info("No documents are currently indexed in ChromaDB.")

with tab_eval:
    render_analytics_dashboard(
        pipeline=pipeline,
        session_metrics=st.session_state.session_metrics,
        eval_history=st.session_state.eval_history,
    )
