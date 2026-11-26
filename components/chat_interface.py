"""
Chat Interface Component for ResearchPilot.

Handles:
- Empty state with 4 interactive suggested questions to help users get started.
- Distinct visual message rendering (User vs AI Assistant).
- Rich Markdown rendering (headings, bullet points, code blocks, tables).
- Copy answer button with copyable text block.
- Verified source citations with expandable passages.
"""

from typing import Any, Callable, Dict, List, Optional
import streamlit as st
from components.source_display import render_citations


def render_chat_interface(
    messages: List[Dict[str, Any]],
    on_send_message: Callable[[str], None],
    on_clear_chat: Callable[[], None],
    is_processing: bool = False,
) -> None:
    """
    Renders the conversational chat interface, suggested queries, and message history.
    """
    # Top Chat Toolbar
    col_title, col_actions = st.columns([0.7, 0.3])
    with col_title:
        st.markdown(
            """
            <div style="font-size: 1.15rem; font-weight: 700; color: #1E293B; display: flex; align-items: center; gap: 8px;">
                <span>💬 Research Assistant Chat</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_actions:
        if messages:
            with st.popover("🧹 Clear Chat", use_container_width=True):
                st.caption("Clear Current Chat?")
                st.write("This will remove all messages in this conversation.")
                if st.button("Confirm Clear", key="confirm_clear_chat_btn", type="primary", use_container_width=True):
                    on_clear_chat()
                    st.rerun()

    st.markdown("<hr style='margin: 0.5rem 0 1rem 0; border: none; border-top: 1px solid #E2E8F0;'>", unsafe_allow_html=True)

    # Empty Chat State with 4 Interactive Suggested Questions
    if not messages:
        st.markdown(
            """
            <div style="background: linear-gradient(135deg, #F8FAFC 0%, #EFF6FF 100%); border: 1px dashed #CBD5E1; border-radius: 12px; padding: 2rem 1.5rem; text-align: center; color: #64748B; margin-bottom: 1.5rem;">
                <div style="width: 48px; height: 48px; background: white; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-size: 1.5rem; margin: 0 auto 0.8rem auto; box-shadow: 0 2px 6px rgba(0,0,0,0.06);">
                    🤖
                </div>
                <div style="font-weight: 700; font-size: 1.1rem; color: #1E293B; margin-bottom: 0.3rem;">
                    Ask ResearchPilot Anything
                </div>
                <div style="font-size: 0.88rem; color: #64748B; max-width: 520px; margin: 0 auto 1.2rem auto; line-height: 1.5;">
                    Your questions are answered strictly using retrieved passages from your indexed PDFs, complete with document citations and page numbers.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div style="margin-bottom: 0.6rem; font-weight: 600; font-size: 0.88rem; color: #334155;">
                💡 Suggested Inquiries to Get Started:
            </div>
            """,
            unsafe_allow_html=True,
        )

        suggested_questions = [
            "What is the primary objective of Retrieval-Augmented Generation?",
            "Why is text chunking with overlap necessary for vector databases?",
            "What role does ChromaDB play in the ResearchPilot architecture?",
            "What happens when an uploaded PDF is a scanned image without digitized text?",
        ]

        c1, c2 = st.columns(2)
        for i, q in enumerate(suggested_questions):
            col = c1 if i % 2 == 0 else c2
            with col:
                if st.button(f"🔍 {q}", key=f"suggested_q_{i}", use_container_width=True):
                    on_send_message(q)
    else:
        # Render Message History
        for idx, msg in enumerate(messages):
            role = msg.get("role", "user")
            content = msg.get("content", "")
            sources = msg.get("sources", [])
            latency = msg.get("latency", None)
            ret_latency = msg.get("retrieval_latency", None)
            gen_latency = msg.get("generation_latency", None)

            if role == "user":
                with st.chat_message("user", avatar="👤"):
                    st.markdown(
                        f"""
                        <div style="font-size: 0.95rem; color: #0F172A; font-weight: 600;">
                            {content}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                with st.chat_message("assistant", avatar="🤖"):
                    # Clean Markdown rendering
                    st.markdown(content)

                    # Action bar with Copy Answer and Latency breakdown
                    col_meta, col_copy = st.columns([0.8, 0.2])
                    with col_meta:
                        if latency is not None:
                            latency_str = f"⏱️ Generated in {latency:.2f}s"
                            if ret_latency and gen_latency:
                                latency_str += f" (Retrieval: {ret_latency:.2f}s • LLM: {gen_latency:.2f}s)"
                            st.markdown(
                                f"<span style='font-size: 0.72rem; color: #94A3B8;'>{latency_str}</span>",
                                unsafe_allow_html=True,
                            )
                    with col_copy:
                        with st.popover("📋 Copy", help="Copy answer text"):
                            st.caption("Copy Answer Text")
                            st.code(content, language="markdown")

                    # Verified Citations
                    if sources:
                        render_citations(sources)

    # Chat Input Box at bottom
    user_query = st.chat_input(
        "Ask a question about your uploaded documents...",
        disabled=is_processing,
    )

    if user_query:
        on_send_message(user_query)
