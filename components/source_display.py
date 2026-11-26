"""
Source Citations Display Component for ResearchPilot.

Renders verified citation cards below every generated response:
- PDF document name
- Page number
- Semantic relevance / similarity percentage
- Expandable accordion with exact retrieved passage
"""

from typing import List
import streamlit as st
from core.vector_store import SearchResult


def render_citations(sources: List[SearchResult]) -> None:
    """
    Renders structured, styled source citations and expandable passages.
    """
    if not sources:
        return

    st.markdown(
        """
        <div style="margin-top: 1.2rem; margin-bottom: 0.6rem; font-weight: 700; font-size: 0.92rem; color: #334155; display: flex; align-items: center; gap: 8px;">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#2563EB" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                <path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"></path>
                <path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"></path>
            </svg>
            <span>Verified Source Citations & Supporting Passages</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    for idx, source in enumerate(sources, start=1):
        relevance_pct = int(round(source.similarity_score * 100))

        if relevance_pct >= 60:
            badge_color = "#10B981"
            badge_bg = "#ECFDF5"
            match_label = "High Match"
        elif relevance_pct >= 40:
            badge_color = "#2563EB"
            badge_bg = "#EFF6FF"
            match_label = "Moderate Match"
        else:
            badge_color = "#F59E0B"
            badge_bg = "#FFFBEB"
            match_label = "Marginal Match"

        header_label = (
            f"📄 Citation [{idx}] – {source.document_name} • Page {source.page_number}  "
            f"({relevance_pct}% {match_label})"
        )

        with st.expander(header_label, expanded=(idx == 1)):
            st.markdown(
                f"""
                <div style="background-color: #F8FAFC; border-left: 3px solid {badge_color}; padding: 0.75rem 1rem; border-radius: 4px; margin-bottom: 0.5rem;">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem; flex-wrap: wrap; gap: 8px;">
                        <span style="font-size: 0.85rem; color: #334155; font-weight: 600;">
                            📄 Document: <span style="color: #1E293B;">{source.document_name}</span> | Page: <span style="color: #1E293B;">{source.page_number}</span>
                        </span>
                        <span style="background-color: {badge_bg}; color: {badge_color}; font-size: 0.75rem; font-weight: 700; padding: 2px 10px; border-radius: 9999px; border: 1px solid {badge_color}33;">
                            Similarity: {source.similarity_score:.3f} ({relevance_pct}%)
                        </span>
                    </div>
                    <div style="font-size: 0.88rem; color: #1E293B; line-height: 1.55; font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; white-space: pre-wrap; background: white; padding: 0.6rem; border-radius: 4px; border: 1px solid #E2E8F0;">
{source.text.strip()}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
