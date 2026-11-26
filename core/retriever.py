"""
Retriever Module for ResearchPilot.

Orchestrates semantic retrieval:
1. Embedding user query using EmbeddingManager.
2. Querying persistent ChromaDB VectorStore.
3. Applying similarity threshold to discard irrelevant or weak matches.
4. Constructing structured, grounded context packages with provenance tags.
"""

from dataclasses import dataclass
import logging
from typing import List, Optional, Tuple

from core.embedding_manager import EmbeddingManager
from core.vector_store import SearchResult, VectorStore

logger = logging.getLogger(__name__)


@dataclass
class RetrievalContext:
    """Encapsulates the structured context assembled for LLM generation."""
    query: str
    passages: List[SearchResult]
    context_text: str
    has_sufficient_context: bool
    rejection_reason: Optional[str] = None


class Retriever:
    """
    Handles context retrieval and filtering for the RAG pipeline.
    Ensures answers are grounded only on passages that pass similarity thresholds.
    """

    def __init__(
        self,
        embedding_manager: EmbeddingManager,
        vector_store: VectorStore,
        similarity_threshold: float = 0.35,
    ):
        self.embedding_manager = embedding_manager
        self.vector_store = vector_store
        self.similarity_threshold = similarity_threshold

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        filter_document_ids: Optional[List[str]] = None,
        custom_threshold: Optional[float] = None,
    ) -> RetrievalContext:
        """
        Retrieves and filters relevant passages for the user query.
        
        Args:
            query: User's question.
            top_k: Maximum candidate passages to retrieve.
            filter_document_ids: Optional filter restricting search to specific uploaded PDFs.
            custom_threshold: Optional override for the similarity threshold.
            
        Returns:
            RetrievalContext with filtered passages and structured context string.
        """
        clean_query = query.strip()
        if not clean_query:
            return RetrievalContext(
                query=query,
                passages=[],
                context_text="",
                has_sufficient_context=False,
                rejection_reason="Query is empty.",
            )

        threshold = custom_threshold if custom_threshold is not None else self.similarity_threshold

        # Step 1: Embed query
        query_embedding = self.embedding_manager.generate_query_embedding(clean_query)

        # Step 2: Query ChromaDB
        candidates = self.vector_store.similarity_search(
            query_embedding=query_embedding,
            top_k=top_k,
            filter_document_ids=filter_document_ids,
        )

        if not candidates:
            return RetrievalContext(
                query=clean_query,
                passages=[],
                context_text="",
                has_sufficient_context=False,
                rejection_reason="No documents have been indexed yet, or no matches found.",
            )

        # Step 3 & 4: Filter passages by similarity threshold
        # In cosine distance: similarity = 1 - distance
        qualified_passages = [
            p for p in candidates if p.similarity_score >= threshold
        ]

        if not qualified_passages:
            best_score = max((p.similarity_score for p in candidates), default=0.0)
            return RetrievalContext(
                query=clean_query,
                passages=candidates,  # Retain candidates for debugging/inspection in UI
                context_text="",
                has_sufficient_context=False,
                rejection_reason=(
                    f"No passages met the relevance threshold (threshold={threshold:.2f}, "
                    f"best match={best_score:.2f})."
                ),
            )

        # Step 5: Format structured context
        context_blocks = []
        for i, passage in enumerate(qualified_passages, 1):
            block = (
                f"[PASSAGE {i}] (Document: {passage.document_name}, Page: {passage.page_number}, "
                f"Relevance: {passage.similarity_score:.2f})\n"
                f"{passage.text.strip()}"
            )
            context_blocks.append(block)

        assembled_context = "\n\n".join(context_blocks)

        return RetrievalContext(
            query=clean_query,
            passages=qualified_passages,
            context_text=assembled_context,
            has_sufficient_context=True,
            rejection_reason=None,
        )
