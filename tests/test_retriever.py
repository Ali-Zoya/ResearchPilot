"""
Tests for Retriever Module and Scoring.
"""

from unittest.mock import MagicMock
import pytest
from core.embedding_manager import EmbeddingManager
from core.retriever import Retriever
from core.vector_store import SearchResult, VectorStore


def test_retriever_empty_query():
    mock_emb = MagicMock(spec=EmbeddingManager)
    mock_store = MagicMock(spec=VectorStore)

    retriever = Retriever(embedding_manager=mock_emb, vector_store=mock_store)
    ctx = retriever.retrieve("   ")

    assert not ctx.has_sufficient_context
    assert "Query is empty" in ctx.rejection_reason


def test_retriever_threshold_filtering():
    mock_emb = MagicMock(spec=EmbeddingManager)
    mock_emb.generate_query_embedding.return_value = [0.1, 0.2, 0.3]

    mock_store = MagicMock(spec=VectorStore)
    mock_store.similarity_search.return_value = [
        SearchResult(
            chunk_id="c1",
            document_id="d1",
            document_name="doc.pdf",
            page_number=1,
            text="Highly relevant passage on RAG.",
            distance=0.2,
            similarity_score=0.8,
        ),
        SearchResult(
            chunk_id="c2",
            document_id="d1",
            document_name="doc.pdf",
            page_number=2,
            text="Irrelevant passage.",
            distance=0.8,
            similarity_score=0.2,
        ),
    ]

    retriever = Retriever(
        embedding_manager=mock_emb,
        vector_store=mock_store,
        similarity_threshold=0.5,
    )

    ctx = retriever.retrieve("What is RAG?", top_k=2)

    assert ctx.has_sufficient_context
    assert len(ctx.passages) == 1
    assert ctx.passages[0].chunk_id == "c1"
    assert "Highly relevant passage" in ctx.context_text


def test_retriever_all_below_threshold():
    mock_emb = MagicMock(spec=EmbeddingManager)
    mock_emb.generate_query_embedding.return_value = [0.1]

    mock_store = MagicMock(spec=VectorStore)
    mock_store.similarity_search.return_value = [
        SearchResult(
            chunk_id="c1",
            document_id="d1",
            document_name="doc.pdf",
            page_number=1,
            text="Weak match.",
            distance=0.75,
            similarity_score=0.25,
        )
    ]

    retriever = Retriever(
        embedding_manager=mock_emb,
        vector_store=mock_store,
        similarity_threshold=0.5,
    )

    ctx = retriever.retrieve("Complex query")
    assert not ctx.has_sufficient_context
    assert "threshold" in ctx.rejection_reason.lower()
