"""
Integration Tests for RAG Pipeline.
"""

from unittest.mock import MagicMock, patch
import pytest
from core.llm_service import LLMService
from core.pdf_processor import ExtractedPage, ProcessedDocument
from core.rag_pipeline import RAGPipeline
from core.retriever import RetrievalContext
from core.text_chunker import DocumentChunk
from core.vector_store import SearchResult


def test_pipeline_query_sufficient_context():
    # Setup mocks
    mock_pdf = MagicMock()
    mock_chunker = MagicMock()
    mock_emb = MagicMock()
    mock_store = MagicMock()
    mock_retriever = MagicMock()
    mock_llm = MagicMock()

    mock_llm.model_name = "gemini-1.5-flash"
    mock_llm.generate_response.return_value = (
        "Retrieval-Augmented Generation combines retrieval systems with LLMs [sample.pdf, Page 1]."
    )

    sample_search_result = SearchResult(
        chunk_id="c1",
        document_id="d1",
        document_name="sample.pdf",
        page_number=1,
        text="RAG combines retrieval with generative LLMs.",
        distance=0.1,
        similarity_score=0.9,
    )

    mock_retriever.retrieve.return_value = RetrievalContext(
        query="What is RAG?",
        passages=[sample_search_result],
        context_text="[PASSAGE 1] (Document: sample.pdf, Page: 1)\nRAG combines retrieval with generative LLMs.",
        has_sufficient_context=True,
    )

    pipeline = RAGPipeline(
        pdf_processor=mock_pdf,
        text_chunker=mock_chunker,
        embedding_manager=mock_emb,
        vector_store=mock_store,
        retriever=mock_retriever,
        llm_service=mock_llm,
    )

    res = pipeline.query("What is RAG?")

    assert res.has_sufficient_context
    assert "Retrieval-Augmented Generation" in res.answer
    assert len(res.sources) == 1
    assert res.sources[0].document_name == "sample.pdf"
    assert res.sources[0].page_number == 1
    assert res.latency_seconds >= 0.0


def test_pipeline_query_insufficient_context_no_hallucination():
    mock_retriever = MagicMock()
    mock_llm = MagicMock()

    mock_retriever.retrieve.return_value = RetrievalContext(
        query="Explain quantum computing.",
        passages=[],
        context_text="",
        has_sufficient_context=False,
        rejection_reason="No documents have been indexed yet.",
    )

    pipeline = RAGPipeline(
        retriever=mock_retriever,
        llm_service=mock_llm,
    )

    res = pipeline.query("Explain quantum computing.")

    assert not res.has_sufficient_context
    assert "do not contain sufficient information" in res.answer.lower()
    # Ensure LLM was NOT called to fabricate an ungrounded answer
    mock_llm.generate_response.assert_not_called()


def test_pipeline_ingest_scanned_pdf():
    mock_pdf = MagicMock()
    mock_pdf.extract_from_bytes.return_value = ProcessedDocument(
        document_id="scanned_123",
        filename="scanned.pdf",
        total_pages=3,
        total_characters=0,
        pages=[],
        file_size_bytes=50000,
        is_scanned_or_empty=True,
        warning_message="Document appears to be a scanned image.",
    )

    pipeline = RAGPipeline(pdf_processor=mock_pdf)
    res = pipeline.ingest_pdf(b"fake_bytes", "scanned.pdf")

    assert not res.success
    assert res.is_scanned_or_empty
    assert "scanned" in res.warning_message.lower()
