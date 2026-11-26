"""
Tests for Text Chunking Module.
"""

import pytest
from core.pdf_processor import ExtractedPage, ProcessedDocument
from core.text_chunker import DocumentChunk, TextChunker


def test_chunker_initialization_validation():
    with pytest.raises(ValueError, match="strictly less"):
        TextChunker(chunk_size=100, chunk_overlap=100)


def test_chunk_page_text_sliding_window():
    chunker = TextChunker(chunk_size=100, chunk_overlap=30, min_chunk_length=10)
    sample_text = (
        "Retrieval-Augmented Generation enhances language models with external knowledge. "
        "Dense vector embeddings capture semantic relationships between concepts in hyperspace. "
        "ChromaDB provides persistent local storage for nearest neighbor similarity search."
    )

    chunks = chunker.chunk_page_text(
        text=sample_text,
        document_id="doc1",
        document_name="test.pdf",
        page_number=1,
    )

    assert len(chunks) > 1
    for chunk in chunks:
        assert isinstance(chunk, DocumentChunk)
        assert chunk.document_id == "doc1"
        assert chunk.document_name == "test.pdf"
        assert chunk.page_number == 1
        assert len(chunk.text) >= 10


def test_chunk_empty_text():
    chunker = TextChunker(chunk_size=200, chunk_overlap=50)
    chunks = chunker.chunk_page_text("", "d1", "test.pdf", 1)
    assert chunks == []


def test_chunk_entire_document():
    chunker = TextChunker(chunk_size=150, chunk_overlap=40, min_chunk_length=15)
    doc = ProcessedDocument(
        document_id="test_doc_123",
        filename="overview.pdf",
        total_pages=2,
        total_characters=300,
        pages=[
            ExtractedPage(
                page_number=1,
                text="Page 1 discusses the fundamental architecture of neural information retrieval systems.",
                char_count=87,
            ),
            ExtractedPage(
                page_number=2,
                text="Page 2 provides empirical evaluation results across precision, recall, and reciprocal rank.",
                char_count=92,
            ),
        ],
        file_size_bytes=1024,
    )

    chunks = chunker.chunk_document(doc)
    assert len(chunks) >= 2
    page_numbers = {c.page_number for c in chunks}
    assert 1 in page_numbers
    assert 2 in page_numbers
