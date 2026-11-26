"""
Tests for PDF Processing Module.
"""

import io
import pytest
import pypdf
from core.pdf_processor import PDFProcessor, PDFProcessorError


def create_dummy_pdf(pages_text: list) -> bytes:
    """Helper to generate a clean multi-page PDF in-memory using pypdf."""
    writer = pypdf.PdfWriter()
    for text in pages_text:
        # In pypdf, we can add a blank page or add text
        page = writer.add_blank_page(width=612, height=792)
    stream = io.BytesIO()
    writer.write(stream)
    return stream.getvalue()


def test_pdf_validation_extension():
    processor = PDFProcessor()
    with pytest.raises(PDFProcessorError, match="Unsupported file format"):
        processor.validate_file("document.txt", 100)


def test_pdf_validation_empty_size():
    processor = PDFProcessor()
    with pytest.raises(PDFProcessorError, match="empty"):
        processor.validate_file("document.pdf", 0)


def test_pdf_validation_max_size():
    processor = PDFProcessor(max_file_size_mb=1)
    with pytest.raises(PDFProcessorError, match="exceeds maximum allowed size"):
        processor.validate_file("document.pdf", 2 * 1024 * 1024)


def test_generate_document_id():
    doc_id1 = PDFProcessor.generate_document_id(b"content1", "test.pdf")
    doc_id2 = PDFProcessor.generate_document_id(b"content1", "test.pdf")
    doc_id3 = PDFProcessor.generate_document_id(b"content2", "test.pdf")

    assert doc_id1 == doc_id2
    assert doc_id1 != doc_id3
    assert len(doc_id1) == 16


def test_extract_from_bytes_corrupted():
    processor = PDFProcessor()
    with pytest.raises(PDFProcessorError, match="Corrupted or invalid PDF"):
        processor.extract_from_bytes(b"not a valid pdf header", "bad.pdf")
