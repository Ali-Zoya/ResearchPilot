"""
PDF Processing Module for ResearchPilot.

Handles document loading, validation, page-by-page text extraction,
and empty/scanned PDF detection using PyPDF.
"""

from dataclasses import dataclass
import hashlib
import io
import logging
from pathlib import Path
from typing import List, Optional, Tuple, Union
import pypdf

logger = logging.getLogger(__name__)


@dataclass
class ExtractedPage:
    """Represents text extracted from an individual page."""
    page_number: int  # 1-indexed for human readability
    text: str
    char_count: int


@dataclass
class ProcessedDocument:
    """Represents a fully extracted PDF document with metadata."""
    document_id: str
    filename: str
    total_pages: int
    total_characters: int
    pages: List[ExtractedPage]
    file_size_bytes: int
    is_scanned_or_empty: bool = False
    warning_message: Optional[str] = None


class PDFProcessorError(Exception):
    """Custom exception for PDF processing errors."""
    pass


class PDFProcessor:
    """
    Validates and extracts structured text from PDF documents.
    Preserves page boundaries, tracks document IDs, and detects non-extractable files.
    """

    def __init__(self, max_file_size_mb: int = 25):
        self.max_file_size_bytes = max_file_size_mb * 1024 * 1024

    @staticmethod
    def generate_document_id(file_bytes: bytes, filename: str) -> str:
        """Generates a deterministic hash-based document ID based on content and filename."""
        hasher = hashlib.sha256()
        hasher.update(file_bytes)
        hasher.update(filename.encode("utf-8"))
        return hasher.hexdigest()[:16]

    def validate_file(self, filename: str, file_size: int) -> None:
        """Validates file extension and size constraints."""
        if not filename.lower().endswith(".pdf"):
            raise PDFProcessorError(f"Unsupported file format: '{filename}'. Only PDF files are supported.")
        
        if file_size <= 0:
            raise PDFProcessorError(f"File '{filename}' is empty (0 bytes).")

        if file_size > self.max_file_size_bytes:
            max_mb = self.max_file_size_bytes // (1024 * 1024)
            raise PDFProcessorError(
                f"File '{filename}' exceeds maximum allowed size of {max_mb}MB ({file_size / (1024*1024):.1f}MB uploaded)."
            )

    def extract_from_bytes(self, file_bytes: bytes, filename: str) -> ProcessedDocument:
        """
        Extracts text page-by-page from a PDF byte stream.
        
        Args:
            file_bytes: Raw bytes of the uploaded PDF file.
            filename: Original name of the document.
            
        Returns:
            ProcessedDocument containing per-page extracted text and metadata.
            
        Raises:
            PDFProcessorError: If PDF is encrypted, corrupted, or cannot be read.
        """
        self.validate_file(filename, len(file_bytes))
        doc_id = self.generate_document_id(file_bytes, filename)

        try:
            stream = io.BytesIO(file_bytes)
            reader = pypdf.PdfReader(stream)
        except Exception as e:
            logger.error("Failed to read PDF stream for '%s': %s", filename, str(e))
            raise PDFProcessorError(f"Corrupted or invalid PDF format in '{filename}': {str(e)}") from e

        if reader.is_encrypted:
            try:
                # Attempt empty password decrypt in case it's nominally encrypted with blank password
                decrypted = reader.decrypt("")
                if decrypted == pypdf.PasswordType.NOT_DECRYPTED:
                    raise PDFProcessorError(
                        f"The document '{filename}' is password-protected or encrypted. "
                        "Please remove encryption before uploading."
                    )
            except Exception as e:
                raise PDFProcessorError(
                    f"The document '{filename}' is password-protected or encrypted: {str(e)}"
                ) from e

        total_pages = len(reader.pages)
        if total_pages == 0:
            raise PDFProcessorError(f"Document '{filename}' contains 0 pages.")

        extracted_pages: List[ExtractedPage] = []
        total_chars = 0
        non_empty_pages_count = 0

        for page_idx, page in enumerate(reader.pages):
            page_num = page_idx + 1
            try:
                raw_text = page.extract_text() or ""
                # Clean up excessive null bytes or weird control characters
                clean_text = raw_text.replace("\x00", "").strip()
            except Exception as e:
                logger.warning("Error extracting text on page %d of '%s': %s", page_num, filename, str(e))
                clean_text = ""

            char_count = len(clean_text)
            total_chars += char_count
            if char_count > 0:
                non_empty_pages_count += 1

            extracted_pages.append(
                ExtractedPage(
                    page_number=page_num,
                    text=clean_text,
                    char_count=char_count,
                )
            )

        is_scanned_or_empty = (total_chars == 0 or non_empty_pages_count == 0)
        warning_msg: Optional[str] = None

        if is_scanned_or_empty:
            warning_msg = (
                f"Document '{filename}' appears to be a scanned image or contains no extractable text. "
                "Optical Character Recognition (OCR) is not supported in this initial version. "
                "Answers cannot be generated from this document until digitized text is available."
            )
            logger.warning(warning_msg)

        return ProcessedDocument(
            document_id=doc_id,
            filename=filename,
            total_pages=total_pages,
            total_characters=total_chars,
            pages=extracted_pages,
            file_size_bytes=len(file_bytes),
            is_scanned_or_empty=is_scanned_or_empty,
            warning_message=warning_msg,
        )

    def extract_from_path(self, file_path: Union[str, Path]) -> ProcessedDocument:
        """Convenience method to extract text from a local PDF file path."""
        path = Path(file_path)
        if not path.is_file():
            raise PDFProcessorError(f"File not found: {path}")
        with open(path, "rb") as f:
            data = f.read()
        return self.extract_from_bytes(data, path.name)
