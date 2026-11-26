"""
Text Chunking Module for ResearchPilot.

Why Chunking is Necessary:
1. LLM Context Constraints: Embedding models and LLMs operate on finite context windows.
   Embedding an entire 50-page paper at once flattens fine-grained semantic details into an
   averaged, diluted vector representation.
2. Retrieval Precision: Smaller chunks allow the vector database to retrieve pinpoint
   paragraphs and sentences strictly relevant to the user's specific query.
3. Citation Transparency: Fine-grained chunks maintain direct traceability back to the exact
   originating page and passage.

Why Overlap is Necessary:
1. Boundary Continuity: Splitting text cleanly at a fixed threshold can slice critical facts,
   names, or sentences in half, causing context fragmentation.
2. Sliding Window Context: An overlap (e.g. 100 characters/tokens) preserves semantic cohesion
   across chunk boundaries so neither edge loses meaning.
"""

from dataclasses import dataclass
import re
from typing import List, Optional
import uuid

from core.pdf_processor import ExtractedPage, ProcessedDocument


@dataclass
class DocumentChunk:
    """Represents a discrete semantic chunk of text with complete provenance metadata."""
    chunk_id: str
    document_id: str
    document_name: str
    page_number: int
    text: str
    char_count: int
    chunk_index_in_doc: int


class TextChunker:
    """
    Splits document pages into manageable, overlapping text chunks while
    preserving sentence boundaries and page-level provenance.
    """

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        min_chunk_length: int = 30,
    ):
        """
        Args:
            chunk_size: Target size in characters (approx 100-125 tokens for 500 chars).
            chunk_overlap: Number of characters to overlap between successive chunks.
            min_chunk_length: Minimum non-whitespace characters required to retain a chunk.
        """
        if chunk_overlap >= chunk_size:
            raise ValueError(
                f"chunk_overlap ({chunk_overlap}) must be strictly less than chunk_size ({chunk_size})"
            )
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_length = min_chunk_length

    def _split_into_sentences(self, text: str) -> List[str]:
        """Splits text on common sentence boundaries (., !, ?, newlines)."""
        # Split by periods, question marks, exclamation marks, or double newlines
        sentence_end = re.compile(r'(?<=[.!?])\s+|\n{2,}')
        raw_sentences = sentence_end.split(text)
        sentences = [s.strip() for s in raw_sentences if s.strip()]
        return sentences

    def chunk_page_text(
        self,
        text: str,
        document_id: str,
        document_name: str,
        page_number: int,
        start_chunk_idx: int = 0,
    ) -> List[DocumentChunk]:
        """
        Chunks text from a single page using sliding window with sentence boundary awareness.
        """
        clean_text = text.strip()
        if not clean_text or len(clean_text) < self.min_chunk_length:
            return []

        chunks: List[DocumentChunk] = []
        sentences = self._split_into_sentences(clean_text)

        if not sentences:
            # Fallback to direct window slicing if no sentences detected
            sentences = [clean_text]

        current_sentences: List[str] = []
        current_len = 0
        global_chunk_idx = start_chunk_idx

        for sentence in sentences:
            sentence_len = len(sentence)
            # If adding this sentence exceeds chunk_size and we already have content:
            if current_len + sentence_len > self.chunk_size and current_sentences:
                chunk_str = " ".join(current_sentences).strip()
                if len(chunk_str) >= self.min_chunk_length:
                    chunk_id = f"{document_id}_p{page_number}_c{global_chunk_idx}"
                    chunks.append(
                        DocumentChunk(
                            chunk_id=chunk_id,
                            document_id=document_id,
                            document_name=document_name,
                            page_number=page_number,
                            text=chunk_str,
                            char_count=len(chunk_str),
                            chunk_index_in_doc=global_chunk_idx,
                        )
                    )
                    global_chunk_idx += 1

                # Retain sentences that fit within overlap window
                overlap_sentences: List[str] = []
                overlap_len = 0
                for s in reversed(current_sentences):
                    if overlap_len + len(s) <= self.chunk_overlap:
                        overlap_sentences.insert(0, s)
                        overlap_len += len(s)
                    else:
                        break
                current_sentences = overlap_sentences
                current_len = sum(len(s) for s in current_sentences)

            # Handle extremely long single sentence that exceeds chunk_size itself
            if sentence_len > self.chunk_size:
                step = self.chunk_size - self.chunk_overlap
                for i in range(0, sentence_len, step):
                    sub_str = sentence[i:i + self.chunk_size].strip()
                    if len(sub_str) >= self.min_chunk_length:
                        chunk_id = f"{document_id}_p{page_number}_c{global_chunk_idx}"
                        chunks.append(
                            DocumentChunk(
                                chunk_id=chunk_id,
                                document_id=document_id,
                                document_name=document_name,
                                page_number=page_number,
                                text=sub_str,
                                char_count=len(sub_str),
                                chunk_index_in_doc=global_chunk_idx,
                            )
                        )
                        global_chunk_idx += 1
                current_sentences = []
                current_len = 0
            else:
                current_sentences.append(sentence)
                current_len += sentence_len

        # Emit any trailing sentences
        if current_sentences:
            final_str = " ".join(current_sentences).strip()
            if len(final_str) >= self.min_chunk_length:
                chunk_id = f"{document_id}_p{page_number}_c{global_chunk_idx}"
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        document_id=document_id,
                        document_name=document_name,
                        page_number=page_number,
                        text=final_str,
                        char_count=len(final_str),
                        chunk_index_in_doc=global_chunk_idx,
                    )
                )

        return chunks

    def chunk_document(self, document: ProcessedDocument) -> List[DocumentChunk]:
        """
        Chunks an entire ProcessedDocument across all its pages.
        Maintains unique chunk IDs, per-page attribution, and ordered indexing.
        """
        all_chunks: List[DocumentChunk] = []
        chunk_counter = 0

        for page in document.pages:
            page_chunks = self.chunk_page_text(
                text=page.text,
                document_id=document.document_id,
                document_name=document.filename,
                page_number=page.page_number,
                start_chunk_idx=chunk_counter,
            )
            all_chunks.extend(page_chunks)
            chunk_counter += len(page_chunks)

        return all_chunks
