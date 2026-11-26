"""
RAG Pipeline Orchestrator for ResearchPilot.

Glues together:
- PDFProcessor (Ingestion & text extraction)
- TextChunker (Boundary-aware splitting & overlap)
- EmbeddingManager (Sentence Transformers vectorization)
- VectorStore (Persistent ChromaDB)
- Retriever (Semantic search & score thresholding)
- LLMService (Gemini context-grounded response generation)
"""

from dataclasses import dataclass, field
import logging
import time
from typing import Any, Dict, Generator, List, Optional, Tuple

from core.embedding_manager import EmbeddingManager
from core.llm_service import ChatMessage, LLMService, LLMServiceError
from core.pdf_processor import PDFProcessor, PDFProcessorError, ProcessedDocument
from core.retriever import RetrievalContext, Retriever
from core.text_chunker import DocumentChunk, TextChunker
from core.vector_store import SearchResult, VectorStore

logger = logging.getLogger(__name__)


@dataclass
class IngestionResult:
    """Outcome of document ingestion."""
    success: bool
    document_id: str
    filename: str
    total_pages: int
    total_characters: int
    total_chunks: int
    is_scanned_or_empty: bool = False
    warning_message: Optional[str] = None
    error_message: Optional[str] = None
    already_indexed: bool = False


@dataclass
class QueryResult:
    """Outcome of a user query through the RAG pipeline."""
    query: str
    answer: str
    sources: List[SearchResult]
    has_sufficient_context: bool
    latency_seconds: float
    rejection_reason: Optional[str] = None
    model_used: str = ""
    retrieval_latency_seconds: float = 0.0
    generation_latency_seconds: float = 0.0


class RAGPipeline:
    """
    Main coordinator for the ResearchPilot application.
    Enforces a strict separation of concerns between ingestion, retrieval, and generation.
    """

    def __init__(
        self,
        pdf_processor: Optional[PDFProcessor] = None,
        text_chunker: Optional[TextChunker] = None,
        embedding_manager: Optional[EmbeddingManager] = None,
        vector_store: Optional[VectorStore] = None,
        retriever: Optional[Retriever] = None,
        llm_service: Optional[LLMService] = None,
    ):
        self.pdf_processor = pdf_processor or PDFProcessor()
        self.text_chunker = text_chunker or TextChunker()
        self.embedding_manager = embedding_manager or EmbeddingManager()
        self.vector_store = vector_store or VectorStore(persist_directory="data/chroma_db")
        self.retriever = retriever or Retriever(
            embedding_manager=self.embedding_manager,
            vector_store=self.vector_store,
        )
        self.llm_service = llm_service or LLMService()

    def update_settings(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
        model_name: Optional[str] = None,
        gemini_api_key: Optional[str] = None,
    ) -> None:
        """Dynamically applies user configuration updates from the settings panel."""
        if chunk_size is not None or chunk_overlap is not None:
            c_size = chunk_size if chunk_size is not None else self.text_chunker.chunk_size
            c_overlap = chunk_overlap if chunk_overlap is not None else self.text_chunker.chunk_overlap
            self.text_chunker = TextChunker(chunk_size=c_size, chunk_overlap=c_overlap)

        if similarity_threshold is not None:
            self.retriever.similarity_threshold = similarity_threshold

        if model_name is not None or gemini_api_key is not None:
            self.llm_service.update_configuration(api_key=gemini_api_key, model_name=model_name)

    def ingest_pdf(
        self,
        file_bytes: bytes,
        filename: str,
        force_reindex: bool = False,
    ) -> IngestionResult:
        """
        Executes the full document ingestion pipeline:
        Extraction -> Validation -> Chunking -> Embedding -> ChromaDB Indexing.
        """
        try:
            # Step 1: Extract text from PDF
            processed_doc = self.pdf_processor.extract_from_bytes(file_bytes, filename)

            if processed_doc.is_scanned_or_empty:
                return IngestionResult(
                    success=False,
                    document_id=processed_doc.document_id,
                    filename=filename,
                    total_pages=processed_doc.total_pages,
                    total_characters=processed_doc.total_characters,
                    total_chunks=0,
                    is_scanned_or_empty=True,
                    warning_message=processed_doc.warning_message,
                )

            # Step 2: Check if already indexed
            if not force_reindex and self.vector_store.is_document_indexed(processed_doc.document_id):
                stats = self.vector_store.get_collection_stats()
                existing_doc = next(
                    (d for d in stats.get("documents", []) if d["document_id"] == processed_doc.document_id),
                    None,
                )
                chunk_cnt = existing_doc["chunk_count"] if existing_doc else 0
                return IngestionResult(
                    success=True,
                    document_id=processed_doc.document_id,
                    filename=filename,
                    total_pages=processed_doc.total_pages,
                    total_characters=processed_doc.total_characters,
                    total_chunks=chunk_cnt,
                    already_indexed=True,
                )

            # If force_reindex, remove old records first
            if force_reindex and self.vector_store.is_document_indexed(processed_doc.document_id):
                self.vector_store.delete_document(processed_doc.document_id)

            # Step 3: Chunking
            chunks = self.text_chunker.chunk_document(processed_doc)
            if not chunks:
                return IngestionResult(
                    success=False,
                    document_id=processed_doc.document_id,
                    filename=filename,
                    total_pages=processed_doc.total_pages,
                    total_characters=processed_doc.total_characters,
                    total_chunks=0,
                    error_message="Document yielded no text chunks exceeding the minimum length threshold.",
                )

            # Step 4: Embedding generation
            chunk_texts = [c.text for c in chunks]
            embeddings = self.embedding_manager.generate_embeddings(chunk_texts)

            # Step 5: Store in ChromaDB
            indexed_count = self.vector_store.add_chunks(chunks, embeddings)

            return IngestionResult(
                success=True,
                document_id=processed_doc.document_id,
                filename=filename,
                total_pages=processed_doc.total_pages,
                total_characters=processed_doc.total_characters,
                total_chunks=indexed_count,
            )

        except (PDFProcessorError, Exception) as e:
            logger.error("Ingestion failed for '%s': %s", filename, str(e))
            return IngestionResult(
                success=False,
                document_id="",
                filename=filename,
                total_pages=0,
                total_characters=0,
                total_chunks=0,
                error_message=str(e),
            )

    def query(
        self,
        question: str,
        conversation_history: Optional[List[ChatMessage]] = None,
        top_k: int = 4,
        similarity_threshold: Optional[float] = None,
        filter_document_ids: Optional[List[str]] = None,
    ) -> QueryResult:
        """
        Executes end-to-end RAG question answering:
        Embedding -> Vector Search -> Threshold Check -> Grounded LLM Generation.
        """
        start_time = time.time()
        t_ret_start = time.time()
        retrieval_ctx = self.retriever.retrieve(
            query=question,
            top_k=top_k,
            filter_document_ids=filter_document_ids,
            custom_threshold=similarity_threshold,
        )
        retrieval_latency = time.time() - t_ret_start

        # Handle lack of relevant context
        if not retrieval_ctx.has_sufficient_context:
            latency = time.time() - start_time
            return QueryResult(
                query=question,
                answer=(
                    "The uploaded documents do not contain sufficient information to answer this question. "
                    "Try uploading relevant documents, adjusting the similarity threshold in settings, "
                    "or asking a more specific question."
                ),
                sources=retrieval_ctx.passages,
                has_sufficient_context=False,
                latency_seconds=latency,
                rejection_reason=retrieval_ctx.rejection_reason,
                model_used=self.llm_service.model_name,
                retrieval_latency_seconds=retrieval_latency,
                generation_latency_seconds=0.0,
            )

        # Generate answer grounded on retrieved context
        t_gen_start = time.time()
        try:
            answer = self.llm_service.generate_response(
                query=question,
                retrieved_context=retrieval_ctx.context_text,
                conversation_history=conversation_history,
            )
            generation_latency = time.time() - t_gen_start
        except LLMServiceError as e:
            generation_latency = time.time() - t_gen_start
            latency = time.time() - start_time
            return QueryResult(
                query=question,
                answer=f"Error generating response: {str(e)}",
                sources=retrieval_ctx.passages,
                has_sufficient_context=True,
                latency_seconds=latency,
                rejection_reason=f"LLM Error: {str(e)}",
                model_used=self.llm_service.model_name,
                retrieval_latency_seconds=retrieval_latency,
                generation_latency_seconds=generation_latency,
            )

        latency = time.time() - start_time
        return QueryResult(
            query=question,
            answer=answer,
            sources=retrieval_ctx.passages,
            has_sufficient_context=True,
            latency_seconds=latency,
            model_used=self.llm_service.model_name,
            retrieval_latency_seconds=retrieval_latency,
            generation_latency_seconds=generation_latency,
        )

    def stream_query(
        self,
        question: str,
        conversation_history: Optional[List[ChatMessage]] = None,
        top_k: int = 4,
        similarity_threshold: Optional[float] = None,
        filter_document_ids: Optional[List[str]] = None,
    ) -> Tuple[RetrievalContext, Optional[Generator[str, None, None]]]:
        """
        Prepares retrieval and returns streaming generator if context is sufficient.
        """
        retrieval_ctx = self.retriever.retrieve(
            query=question,
            top_k=top_k,
            filter_document_ids=filter_document_ids,
            custom_threshold=similarity_threshold,
        )

        if not retrieval_ctx.has_sufficient_context:
            return retrieval_ctx, None

        stream = self.llm_service.stream_response(
            query=question,
            retrieved_context=retrieval_ctx.context_text,
            conversation_history=conversation_history,
        )
        return retrieval_ctx, stream

    def delete_document(self, document_id: str) -> int:
        """Deletes a document from the persistent vector store."""
        return self.vector_store.delete_document(document_id)

    def clear_all(self) -> None:
        """Clears all indexed documents from the persistent vector store."""
        self.vector_store.clear_all()

    def get_stats(self) -> Dict[str, Any]:
        """Returns statistics on the indexed document collection."""
        return self.vector_store.get_collection_stats()
