"""
ChromaDB Persistent Vector Store Module for ResearchPilot.

Handles persistent indexing of chunk embeddings, document metadata management,
semantic similarity search with metadata filtering, document deletion, and collection statistics.
"""

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
import chromadb
from chromadb.config import Settings

from core.text_chunker import DocumentChunk

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """Represents a retrieved chunk with its distance / similarity score."""
    chunk_id: str
    document_id: str
    document_name: str
    page_number: int
    text: str
    distance: float  # Cosine distance returned by Chroma (0 = identical, 1 = orthogonal)
    similarity_score: float  # 1.0 - distance


class VectorStore:
    """
    Persistent ChromaDB vector database wrapper.
    Ensures embeddings survive application restarts and supports isolated document operations.
    """

    def __init__(
        self,
        persist_directory: Path,
        collection_name: str = "researchpilot_documents",
    ):
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self._init_client()

    def _init_client(self) -> None:
        """Initializes ChromaDB PersistentClient."""
        try:
            self.client = chromadb.PersistentClient(
                path=str(self.persist_directory),
                settings=Settings(anonymized_telemetry=False, allow_reset=True),
            )
            # Create or get collection configured for cosine distance
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info(
                "Connected to ChromaDB at '%s', collection '%s' (count=%d)",
                self.persist_directory,
                self.collection_name,
                self.collection.count(),
            )
        except Exception as e:
            logger.error("Failed to initialize ChromaDB: %s", str(e))
            raise RuntimeError(f"ChromaDB initialization failed: {str(e)}") from e

    def is_document_indexed(self, document_id: str) -> bool:
        """Checks if any chunks for this document_id are already stored in the vector database."""
        try:
            results = self.collection.get(
                where={"document_id": document_id},
                limit=1,
            )
            return len(results.get("ids", [])) > 0
        except Exception as e:
            logger.warning("Error checking if document '%s' is indexed: %s", document_id, str(e))
            return False

    def add_chunks(
        self,
        chunks: List[DocumentChunk],
        embeddings: List[List[float]],
    ) -> int:
        """
        Stores document chunks and their embeddings into ChromaDB.
        
        Args:
            chunks: List of DocumentChunk objects.
            embeddings: Corresponding vector embeddings.
            
        Returns:
            Number of successfully indexed chunks.
        """
        if not chunks:
            return 0

        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Mismatch: received {len(chunks)} chunks but {len(embeddings)} embeddings."
            )

        ids = [chunk.chunk_id for chunk in chunks]
        documents = [chunk.text for chunk in chunks]
        metadatas = [
            {
                "document_id": chunk.document_id,
                "document_name": chunk.document_name,
                "page_number": int(chunk.page_number),
                "chunk_index": int(chunk.chunk_index_in_doc),
                "char_count": int(chunk.char_count),
            }
            for chunk in chunks
        ]

        try:
            # Upsert into ChromaDB to prevent duplicate collisions
            self.collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )
            logger.info("Successfully indexed %d chunks into ChromaDB.", len(chunks))
            return len(chunks)
        except Exception as e:
            logger.error("Error indexing chunks into ChromaDB: %s", str(e))
            raise RuntimeError(f"ChromaDB indexing failed: {str(e)}") from e

    def similarity_search(
        self,
        query_embedding: List[float],
        top_k: int = 4,
        filter_document_ids: Optional[List[str]] = None,
    ) -> List[SearchResult]:
        """
        Retrieves top_k nearest document chunks for a given query vector.
        
        Args:
            query_embedding: Question vector representation.
            top_k: Number of chunks to retrieve.
            filter_document_ids: Optional list of document_ids to restrict search to.
            
        Returns:
            List of SearchResult objects ordered by relevance.
        """
        total_count = self.collection.count()
        if total_count == 0:
            return []

        # Effective k cannot exceed total items
        n_results = min(top_k, total_count)

        where_clause: Optional[Dict[str, Any]] = None
        if filter_document_ids:
            if len(filter_document_ids) == 1:
                where_clause = {"document_id": filter_document_ids[0]}
            elif len(filter_document_ids) > 1:
                where_clause = {"document_id": {"$in": filter_document_ids}}

        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where=where_clause,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as e:
            logger.error("Similarity search query failed: %s", str(e))
            raise RuntimeError(f"Vector search failed: {str(e)}") from e

        search_results: List[SearchResult] = []
        if not results.get("ids") or not results["ids"][0]:
            return []

        ids = results["ids"][0]
        docs = results["documents"][0] if results.get("documents") else []
        metas = results["metadatas"][0] if results.get("metadatas") else []
        distances = results["distances"][0] if results.get("distances") else []

        for i, chunk_id in enumerate(ids):
            dist = float(distances[i]) if i < len(distances) else 0.0
            # Cosine distance in Chroma ranges from 0 (identical) to 2 (opposite)
            # Similarity score: 1.0 - distance (or bounded between 0 and 1)
            similarity = max(0.0, min(1.0, 1.0 - dist))
            meta = metas[i] if i < len(metas) else {}
            text = docs[i] if i < len(docs) else ""

            search_results.append(
                SearchResult(
                    chunk_id=chunk_id,
                    document_id=meta.get("document_id", ""),
                    document_name=meta.get("document_name", "Unknown"),
                    page_number=int(meta.get("page_number", 1)),
                    text=text,
                    distance=dist,
                    similarity_score=similarity,
                )
            )

        return search_results

    def delete_document(self, document_id: str) -> int:
        """
        Deletes all chunks and vectors belonging to a specific document_id.
        Ensures other documents in the database remain completely intact.
        
        Returns:
            Number of chunks removed (approximate based on count difference).
        """
        before_count = self.collection.count()
        try:
            self.collection.delete(where={"document_id": document_id})
            after_count = self.collection.count()
            deleted = before_count - after_count
            logger.info("Deleted document '%s' (%d chunks removed).", document_id, deleted)
            return deleted
        except Exception as e:
            logger.error("Failed to delete document '%s': %s", document_id, str(e))
            raise RuntimeError(f"Failed to delete document from database: {str(e)}") from e

    def clear_all(self) -> None:
        """Deletes all indexed records and recreates an empty collection."""
        try:
            self.client.delete_collection(name=self.collection_name)
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info("Cleared entire ChromaDB collection '%s'.", self.collection_name)
        except Exception as e:
            logger.error("Error resetting collection: %s", str(e))
            raise RuntimeError(f"Failed to clear database collection: {str(e)}") from e

    def get_document_chunks_preview(self, document_id: str, limit: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieves sample chunk passages and page numbers for a document to support UI inspection.
        """
        try:
            res = self.collection.get(
                where={"document_id": document_id},
                limit=limit,
                include=["documents", "metadatas"],
            )
            previews = []
            docs = res.get("documents", [])
            metas = res.get("metadatas", [])
            for i in range(len(docs)):
                m = metas[i] if i < len(metas) else {}
                previews.append({
                    "page_number": m.get("page_number", 1),
                    "chunk_index": m.get("chunk_index", i),
                    "char_count": m.get("char_count", len(docs[i])),
                    "text": docs[i],
                })
            return previews
        except Exception as e:
            logger.warning("Error fetching chunk preview for '%s': %s", document_id, str(e))
            return []

    def get_collection_stats(self) -> Dict[str, Any]:
        """
        Returns summary statistics regarding indexed documents and chunks.
        """
        total_chunks = self.collection.count()
        if total_chunks == 0:
            return {
                "total_chunks": 0,
                "total_documents": 0,
                "documents": [],
            }

        try:
            # Fetch all metadata records to aggregate document details
            records = self.collection.get(include=["metadatas"])
            metas = records.get("metadatas", [])
            doc_map: Dict[str, Dict[str, Any]] = {}

            for meta in metas:
                if not meta:
                    continue
                d_id = meta.get("document_id", "unknown")
                d_name = meta.get("document_name", "Unknown")
                p_num = meta.get("page_number", 1)

                if d_id not in doc_map:
                    doc_map[d_id] = {
                        "document_id": d_id,
                        "document_name": d_name,
                        "chunk_count": 0,
                        "pages": set(),
                    }
                doc_map[d_id]["chunk_count"] += 1
                doc_map[d_id]["pages"].add(p_num)

            doc_summaries = []
            for d in doc_map.values():
                doc_summaries.append({
                    "document_id": d["document_id"],
                    "document_name": d["document_name"],
                    "chunk_count": d["chunk_count"],
                    "page_count": len(d["pages"]),
                })

            return {
                "total_chunks": total_chunks,
                "total_documents": len(doc_summaries),
                "documents": doc_summaries,
            }
        except Exception as e:
            logger.warning("Error computing collection stats: %s", str(e))
            return {
                "total_chunks": total_chunks,
                "total_documents": 0,
                "documents": [],
            }
