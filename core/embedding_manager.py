"""
Embedding Manager Module for ResearchPilot.

What are Embeddings and Why are They Required for Semantic Search:
1. Dense Vector Representations: Traditional keyword search (e.g. BM25, regex, SQL LIKE) relies
   on exact lexical string matches. It fails when users express queries using synonyms, paraphrases,
   or conceptual questions (e.g., "fiscal health" vs "quarterly profitability").
2. Semantic Mapping: Sentence Transformers convert unstructured textual passages into dense
   continuous vector spaces (e.g. 384 dimensions for all-MiniLM-L6-v2). Geometrically, sentences
   with similar meanings are mapped to coordinates close to one another in this hyperspace.
3. Cosine Proximity: When vectors are normalized (L2 norm = 1), the dot product of two vectors
   equals their cosine similarity, enabling rapid semantic distance ranking.

Supported Backends:
- Primary: SentenceTransformers ('all-MiniLM-L6-v2') via PyTorch.
- Resilient Fallback: ChromaDB's ONNX-based all-MiniLM-L6-v2 embedding function for environments
  where torch wheels are not native (e.g. nascent Python 3.14 environments).
"""

import logging
from typing import List, Optional, Union
import numpy as np

logger = logging.getLogger(__name__)


class EmbeddingManager:
    """
    Manages loading and inference for Sentence Transformer embedding models.
    Supports batch processing, query embedding, normalization, and graceful error recovery.
    """

    _instance: Optional["EmbeddingManager"] = None
    _model = None
    _backend_type: Optional[str] = None  # "sentence-transformers" or "chroma-onnx"

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._ensure_model_loaded()

    def _ensure_model_loaded(self) -> None:
        """Lazily loads the embedding model if not already in memory."""
        if EmbeddingManager._model is not None:
            return

        # Attempt 1: SentenceTransformers
        try:
            from sentence_transformers import SentenceTransformer
            logger.info("Loading SentenceTransformer model: %s", self.model_name)
            EmbeddingManager._model = SentenceTransformer(self.model_name)
            EmbeddingManager._backend_type = "sentence-transformers"
            logger.info("Successfully loaded SentenceTransformer (%s)", self.model_name)
            return
        except Exception as e_st:
            logger.info("SentenceTransformers not available or failed to load (%s). Falling back to ONNX MiniLM...", str(e_st))

        # Attempt 2: ChromaDB ONNX-based all-MiniLM-L6-v2
        try:
            from chromadb.utils import embedding_functions
            logger.info("Loading ChromaDB ONNX all-MiniLM-L6-v2 default embedding function...")
            EmbeddingManager._model = embedding_functions.DefaultEmbeddingFunction()
            EmbeddingManager._backend_type = "chroma-onnx"
            logger.info("Successfully loaded ONNX MiniLM embedding function.")
            return
        except Exception as e_onnx:
            logger.error("Failed to load both SentenceTransformers and Chroma ONNX backends: %s", str(e_onnx))
            raise RuntimeError(
                f"Could not load embedding model. Ensure either 'sentence-transformers' or 'chromadb' "
                f"with onnxruntime is installed. Error: {str(e_onnx)}"
            ) from e_onnx

    @property
    def model(self):
        self._ensure_model_loaded()
        return EmbeddingManager._model

    def get_embedding_dimension(self) -> int:
        """Returns the dimensionality of vectors produced by the model (384 for all-MiniLM-L6-v2)."""
        if EmbeddingManager._backend_type == "sentence-transformers":
            dim = self.model.get_sentence_embedding_dimension()
            return int(dim) if dim is not None else 384
        return 384

    def generate_embeddings(
        self,
        texts: List[str],
        batch_size: int = 32,
        normalize: bool = True,
    ) -> List[List[float]]:
        """
        Generates vector embeddings for a list of text strings in batches.
        
        Args:
            texts: List of text passages to embed.
            batch_size: Batch size for model inference.
            normalize: If True, vectors are L2-normalized so dot product == cosine similarity.
            
        Returns:
            List of float vectors, each of length `embedding_dimension`.
        """
        if not texts:
            return []

        self._ensure_model_loaded()

        try:
            if EmbeddingManager._backend_type == "sentence-transformers":
                embeddings_arr = self.model.encode(
                    texts,
                    batch_size=batch_size,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                    normalize_embeddings=normalize,
                )
                return embeddings_arr.astype(float).tolist()
            else:
                # Chroma ONNX embedding function takes list of strings and returns embeddings
                raw_embeds = self.model(texts)
                result = []
                for emb in raw_embeds:
                    v = np.array(emb, dtype=float)
                    if normalize:
                        norm = np.linalg.norm(v)
                        if norm > 1e-12:
                            v = v / norm
                    result.append(v.tolist())
                return result
        except Exception as e:
            logger.error("Error during batch embedding generation: %s", str(e))
            raise RuntimeError(f"Failed to generate embeddings: {str(e)}") from e

    def generate_query_embedding(self, query: str, normalize: bool = True) -> List[float]:
        """
        Generates a vector embedding for a single user question.
        
        Args:
            query: User's question or search query string.
            normalize: If True, normalizes vector to unit length.
            
        Returns:
            Single list of floats representing the query vector.
        """
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("Query string cannot be empty for embedding generation.")

        embeddings = self.generate_embeddings([clean_query], batch_size=1, normalize=normalize)
        return embeddings[0]
