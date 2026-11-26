"""
Information Retrieval Metrics for RAG Evaluation.

Implements standard IR metrics to quantitatively evaluate semantic retrieval quality:
- Recall@K: Proportion of relevant documents/chunks retrieved in the top K results.
- Precision@K: Proportion of top K retrieved documents/chunks that are actually relevant.
- Mean Reciprocal Rank (MRR): Multiplicative inverse of the rank of the first relevant chunk.
"""

from typing import List, Set


def precision_at_k(retrieved_ids: List[str], relevant_ids: Set[str], k: int) -> float:
    """
    Computes Precision@K.
    
    Args:
        retrieved_ids: Ordered list of retrieved chunk/document IDs.
        relevant_ids: Set of ground-truth relevant chunk/document IDs.
        k: Cut-off rank.
        
    Returns:
        Precision score between 0.0 and 1.0.
    """
    if k <= 0 or not retrieved_ids:
        return 0.0

    top_k = retrieved_ids[:k]
    hits = sum(1 for item in top_k if item in relevant_ids)
    return hits / float(k)


def recall_at_k(retrieved_ids: List[str], relevant_ids: Set[str], k: int) -> float:
    """
    Computes Recall@K.
    
    Args:
        retrieved_ids: Ordered list of retrieved chunk/document IDs.
        relevant_ids: Set of ground-truth relevant chunk/document IDs.
        k: Cut-off rank.
        
    Returns:
        Recall score bounded between 0.0 and 1.0.
    """
    if not relevant_ids or k <= 0:
        return 0.0

    top_k = retrieved_ids[:k]
    # Unique relevant entities retrieved
    unique_relevant_retrieved = {item for item in top_k if item in relevant_ids}
    return min(1.0, len(unique_relevant_retrieved) / float(len(relevant_ids)))


def reciprocal_rank(retrieved_ids: List[str], relevant_ids: Set[str]) -> float:
    """
    Computes Reciprocal Rank (RR) for a single query.
    1 / rank of the first relevant item, or 0.0 if no relevant items are retrieved.
    """
    for rank, item in enumerate(retrieved_ids, start=1):
        if item in relevant_ids:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(all_retrieved: List[List[str]], all_relevant: List[Set[str]]) -> float:
    """
    Computes Mean Reciprocal Rank (MRR) across multiple queries.
    """
    if not all_retrieved or not all_relevant:
        return 0.0

    rr_scores = [
        reciprocal_rank(retrieved, relevant)
        for retrieved, relevant in zip(all_retrieved, all_relevant)
    ]
    return sum(rr_scores) / float(len(rr_scores))
