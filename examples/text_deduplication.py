"""
Text Deduplication using Sentence Embeddings

This module demonstrates how to detect and remove near-duplicate texts
from a collection using sentence-transformer embeddings and cosine similarity.
Useful for cleaning datasets, deduplicating documents, and finding redundant entries.
"""

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


def compute_embeddings(texts: list[str], model_name: str = "all-MiniLM-L6-v2") -> np.ndarray:
    """
    Compute sentence embeddings for a list of texts.

    Args:
        texts: List of input strings to encode.
        model_name: Sentence-transformer model identifier.

    Returns:
        NumPy array of shape (len(texts), embedding_dim).
    """
    model = SentenceTransformer(model_name)
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    return embeddings


def find_duplicates(
    texts: list[str],
    embeddings: np.ndarray,
    threshold: float = 0.90,
) -> list[tuple[int, int, float]]:
    """
    Identify pairs of texts whose cosine similarity exceeds the given threshold.

    Args:
        texts: Original text list (used for display only).
        embeddings: Pre-computed embedding matrix.
        threshold: Similarity score above which two texts are considered duplicates.

    Returns:
        List of (index_a, index_b, similarity_score) tuples.
    """
    sim_matrix = cosine_similarity(embeddings)
    duplicates = []
    n = len(texts)
    for i in range(n):
        for j in range(i + 1, n):
            score = float(sim_matrix[i, j])
            if score >= threshold:
                duplicates.append((i, j, score))
    return duplicates


def deduplicate(
    texts: list[str],
    embeddings: np.ndarray,
    threshold: float = 0.90,
) -> tuple[list[str], list[int]]:
    """
    Remove near-duplicate texts, keeping the first occurrence of each cluster.

    Args:
        texts: List of input strings.
        embeddings: Pre-computed embedding matrix.
        threshold: Similarity threshold for duplicate detection.

    Returns:
        A tuple of (unique_texts, kept_indices) where kept_indices maps each
        unique text back to its position in the original list.
    """
    sim_matrix = cosine_similarity(embeddings)
    n = len(texts)
    removed = set()

    for i in range(n):
        if i in removed:
            continue
        for j in range(i + 1, n):
            if j in removed:
                continue
            if sim_matrix[i, j] >= threshold:
                removed.add(j)

    kept_indices = [i for i in range(n) if i not in removed]
    unique_texts = [texts[i] for i in kept_indices]
    return unique_texts, kept_indices


def main() -> None:
    sample_texts = [
        # Cluster 1 — weather inquiry
        "What is the weather like today?",
        "How is the weather today?",
        "Can you tell me today's weather?",
        # Cluster 2 — programming question
        "How do I reverse a list in Python?",
        "What is the best way to reverse a Python list?",
        # Cluster 3 — unique
        "The Eiffel Tower is located in Paris, France.",
        # Cluster 4 — cooking tip
        "To make pasta, boil water and add salt before cooking.",
        "When cooking pasta, first bring salted water to a boil.",
        # Cluster 5 — unique
        "Photosynthesis converts sunlight into chemical energy.",
    ]

    print("=== Text Deduplication Demo ===\n")
    print(f"Input: {len(sample_texts)} texts\n")

    embeddings = compute_embeddings(sample_texts)

    threshold = 0.88
    duplicate_pairs = find_duplicates(sample_texts, embeddings, threshold=threshold)

    print(f"Near-duplicate pairs (similarity >= {threshold}):")
    if duplicate_pairs:
        for idx_a, idx_b, score in duplicate_pairs:
            print(f"  [{idx_a}] vs [{idx_b}]  score={score:.3f}")
            print(f"       A: {sample_texts[idx_a]}")
            print(f"       B: {sample_texts[idx_b]}")
    else:
        print("  None found.")

    unique_texts, kept_indices = deduplicate(sample_texts, embeddings, threshold=threshold)

    print(f"\nAfter deduplication: {len(unique_texts)} unique texts retained\n")
    for rank, (idx, text) in enumerate(zip(kept_indices, unique_texts), start=1):
        print(f"  {rank}. [original #{idx}] {text}")


if __name__ == "__main__":
    main()
