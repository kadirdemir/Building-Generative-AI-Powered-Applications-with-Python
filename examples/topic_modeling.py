"""
Topic Modeling with Latent Dirichlet Allocation (LDA)

This module demonstrates how to discover hidden thematic structure in a
collection of text documents using Latent Dirichlet Allocation (LDA).

LDA is a generative probabilistic model that treats each document as a
mixture of latent topics and each topic as a probability distribution over
words. Given a corpus, LDA infers both the topic-word distributions and
the document-topic distributions without requiring labeled training data.

Workflow:
  1. Tokenize and filter documents (remove stopwords, short tokens).
  2. Build a bag-of-words vocabulary (count matrix via CountVectorizer).
  3. Fit an LDA model on the count matrix.
  4. Display the top words per discovered topic.
  5. Show each document's dominant topic assignment.

Requirements:
    pip install scikit-learn
"""

import re
from typing import List, Tuple, Dict
from collections import Counter


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

STOPWORDS: frozenset = frozenset({
    'a', 'an', 'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to',
    'for', 'of', 'with', 'by', 'from', 'is', 'are', 'was', 'were',
    'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did',
    'will', 'would', 'could', 'should', 'may', 'might', 'shall', 'can',
    'that', 'this', 'these', 'those', 'it', 'its', 'as', 'up', 'out',
    'about', 'into', 'through', 'during', 'before', 'after', 'above',
    'below', 'between', 'each', 'more', 'most', 'other', 'some', 'such',
    'than', 'too', 'very', 's', 't', 'just', 'not', 'also', 'so',
    'then', 'there', 'when', 'where', 'which', 'who', 'how', 'what',
    'all', 'both', 'any', 'their', 'they', 'them', 'we', 'our', 'us',
    'you', 'your', 'he', 'she', 'his', 'her', 'i', 'my', 'me', 'if',
    'no', 'while', 'now', 'only', 'even', 'much', 'many', 'over', 'one',
    'two', 'new', 'use', 'used', 'using', 'like', 'make', 'made',
    'get', 'got', 'can', 'also', 'well', 'made', 'including',
})


def tokenize(text: str, min_length: int = 3) -> List[str]:
    """
    Lowercase, strip punctuation, and return filtered tokens.

    Args:
        text: Raw document text.
        min_length: Minimum token character length to keep.

    Returns:
        Filtered list of lowercase word tokens.
    """
    text = text.lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    tokens = text.split()
    return [t for t in tokens if len(t) >= min_length and t not in STOPWORDS]


# ---------------------------------------------------------------------------
# Vocabulary and count matrix (pure Python, no external deps)
# ---------------------------------------------------------------------------

def build_vocabulary(tokenized_docs: List[List[str]],
                     min_df: int = 2) -> List[str]:
    """
    Build a vocabulary from tokenized documents.

    Only terms that appear in at least *min_df* documents are kept, which
    removes very rare tokens that add noise to the model.

    Args:
        tokenized_docs: List of token lists, one per document.
        min_df: Minimum number of documents a term must appear in.

    Returns:
        Sorted list of vocabulary terms.
    """
    doc_freq: Counter = Counter()
    for tokens in tokenized_docs:
        doc_freq.update(set(tokens))
    return sorted(term for term, freq in doc_freq.items() if freq >= min_df)


def build_count_matrix(tokenized_docs: List[List[str]],
                       vocab: List[str]) -> List[List[int]]:
    """
    Create a document-term count matrix.

    Args:
        tokenized_docs: List of token lists.
        vocab: Ordered list of vocabulary terms.

    Returns:
        2-D list of shape (n_docs, vocab_size) with term counts.
    """
    term_index: Dict[str, int] = {term: i for i, term in enumerate(vocab)}
    matrix: List[List[int]] = []
    for tokens in tokenized_docs:
        row = [0] * len(vocab)
        for token in tokens:
            if token in term_index:
                row[term_index[token]] += 1
        matrix.append(row)
    return matrix


# ---------------------------------------------------------------------------
# LDA (via scikit-learn)
# ---------------------------------------------------------------------------

def fit_lda(count_matrix: List[List[int]],
            n_topics: int = 4,
            n_iter: int = 20,
            random_state: int = 42):
    """
    Fit a Latent Dirichlet Allocation model on a count matrix.

    Args:
        count_matrix: Document-term count matrix (list-of-lists).
        n_topics: Number of latent topics to discover.
        n_iter: Maximum number of EM iterations.
        random_state: Seed for reproducibility.

    Returns:
        Fitted sklearn LatentDirichletAllocation model.
    """
    from sklearn.decomposition import LatentDirichletAllocation
    import numpy as np

    X = np.array(count_matrix, dtype=int)
    lda = LatentDirichletAllocation(
        n_components=n_topics,
        max_iter=n_iter,
        learning_method='batch',
        random_state=random_state,
    )
    lda.fit(X)
    return lda


def top_words_per_topic(lda_model,
                        vocab: List[str],
                        n_words: int = 8) -> List[List[str]]:
    """
    Return the top *n_words* terms for each discovered topic.

    Each row in ``lda_model.components_`` contains un-normalised word
    weights for one topic; higher weight → more characteristic of the topic.

    Args:
        lda_model: Fitted LatentDirichletAllocation model.
        vocab: Vocabulary list aligned with the model's feature columns.
        n_words: Number of top terms to return per topic.

    Returns:
        List of word lists, one per topic.
    """
    import numpy as np

    topics: List[List[str]] = []
    for topic_weights in lda_model.components_:
        top_indices = np.argsort(topic_weights)[::-1][:n_words]
        topics.append([vocab[i] for i in top_indices])
    return topics


def document_topic_distribution(lda_model,
                                count_matrix: List[List[int]]):
    """
    Compute the per-document topic probability distribution.

    Args:
        lda_model: Fitted LatentDirichletAllocation model.
        count_matrix: Document-term count matrix.

    Returns:
        2-D numpy array of shape (n_docs, n_topics).
    """
    import numpy as np

    X = np.array(count_matrix, dtype=int)
    return lda_model.transform(X)


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

def print_topics(topic_words: List[List[str]]) -> None:
    """Print discovered topics with their representative words."""
    print("\nDiscovered Topics")
    print("=" * 50)
    for idx, words in enumerate(topic_words):
        print(f"  Topic {idx + 1}: {', '.join(words)}")


def print_document_assignments(docs: List[str],
                               dist,
                               labels: List[str]) -> None:
    """
    Print the dominant topic for each document.

    Args:
        docs: Original document strings (for display).
        dist: Document-topic distribution array.
        labels: Short topic label strings.
    """
    import numpy as np

    print("\nDocument → Topic Assignments")
    print("=" * 50)
    for i, (doc, probs) in enumerate(zip(docs, dist)):
        dominant = int(np.argmax(probs))
        snippet = doc.strip().split('\n')[0][:70].strip()
        print(f"  Doc {i + 1} [{labels[dominant]}]  \"{snippet}...\"")
        prob_str = '  '.join(f"T{j+1}:{p:.2f}" for j, p in enumerate(probs))
        print(f"         Probs: {prob_str}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Demonstrate topic modeling on a small corpus of thematic documents.

    The corpus contains documents from four broad themes — space exploration,
    climate science, software engineering, and nutrition — to illustrate
    how LDA separates them into coherent latent topics.
    """
    corpus: List[str] = [
        # Space
        """
        Astronomers have discovered thousands of exoplanets orbiting distant stars
        using the transit photometry method. The James Webb Space Telescope provides
        unprecedented infrared observations of galaxies and nebulae. Mars rover
        missions continue to analyse soil composition and search for biosignatures.
        Rocket propulsion technology advances are enabling reusable launch vehicles.
        """,
        """
        The solar system formed approximately 4.6 billion years ago from a rotating
        cloud of gas and dust. Gravitational collapse concentrated mass into the Sun
        and surrounding protoplanetary disc. Jupiter's massive gravity shields the
        inner planets from many asteroid impacts. Comets originating in the Oort Cloud
        carry volatile compounds and water ice across vast interplanetary distances.
        """,
        # Climate
        """
        Ocean acidification occurs as seawater absorbs atmospheric carbon dioxide,
        lowering pH levels and threatening coral reef ecosystems. Glacial retreat in
        Greenland and Antarctica contributes to measurable sea-level rise each decade.
        Paleoclimatology studies ice cores to reconstruct historical temperature records
        spanning hundreds of thousands of years. Methane released from thawing permafrost
        creates a positive feedback loop in the global carbon cycle.
        """,
        """
        Extreme precipitation events are becoming more frequent as warmer air holds
        more moisture. Drought cycles in sub-Saharan Africa are intensifying,
        affecting agricultural yields and water availability. Reforestation programmes
        sequester carbon while restoring biodiversity and stabilising local water cycles.
        Renewable energy transition is essential to limit warming to 1.5 degrees Celsius
        relative to pre-industrial baseline temperatures.
        """,
        # Software engineering
        """
        Version control systems like Git enable distributed collaboration on large
        codebases. Continuous integration pipelines automatically run unit tests and
        static analysis tools on every commit. Containerisation with Docker ensures
        reproducible deployment environments across development and production servers.
        Microservices architectures decompose applications into independently deployable
        services communicating over well-defined APIs.
        """,
        """
        Database indexing strategies significantly reduce query execution time for large
        tables. Relational databases enforce ACID properties to maintain data consistency
        during concurrent transactions. Caching layers built with Redis or Memcached
        reduce latency for frequently accessed data. Profiling tools help engineers
        identify bottlenecks in CPU-bound and memory-bound code paths.
        """,
        # Nutrition
        """
        Dietary fibre from whole grains, legumes, and vegetables supports healthy
        gut microbiome composition. Omega-3 fatty acids found in oily fish and flaxseeds
        reduce inflammation markers and support cardiovascular health. Micronutrients
        such as zinc, magnesium, and B vitamins play essential roles in enzymatic
        reactions throughout the body. Adequate hydration is critical for kidney
        function and thermoregulation.
        """,
        """
        Protein synthesis requires all essential amino acids obtained through dietary
        sources such as eggs, meat, dairy, and complementary plant proteins. The
        glycaemic index measures how rapidly carbohydrates raise blood glucose
        concentrations. Caloric restriction combined with resistance training preserves
        lean muscle mass during weight management. Probiotic-rich fermented foods
        including yoghurt and kefir support digestive enzyme activity.
        """,
    ]

    # Assign short theme labels for display (we do NOT feed these into LDA)
    doc_labels = [
        "Space", "Space",
        "Climate", "Climate",
        "Software", "Software",
        "Nutrition", "Nutrition",
    ]

    n_topics = 4

    # --- Preprocessing ---
    print("Preprocessing corpus …")
    tokenized = [tokenize(doc) for doc in corpus]
    vocab = build_vocabulary(tokenized, min_df=2)
    count_matrix = build_count_matrix(tokenized, vocab)
    print(f"  Corpus: {len(corpus)} documents | Vocabulary: {len(vocab)} terms")

    # --- Fit LDA ---
    print(f"Fitting LDA with {n_topics} topics …")
    lda = fit_lda(count_matrix, n_topics=n_topics, n_iter=30)

    # --- Display topics ---
    topic_words = top_words_per_topic(lda, vocab, n_words=8)
    print_topics(topic_words)

    # Build short topic labels from top words
    short_labels = [f"T{i+1}({words[0]})" for i, words in enumerate(topic_words)]

    # --- Document assignments ---
    dist = document_topic_distribution(lda, count_matrix)
    print_document_assignments(corpus, dist, short_labels)

    # --- Summary statistics ---
    import numpy as np

    print("\nTopic Prevalence Across Corpus")
    print("=" * 50)
    mean_probs = dist.mean(axis=0)
    for idx, (prob, words) in enumerate(zip(mean_probs, topic_words)):
        bar = "█" * int(prob * 40)
        print(f"  Topic {idx + 1} ({prob:.3f})  {bar}  [{', '.join(words[:3])}]")

    # --- Perplexity (lower = better fit) ---
    X = np.array(count_matrix, dtype=int)
    perplexity = lda.perplexity(X)
    print(f"\nModel perplexity: {perplexity:.2f}  (lower is better)")
    print("\nDone.")


if __name__ == '__main__':
    main()
