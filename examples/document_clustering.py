"""
Document Clustering with TF-IDF and K-Means

This module demonstrates unsupervised document clustering using classic
natural language processing techniques. It groups a collection of text
documents into thematic clusters without requiring labeled training data.

Approach:
    1. Preprocess raw text (tokenization, stop-word removal, lemmatization)
    2. Convert documents to TF-IDF feature vectors
    3. Apply K-Means clustering to partition documents into k groups
    4. Identify representative terms for each cluster
    5. Evaluate cluster quality with silhouette score

Dependencies:
    pip install scikit-learn nltk

Usage:
    python document_clustering.py
"""

import re
import nltk
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# Download required NLTK data on first run
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("punkt", quiet=True)

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ---------------------------------------------------------------------------
# Sample corpus — mixed topics: astronomy, cooking, finance, sport
# ---------------------------------------------------------------------------
DOCUMENTS = [
    # Astronomy
    "The Milky Way galaxy contains billions of stars and extends over 100,000 light-years.",
    "Astronomers discovered a new exoplanet orbiting within the habitable zone of a distant star.",
    "Black holes form when massive stars collapse under their own gravitational pull.",
    "The James Webb Space Telescope captures infrared images of the early universe.",
    "Neutron stars are incredibly dense remnants left after a supernova explosion.",
    # Cooking
    "Caramelizing onions slowly over low heat brings out their natural sweetness.",
    "Blanching vegetables briefly in boiling water preserves their color and nutrients.",
    "A good knife technique is fundamental to efficient and safe food preparation.",
    "Fermenting cabbage with salt produces sauerkraut through lactic acid bacteria.",
    "Resting meat after roasting allows the juices to redistribute throughout the cut.",
    # Finance
    "Compound interest accelerates wealth growth by earning returns on prior returns.",
    "Diversifying a portfolio across asset classes reduces overall investment risk.",
    "Central banks adjust interest rates to influence inflation and economic growth.",
    "Bond prices move inversely to interest rates in the fixed-income market.",
    "An emergency fund covering six months of expenses provides financial resilience.",
    # Sport
    "Interval training alternates high-intensity bursts with recovery periods for fitness gains.",
    "Proper warm-up routines reduce the risk of muscle strain during competition.",
    "Team cohesion and communication are decisive factors in tournament performance.",
    "Nutrition timing around workouts significantly impacts recovery and muscle synthesis.",
    "Mental resilience allows athletes to maintain focus under competitive pressure.",
]

TOPIC_LABELS = {0: "Astronomy", 1: "Cooking", 2: "Finance", 3: "Sport"}


# ---------------------------------------------------------------------------
# Text preprocessing
# ---------------------------------------------------------------------------
def preprocess(text: str) -> str:
    """Lowercase, strip punctuation, remove stop-words, and lemmatize."""
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words("english"))

    tokens = re.findall(r"[a-zA-Z]+", text.lower())
    tokens = [lemmatizer.lemmatize(t) for t in tokens if t not in stop_words and len(t) > 2]
    return " ".join(tokens)


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------
def build_tfidf_matrix(docs: list[str], max_features: int = 500):
    """Return (vectorizer, tfidf_matrix) for the preprocessed corpus."""
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(docs)
    return vectorizer, matrix


def cluster_documents(matrix, n_clusters: int = 4, random_state: int = 42):
    """Fit K-Means and return the model."""
    model = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)
    model.fit(matrix)
    return model


def top_terms_per_cluster(vectorizer, model, n_terms: int = 6) -> dict[int, list[str]]:
    """Return the most representative TF-IDF terms for each cluster centroid."""
    feature_names = vectorizer.get_feature_names_out()
    top_terms: dict[int, list[str]] = {}
    for cluster_id, centroid in enumerate(model.cluster_centers_):
        indices = centroid.argsort()[::-1][:n_terms]
        top_terms[cluster_id] = [feature_names[i] for i in indices]
    return top_terms


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def print_cluster_report(
    documents: list[str],
    labels: list[int],
    top_terms: dict[int, list[str]],
    score: float,
    n_clusters: int,
) -> None:
    """Display clustering results in a readable format."""
    print("=" * 70)
    print(f"Document Clustering Report  |  k={n_clusters}  |  Silhouette={score:.3f}")
    print("=" * 70)

    for cluster_id in range(n_clusters):
        member_indices = [i for i, lbl in enumerate(labels) if lbl == cluster_id]
        terms = ", ".join(top_terms[cluster_id])
        print(f"\nCluster {cluster_id}  —  key terms: [{terms}]")
        for idx in member_indices:
            snippet = documents[idx][:75] + ("…" if len(documents[idx]) > 75 else "")
            print(f"  [{idx:02d}] {snippet}")

    print("\n" + "=" * 70)


# ---------------------------------------------------------------------------
# Optimal k selection via silhouette score
# ---------------------------------------------------------------------------
def find_optimal_k(matrix, k_range: range) -> dict[int, float]:
    """Return silhouette scores for each candidate k value."""
    scores: dict[int, float] = {}
    for k in k_range:
        model = KMeans(n_clusters=k, n_init=10, random_state=42)
        predicted = model.fit_predict(matrix)
        scores[k] = silhouette_score(matrix, predicted)
    return scores


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    n_clusters = 4

    # 1. Preprocess
    cleaned = [preprocess(doc) for doc in DOCUMENTS]

    # 2. TF-IDF vectorization
    vectorizer, tfidf_matrix = build_tfidf_matrix(cleaned)
    print(f"Corpus size      : {len(DOCUMENTS)} documents")
    print(f"Vocabulary size  : {tfidf_matrix.shape[1]} features")

    # 3. Cluster
    model = cluster_documents(tfidf_matrix, n_clusters=n_clusters)
    labels: list[int] = model.labels_.tolist()

    # 4. Silhouette score
    score = silhouette_score(tfidf_matrix, labels)

    # 5. Top terms per cluster
    top_terms = top_terms_per_cluster(vectorizer, model)

    # 6. Report
    print_cluster_report(DOCUMENTS, labels, top_terms, score, n_clusters)

    # 7. Optional: scan silhouette scores for k=2..6
    print("\nSilhouette scores for k=2..6:")
    k_scores = find_optimal_k(tfidf_matrix, range(2, 7))
    for k, s in sorted(k_scores.items()):
        bar = "█" * int(s * 40)
        print(f"  k={k}  {s:.3f}  {bar}")

    best_k = max(k_scores, key=k_scores.get)
    print(f"\nBest k by silhouette: {best_k}")


if __name__ == "__main__":
    main()
