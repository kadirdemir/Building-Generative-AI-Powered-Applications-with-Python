"""
Text Anomaly Detection with TF-IDF and Isolation Forest

This module flags documents that look unusual compared to the rest of a
collection. Texts are converted to TF-IDF vectors, reduced with truncated SVD,
and passed to an Isolation Forest, which isolates points that are easy to
separate from the bulk of the data. A second, simpler detector based on mean
cosine distance to the corpus centroid is included for comparison.

Key concepts:
  - Unsupervised outlier detection on text
  - Dimensionality reduction (LSA) before density/isolation methods
  - Anomaly scores and thresholds via expected contamination
"""

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_distances
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer

# Mostly server log style messages, with a few off-topic documents mixed in.
DOCUMENTS = [
    "Connection established to database server on port 5432",
    "Connection closed by database server after timeout",
    "User login succeeded for account from address 10.0.0.12",
    "User login failed for account from address 10.0.0.45",
    "Database query executed in 35 ms on table orders",
    "Database query executed in 120 ms on table customers",
    "Server responded with status 200 for request to the orders endpoint",
    "Server responded with status 500 for request to the payments endpoint",
    "Connection established to cache server on port 6379",
    "User logout succeeded for account from address 10.0.0.12",
    "Database connection pool reached limit of 50 connections",
    "Server responded with status 404 for request to the invoices endpoint",
    "Database query executed in 48 ms on table products",
    "User login succeeded for account from address 10.0.0.77",
    "Preheat the oven and whisk together flour, butter and sugar until smooth",
    "The striker curled a free kick into the top corner in the ninetieth minute",
    "Once upon a time a lonely lighthouse keeper befriended a migrating whale",
]


def build_features(documents, n_components: int = 8):
    """Vectorize with TF-IDF and project to a low-dimensional LSA space."""
    vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2))
    lsa = make_pipeline(
        TruncatedSVD(n_components=n_components, random_state=0),
        Normalizer(copy=False),
    )
    tfidf = vectorizer.fit_transform(documents)
    return lsa.fit_transform(tfidf)


def isolation_forest_scores(features, contamination: float = 0.2):
    """Return (labels, scores); label -1 marks an anomaly, scores lower = stranger."""
    model = IsolationForest(
        n_estimators=200, contamination=contamination, random_state=0
    )
    labels = model.fit_predict(features)
    scores = model.score_samples(features)
    return labels, scores


def centroid_distance_scores(features):
    """Return cosine distance from each document to the corpus centroid."""
    centroid = features.mean(axis=0, keepdims=True)
    return cosine_distances(features, centroid).ravel()


def main():
    features = build_features(DOCUMENTS, n_components=min(8, len(DOCUMENTS) - 1))
    labels, if_scores = isolation_forest_scores(features, contamination=0.2)
    dist_scores = centroid_distance_scores(features)

    # Flag the same number of top-distance documents as the forest flagged
    n_flagged = int((labels == -1).sum())
    dist_flagged = set(np.argsort(dist_scores)[::-1][:n_flagged])

    print(f"{'#':<3} {'IForest':>8} {'CentDist':>9} {'Flags':<10} Text")
    print("-" * 90)
    for i, text in enumerate(DOCUMENTS):
        flags = ("IF " if labels[i] == -1 else "-- ") + ("CD" if i in dist_flagged else "--")
        print(f"{i:<3} {if_scores[i]:>8.3f} {dist_scores[i]:>9.3f} {flags:<10} {text[:55]}")

    print(f"\nIsolation Forest flagged {n_flagged} of {len(DOCUMENTS)} documents:")
    for i in np.where(labels == -1)[0]:
        print(f"  [{i}] {DOCUMENTS[i]}")


if __name__ == "__main__":
    main()
