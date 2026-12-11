"""
Authorship Attribution with Character N-grams

This module demonstrates how to predict which author wrote a given text
using stylometric features. Character n-gram TF-IDF vectors capture
punctuation habits, function-word usage and spelling preferences, and a
linear classifier is trained on top of them. Useful for forensic text
analysis, plagiarism investigation and literary studies.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

TRAINING_DATA = [
    ("It is a truth universally acknowledged; and yet, one must admit, the matter is rarely so simple.", "formal"),
    ("One cannot, in good conscience, disregard the obligations which society so rightly imposes upon us.", "formal"),
    ("Indeed, the gentleman's conduct was, in every respect, most becoming; nay, it was exemplary.", "formal"),
    ("It would be most unreasonable, I daresay, to expect such punctuality from persons of that sort.", "formal"),
    ("Whereas the committee has deliberated at length, it remains our considered opinion that the proposal is sound.", "formal"),
    ("lol that was sooo funny, can't believe he actually did that!!", "casual"),
    ("omg just got home, so tired... gonna crash early tonight", "casual"),
    ("yeah nah, not really feeling it today tbh, maybe tomorrow??", "casual"),
    ("haha no way, you're kidding me! that's wild", "casual"),
    ("gonna grab some food, wanna come? we can chat later", "casual"),
    ("Measurements were recorded at 5-minute intervals (n = 24); values are reported as mean +/- SD.", "technical"),
    ("The algorithm converges in O(n log n) time; memory usage is bounded by the input size.", "technical"),
    ("Samples were centrifuged at 4000 rpm for 10 min, and the supernatant was discarded.", "technical"),
    ("Figure 3 shows the relationship between latency (ms) and throughput (req/s) under load.", "technical"),
    ("Parameters were estimated by maximum likelihood; standard errors are shown in parentheses.", "technical"),
]

TEST_TEXTS = [
    "One must, of course, acknowledge that such behaviour is rarely tolerated in polite company.",
    "haha omg that's so true, can't even deal rn!!",
    "Results are reported as median (IQR); the runtime scales linearly with n.",
]


def build_pipeline(ngram_range: tuple[int, int] = (2, 4)) -> Pipeline:
    """
    Build a character n-gram TF-IDF + logistic regression pipeline.

    Args:
        ngram_range: Inclusive range of character n-gram sizes.

    Returns:
        An unfitted scikit-learn Pipeline.
    """
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=ngram_range, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000)),
    ])


def train(pipeline: Pipeline, data: list[tuple[str, str]]) -> Pipeline:
    """
    Fit the pipeline on labeled (text, author) pairs.

    Args:
        pipeline: Unfitted pipeline.
        data: List of (text, author_label) tuples.

    Returns:
        The fitted pipeline.
    """
    texts, labels = zip(*data)
    return pipeline.fit(list(texts), list(labels))


def attribute(pipeline: Pipeline, text: str) -> list[tuple[str, float]]:
    """
    Rank candidate authors for a text by predicted probability.

    Args:
        pipeline: Fitted pipeline.
        text: Text of unknown authorship.

    Returns:
        List of (author, probability) sorted from most to least likely.
    """
    probs = pipeline.predict_proba([text])[0]
    classes = pipeline.classes_
    return sorted(zip(classes, probs), key=lambda x: x[1], reverse=True)


def top_features(pipeline: Pipeline, author: str, k: int = 8) -> list[str]:
    """
    Return the character n-grams most indicative of a given author.

    Args:
        pipeline: Fitted pipeline.
        author: Author label to inspect.
        k: Number of n-grams to return.

    Returns:
        List of n-gram strings.
    """
    vec = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    idx = list(clf.classes_).index(author)
    names = vec.get_feature_names_out()
    order = clf.coef_[idx].argsort()[::-1][:k]
    return [names[i] for i in order]


def main() -> None:
    pipeline = train(build_pipeline(), TRAINING_DATA)

    for text in TEST_TEXTS:
        ranking = attribute(pipeline, text)
        print(f"Text: {text}")
        for author, prob in ranking:
            print(f"  {author:<10} {prob:.3f}")
        print()

    for author in pipeline.classes_:
        print(f"Top n-grams for '{author}': {top_features(pipeline, author)}")


if __name__ == "__main__":
    main()
