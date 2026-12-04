"""
Multi-Label Text Classification

Demonstrates how to classify a piece of text into multiple categories
simultaneously. Unlike single-label classification, a text can belong
to more than one category at the same time.

Uses a zero-shot approach with cross-encoder scoring so no task-specific
training data is required.
"""

from transformers import pipeline


def classify_multi_label(
    text: str,
    candidate_labels: list[str],
    threshold: float = 0.5,
) -> dict:
    """
    Assign one or more labels to *text* from *candidate_labels*.

    Parameters
    ----------
    text : str
        The input text to classify.
    candidate_labels : list[str]
        Category names to test against the text.
    threshold : float
        Minimum confidence score (0–1) for a label to be included.

    Returns
    -------
    dict
        {
          "text": ...,
          "labels": [...],   # labels whose score >= threshold
          "scores": {...},   # {label: score} for all candidates
        }
    """
    classifier = pipeline(
        "zero-shot-classification",
        model="facebook/bart-large-mnli",
    )

    # multi_label=True lets each candidate be evaluated independently
    result = classifier(text, candidate_labels, multi_label=True)

    scores = dict(zip(result["labels"], result["scores"]))
    accepted = [lbl for lbl, score in scores.items() if score >= threshold]

    return {
        "text": text,
        "labels": accepted,
        "scores": scores,
    }


def run_examples() -> None:
    """Run a small set of illustrative examples."""

    candidate_labels = [
        "technology",
        "sports",
        "politics",
        "health",
        "environment",
        "finance",
    ]

    examples = [
        "The government announced new carbon-emission regulations that will "
        "affect both the energy industry and public health budgets.",
        "The team's star player suffered a knee injury during last night's "
        "match, raising concerns about their participation in the finals.",
        "Researchers unveiled a wearable biosensor that tracks blood glucose "
        "levels in real time, potentially replacing daily finger-prick tests.",
        "Rising interest rates are slowing down green-energy investments, "
        "even as climate scientists warn of accelerating ice-sheet loss.",
    ]

    for text in examples:
        print("─" * 72)
        output = classify_multi_label(text, candidate_labels, threshold=0.5)
        print(f"Text    : {output['text'][:80]}...")
        print(f"Labels  : {output['labels']}")
        print("Scores  :")
        for lbl, score in sorted(output["scores"].items(), key=lambda x: -x[1]):
            bar = "█" * int(score * 20)
            print(f"  {lbl:<14} {score:.3f}  {bar}")
    print("─" * 72)


def main() -> None:
    """Entry point."""
    print("Multi-Label Text Classification Demo")
    print("=" * 72)
    run_examples()


if __name__ == "__main__":
    main()
