"""
Stance Detection Example
========================
Identifies the stance (FAVOUR, AGAINST, NEITHER) expressed in a text
toward a specified target topic or claim.

Stance detection differs from sentiment analysis: a text can be
positive in tone yet express opposition to the stated target, or
vice-versa. This example uses zero-shot classification as the
backbone and applies a simple label-mapping to map NLI entailment
labels to stance categories.

Dependencies:
    pip install transformers torch
"""

from transformers import pipeline
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class StanceResult:
    text: str
    target: str
    stance: str          # FAVOUR | AGAINST | NEITHER
    confidence: float    # 0–1
    raw_scores: dict     # label → score from the underlying model


# ---------------------------------------------------------------------------
# Stance mapping
# ---------------------------------------------------------------------------

# NLI hypothesis templates for each stance class
STANCE_HYPOTHESES = {
    "FAVOUR":  "This text supports or agrees with {target}.",
    "AGAINST": "This text opposes or disagrees with {target}.",
    "NEITHER": "This text is neutral toward {target}.",
}


def detect_stance(
    text: str,
    target: str,
    classifier,
    threshold: float = 0.40,
) -> StanceResult:
    """
    Detect the stance of *text* toward *target* using zero-shot classification.

    Args:
        text:       The text to classify.
        target:     The topic or claim being discussed.
        classifier: A Hugging Face zero-shot-classification pipeline.
        threshold:  Minimum confidence to assign FAVOUR or AGAINST;
                    below threshold the stance is returned as NEITHER.

    Returns:
        StanceResult with stance label and confidence.
    """
    candidate_labels = list(STANCE_HYPOTHESES.keys())
    hypothesis_template = "This text {}" .format(
        "supports or agrees with the topic."  # placeholder; overridden below
    )

    # Build per-label hypotheses
    hypotheses = [STANCE_HYPOTHESES[lbl].format(target=target)
                  for lbl in candidate_labels]

    # Zero-shot: compare text against each hypothesis
    result = classifier(
        text,
        candidate_labels=hypotheses,
        multi_label=False,
    )

    # Map hypothesis string back to stance label
    hyp_to_label = {v.format(target=target): k for k, v in STANCE_HYPOTHESES.items()}
    raw_scores = {hyp_to_label[hyp]: score
                  for hyp, score in zip(result["labels"], result["scores"])}

    top_label = max(raw_scores, key=raw_scores.get)
    top_score = raw_scores[top_label]

    # Apply threshold: low confidence → NEITHER
    if top_label != "NEITHER" and top_score < threshold:
        final_stance = "NEITHER"
        final_conf   = raw_scores.get("NEITHER", 1.0 - top_score)
    else:
        final_stance = top_label
        final_conf   = top_score

    return StanceResult(
        text=text,
        target=target,
        stance=final_stance,
        confidence=round(final_conf, 4),
        raw_scores={k: round(v, 4) for k, v in raw_scores.items()},
    )


def print_result(res: StanceResult) -> None:
    """Pretty-print a StanceResult."""
    print(f"\n  Target : {res.target}")
    print(f"  Text   : {res.text[:90]}{'…' if len(res.text) > 90 else ''}")
    print(f"  Stance : {res.stance}  (confidence={res.confidence:.2%})")
    print(f"  Scores : " + "  |  ".join(
        f"{k}: {v:.2%}" for k, v in sorted(res.raw_scores.items())
    ))


def batch_detect(samples: list[tuple[str, str]], classifier) -> list[StanceResult]:
    """
    Run stance detection on a list of (text, target) pairs.

    Args:
        samples:    List of (text, target) tuples.
        classifier: Zero-shot classification pipeline.

    Returns:
        List of StanceResult objects.
    """
    results = []
    for text, target in samples:
        res = detect_stance(text, target, classifier)
        results.append(res)
    return results


def main() -> None:
    """Entry point: initialise the classifier and run stance detection examples."""
    print("Loading zero-shot classification model …")
    classifier = pipeline(
        "zero-shot-classification",
        model="facebook/bart-large-mnli",
    )

    samples = [
        (
            "Renewable energy is essential for reducing carbon emissions "
            "and combating climate change.",
            "renewable energy",
        ),
        (
            "Electric vehicles still have significant range anxiety issues "
            "and the charging infrastructure is simply not ready.",
            "electric vehicles",
        ),
        (
            "The annual conference covered a wide range of topics including "
            "new research findings and industry trends.",
            "renewable energy",
        ),
        (
            "Remote work has dramatically improved work-life balance and "
            "employee productivity.",
            "remote work",
        ),
        (
            "Mandatory vaccination policies infringe on personal freedoms "
            "and should not be enforced by governments.",
            "mandatory vaccination",
        ),
        (
            "The study examined several dietary patterns across different "
            "demographic groups over a ten-year period.",
            "veganism",
        ),
    ]

    print(f"\nAnalysing {len(samples)} (text, target) pairs …")
    results = batch_detect(samples, classifier)

    for res in results:
        print_result(res)

    # Summary statistics
    print("\n--- Summary ---")
    favour  = sum(1 for r in results if r.stance == "FAVOUR")
    against = sum(1 for r in results if r.stance == "AGAINST")
    neither = sum(1 for r in results if r.stance == "NEITHER")
    print(f"  FAVOUR : {favour}")
    print(f"  AGAINST: {against}")
    print(f"  NEITHER: {neither}")
    print("\nStance detection complete.")


if __name__ == "__main__":
    main()
