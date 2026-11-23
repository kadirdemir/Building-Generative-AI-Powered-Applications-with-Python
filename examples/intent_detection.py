"""
Intent Detection using Zero-Shot and Few-Shot Classification

This module demonstrates how to detect user intent from text using the
Hugging Face `transformers` library. Intent detection maps free-form
user utterances to a predefined set of action categories — a core
building block in dialog systems, voice assistants, and routing pipelines.

Two approaches are shown:
  1. Zero-shot classification via a pre-trained NLI model (no labelled data
     needed at inference time).
  2. A lightweight keyword-based fallback for environments without a GPU or
     network access, illustrating how rule-based and model-based approaches
     can coexist in production.

Requirements:
    pip install transformers torch
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class IntentResult:
    """Holds the detected intent and associated confidence scores."""

    utterance: str
    top_intent: str
    scores: Dict[str, float] = field(default_factory=dict)
    method: str = "model"

    def __str__(self) -> str:
        score_str = ", ".join(
            f"{k}: {v:.3f}" for k, v in sorted(self.scores.items(), key=lambda x: -x[1])
        )
        return (
            f"Utterance : {self.utterance!r}\n"
            f"Top intent: {self.top_intent!r}  (method={self.method})\n"
            f"Scores    : {score_str}\n"
        )


# ---------------------------------------------------------------------------
# Keyword-based fallback classifier
# ---------------------------------------------------------------------------

KEYWORD_MAP: Dict[str, List[str]] = {
    "book_flight": [
        r"\bbook\b", r"\breserve\b", r"\bfly\b", r"\bticket\b", r"\bflight\b",
    ],
    "check_weather": [
        r"\bweather\b", r"\bforecast\b", r"\brain\b", r"\bsunny\b", r"\btemperature\b",
    ],
    "play_music": [
        r"\bplay\b", r"\bmusic\b", r"\bsong\b", r"\btrack\b", r"\balbum\b",
    ],
    "set_reminder": [
        r"\bremind\b", r"\breminder\b", r"\balarm\b", r"\bschedule\b", r"\bnotif",
    ],
    "get_directions": [
        r"\bdirection\b", r"\bnavigate\b", r"\bmap\b", r"\broute\b", r"\bhow (to|do I) get\b",
    ],
    "search_web": [
        r"\bsearch\b", r"\blook up\b", r"\bfind\b", r"\bgoogle\b", r"\bwhat is\b",
    ],
}


def keyword_classify(utterance: str, intents: List[str]) -> IntentResult:
    """
    Classify intent via simple keyword matching.

    Returns scores proportional to the number of pattern matches, normalised
    to sum to 1.  Intents not in KEYWORD_MAP receive a small uniform prior.
    """
    text = utterance.lower()
    raw: Dict[str, float] = {}

    for intent in intents:
        patterns = KEYWORD_MAP.get(intent, [])
        hits = sum(1 for p in patterns if re.search(p, text))
        raw[intent] = float(hits)

    total = sum(raw.values()) or 1.0
    # If nothing matched, spread probability uniformly
    if total == 0:
        scores = {k: 1.0 / len(intents) for k in intents}
    else:
        scores = {k: v / total for k, v in raw.items()}

    top_intent = max(scores, key=lambda k: scores[k])
    return IntentResult(utterance=utterance, top_intent=top_intent, scores=scores, method="keyword")


# ---------------------------------------------------------------------------
# Model-based classifier (zero-shot NLI)
# ---------------------------------------------------------------------------

def model_classify(
    utterance: str,
    intents: List[str],
    *,
    model_name: str = "facebook/bart-large-mnli",
) -> IntentResult:
    """
    Classify intent using a zero-shot NLI pipeline.

    Each candidate intent label is converted to a natural-language hypothesis
    ("The user wants to <intent>") and scored by the NLI model.  No
    task-specific fine-tuning is required.

    Args:
        utterance:  The raw user utterance to classify.
        intents:    Candidate intent labels (e.g. ["book_flight", "play_music"]).
        model_name: Any NLI model compatible with the zero-shot pipeline.

    Returns:
        An IntentResult with normalised probability scores.
    """
    try:
        from transformers import pipeline  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "transformers is not installed. Run: pip install transformers torch"
        ) from exc

    # Convert snake_case labels to readable hypotheses
    readable = [label.replace("_", " ") for label in intents]

    classifier = pipeline("zero-shot-classification", model=model_name)
    output = classifier(utterance, candidate_labels=readable, hypothesis_template="The user wants to {}.")

    # Map back to original label names
    label_map = {r: o for r, o in zip(readable, intents)}
    scores = {label_map[lbl]: score for lbl, score in zip(output["labels"], output["scores"])}
    top_intent = label_map[output["labels"][0]]

    return IntentResult(utterance=utterance, top_intent=top_intent, scores=scores, method="model")


# ---------------------------------------------------------------------------
# Convenience wrapper
# ---------------------------------------------------------------------------

def detect_intent(
    utterance: str,
    intents: Optional[List[str]] = None,
    *,
    use_model: bool = True,
    model_name: str = "facebook/bart-large-mnli",
) -> IntentResult:
    """
    Detect the intent of a user utterance.

    Tries the model-based approach when `use_model=True`; falls back to the
    keyword approach if the model cannot be loaded or no GPU is available and
    you prefer a lightweight alternative.

    Args:
        utterance:  The text to classify.
        intents:    Candidate intent labels.  Defaults to a standard set.
        use_model:  Whether to attempt model inference.
        model_name: Pre-trained NLI model identifier from the Hub.

    Returns:
        An IntentResult instance.
    """
    if intents is None:
        intents = list(KEYWORD_MAP.keys())

    if use_model:
        try:
            return model_classify(utterance, intents, model_name=model_name)
        except Exception as exc:
            print(f"[warn] Model inference failed ({exc}); falling back to keyword matching.")

    return keyword_classify(utterance, intents)


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

DEMO_UTTERANCES: List[str] = [
    "Can you book me a flight to Istanbul next Friday?",
    "What is the weather like in Ankara today?",
    "Play some jazz music while I work.",
    "Remind me to call the dentist at 3 pm.",
    "How do I get to the nearest hospital?",
    "Look up the opening hours of the library.",
    "I need a ticket to Berlin for two adults.",
    "Will it rain tomorrow morning?",
]


def main() -> None:
    """Run intent detection on a set of example utterances."""
    print("=" * 60)
    print("Intent Detection Demo")
    print("=" * 60)
    print()

    # Attempt model-based classification; fall back gracefully.
    for utterance in DEMO_UTTERANCES:
        result = detect_intent(utterance, use_model=True)
        print(result)

    # Show standalone keyword classifier output for comparison
    print("-" * 60)
    print("Keyword-only classifier (no model required):")
    print("-" * 60)
    for utterance in DEMO_UTTERANCES[:3]:
        result = keyword_classify(utterance, list(KEYWORD_MAP.keys()))
        print(result)


if __name__ == "__main__":
    main()
