"""
Part-of-Speech Tagging Example
==============================
Assigns a grammatical category (noun, verb, adjective, ...) to every word
in a sentence using a pretrained token-classification model.

The model predicts Universal POS tags at the sub-word level. Because a
single word may be split into several word pieces, this example merges the
pieces back into whole words and reports one tag per word, together with a
simple tag-frequency summary for the whole input.

Dependencies:
    pip install transformers torch
"""

from collections import Counter
from dataclasses import dataclass

from transformers import pipeline

MODEL_NAME = "vblagoje/bert-english-uncased-finetuned-pos"

SAMPLE_SENTENCES = [
    "The quick brown fox jumps over the lazy dog.",
    "Researchers published their findings in a peer-reviewed journal last week.",
    "She quickly opened the old wooden door and walked inside.",
]


@dataclass
class TaggedWord:
    word: str
    tag: str
    score: float


def build_tagger(model_name: str = MODEL_NAME):
    """Create a token-classification pipeline that merges word pieces."""
    return pipeline(
        "token-classification",
        model=model_name,
        aggregation_strategy="simple",
    )


def tag_sentence(tagger, sentence: str) -> list[TaggedWord]:
    """Return one POS tag per word for the given sentence."""
    predictions = tagger(sentence)
    return [
        TaggedWord(word=p["word"], tag=p["entity_group"], score=float(p["score"]))
        for p in predictions
    ]


def summarize_tags(tagged: list[TaggedWord]) -> dict[str, int]:
    """Count how often each tag occurs."""
    return dict(Counter(item.tag for item in tagged).most_common())


def main() -> None:
    tagger = build_tagger()

    for sentence in SAMPLE_SENTENCES:
        tagged = tag_sentence(tagger, sentence)
        print(f"\nSentence: {sentence}")
        print(f"{'Word':<18}{'Tag':<8}{'Score':>6}")
        print("-" * 32)
        for item in tagged:
            print(f"{item.word:<18}{item.tag:<8}{item.score:>6.2f}")
        print("Tag counts:", summarize_tags(tagged))


if __name__ == "__main__":
    main()
