"""
Token Classification: Part-of-Speech Tagging and Sequence Labeling

This module demonstrates token-level classification tasks using the
transformers pipeline. Each token in a sentence receives a label such as
noun, verb, adjective, etc. (POS tagging), or a structural role in an
information-extraction schema.

Typical use cases:
- Part-of-speech (POS) tagging for grammar analysis
- Syntactic chunking (noun-phrase, verb-phrase detection)
- Custom sequence-labeling tasks built on pretrained encoders

Dependencies:
    pip install transformers torch
"""

from transformers import pipeline


def get_pos_pipeline():
    """Load a token-classification pipeline for POS tagging."""
    # vblagoje/bert-english-uncased-finetuned-pos is a compact BERT model
    # fine-tuned on Universal Dependencies POS labels.
    return pipeline(
        "token-classification",
        model="vblagoje/bert-english-uncased-finetuned-pos",
        aggregation_strategy="simple",
    )


def tag_tokens(tagger, text: str) -> list[dict]:
    """
    Run token classification on *text* and return a list of labelled spans.

    Each item in the returned list contains:
        - word  : the surface form
        - entity_group : the POS label (e.g. NOUN, VERB, ADJ)
        - score : confidence in [0, 1]
        - start / end : character offsets in the original string

    Args:
        tagger: HuggingFace token-classification pipeline.
        text:   Input sentence or paragraph.

    Returns:
        List of dicts, one per labelled span.
    """
    return tagger(text)


def summarise_pos(tagged: list[dict]) -> dict[str, list[str]]:
    """
    Group tagged words by their POS label.

    Args:
        tagged: Output of :func:`tag_tokens`.

    Returns:
        Mapping from POS label to list of words bearing that label.
    """
    groups: dict[str, list[str]] = {}
    for span in tagged:
        label = span["entity_group"]
        word = span["word"]
        groups.setdefault(label, []).append(word)
    return groups


def print_tagged_sentence(text: str, tagged: list[dict]) -> None:
    """Print each token with its POS label and confidence score."""
    print(f"\nInput: {text!r}")
    print(f"{'Token':<20} {'POS':<8} {'Score':>6}")
    print("-" * 36)
    for span in tagged:
        print(
            f"{span['word']:<20} {span['entity_group']:<8} {span['score']:>6.3f}"
        )


def main():
    print("Token Classification — Part-of-Speech Tagging")
    print("=" * 50)

    tagger = get_pos_pipeline()

    sentences = [
        "The quick brown fox jumps over the lazy dog.",
        "Neural networks learn representations from raw data.",
        "She carefully opened the ancient wooden box.",
        "Running fast requires strong leg muscles and good technique.",
    ]

    for sentence in sentences:
        tagged = tag_tokens(tagger, sentence)
        print_tagged_sentence(sentence, tagged)

        groups = summarise_pos(tagged)
        print("\nPOS summary:")
        for label, words in sorted(groups.items()):
            print(f"  {label}: {', '.join(words)}")
        print()

    # Demonstrate batch processing
    print("Batch processing example")
    print("-" * 36)
    batch = [
        "Water boils at one hundred degrees Celsius.",
        "The committee approved the new budget proposal yesterday.",
    ]
    for text in batch:
        result = tag_tokens(tagger, text)
        noun_tokens = [s["word"] for s in result if s["entity_group"] == "NOUN"]
        verb_tokens = [s["word"] for s in result if s["entity_group"] == "VERB"]
        print(f"Text : {text}")
        print(f"Nouns: {noun_tokens}")
        print(f"Verbs: {verb_tokens}")
        print()


if __name__ == "__main__":
    main()
