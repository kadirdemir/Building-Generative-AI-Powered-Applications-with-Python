"""
Fill-Mask Prediction using Masked Language Modeling.

This module demonstrates how to use a pre-trained masked language model
to predict missing (masked) tokens in a sentence. The technique relies on
bidirectional context — the model reads both the left and right sides of
the [MASK] token to make its prediction.

Typical use cases include:
  - Spelling and grammar correction
  - Text augmentation (generating alternative phrasings)
  - Probing what a model has learned about language
  - Vocabulary disambiguation in ambiguous contexts
"""

from transformers import pipeline


def build_fill_mask_pipeline(model_name: str = "bert-base-uncased") -> pipeline:
    """
    Create and return a fill-mask pipeline backed by the specified model.

    Args:
        model_name: Hugging Face model identifier. The model must have been
                    pre-trained with a masked language modeling objective.

    Returns:
        A callable pipeline that accepts text strings containing [MASK].
    """
    return pipeline("fill-mask", model=model_name)


def predict_masked_tokens(
    fill_mask: pipeline,
    text: str,
    top_k: int = 5,
) -> list[dict]:
    """
    Return the top-k predictions for the [MASK] token in *text*.

    Args:
        fill_mask: A fill-mask pipeline instance.
        text:      Input sentence containing exactly one [MASK] token.
        top_k:     Number of candidate predictions to return.

    Returns:
        A list of dicts, each with keys 'token_str', 'score', and 'sequence'.
    """
    results = fill_mask(text, top_k=top_k)
    return results


def display_predictions(text: str, predictions: list[dict]) -> None:
    """
    Print the predictions in a human-readable table.

    Args:
        text:        The original masked sentence.
        predictions: Output from :func:`predict_masked_tokens`.
    """
    print(f"\nInput : {text}")
    print("-" * 60)
    print(f"{'Rank':<6}{'Token':<20}{'Score':>8}  Filled sentence")
    print("-" * 60)
    for rank, pred in enumerate(predictions, start=1):
        token = pred["token_str"].strip()
        score = pred["score"]
        sequence = pred["sequence"]
        print(f"{rank:<6}{token:<20}{score:>8.4f}  {sequence}")


def run_examples(fill_mask: pipeline) -> None:
    """
    Run several illustrative fill-mask examples.

    Args:
        fill_mask: A fill-mask pipeline instance.
    """
    examples = [
        "The capital of France is [MASK].",
        "She put on her [MASK] before going outside in the rain.",
        "Water boils at 100 degrees [MASK] at sea level.",
        "The [MASK] is the powerhouse of the cell.",
        "He opened the [MASK] and started reading the first chapter.",
    ]

    for sentence in examples:
        predictions = predict_masked_tokens(fill_mask, sentence, top_k=5)
        display_predictions(sentence, predictions)
        print()


def main() -> None:
    """Entry point: load the model and run all examples."""
    print("Loading fill-mask model (bert-base-uncased)…")
    fill_mask = build_fill_mask_pipeline("bert-base-uncased")
    print("Model ready.\n")

    run_examples(fill_mask)

    # Interactive mode: let the user try their own sentence
    print("=" * 60)
    print("Interactive mode — type a sentence with [MASK] (or 'q' to quit):")
    while True:
        user_input = input("\n> ").strip()
        if user_input.lower() in {"q", "quit", "exit"}:
            break
        if "[MASK]" not in user_input:
            print("  Hint: include [MASK] in your sentence to mark the gap.")
            continue
        predictions = predict_masked_tokens(fill_mask, user_input, top_k=5)
        display_predictions(user_input, predictions)


if __name__ == "__main__":
    main()
