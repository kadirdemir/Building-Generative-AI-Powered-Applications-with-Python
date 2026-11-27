"""
Grammar Correction using Sequence-to-Sequence Models

This module demonstrates automatic grammar correction using the Hugging Face
transformers library with a T5-based model fine-tuned for grammatical error
correction. Given an input sentence that may contain grammatical mistakes,
the model predicts a corrected version.

Dependencies:
    pip install transformers torch sentencepiece

Typical use cases:
    - Writing assistants and document editors
    - Educational tools for language learners
    - Preprocessing user-generated text before downstream processing
"""

from transformers import T5ForConditionalGeneration, T5Tokenizer


def load_model(model_name: str = "vennify/t5-base-grammar-correction"):
    """Load the tokenizer and model for grammar correction.

    Args:
        model_name: Hugging Face model identifier.

    Returns:
        Tuple of (tokenizer, model).
    """
    tokenizer = T5Tokenizer.from_pretrained(model_name)
    model = T5ForConditionalGeneration.from_pretrained(model_name)
    model.eval()
    return tokenizer, model


def correct_grammar(
    text: str,
    tokenizer: T5Tokenizer,
    model: T5ForConditionalGeneration,
    prefix: str = "grammar: ",
    max_length: int = 128,
    num_beams: int = 5,
) -> str:
    """Correct grammatical errors in the given text.

    The model is prompted with a task-specific prefix and uses beam search
    to find the most likely corrected sentence.

    Args:
        text: Input text that may contain grammatical errors.
        tokenizer: Tokenizer compatible with the model.
        model: Sequence-to-sequence model for correction.
        prefix: Task prefix prepended to each input (model-specific).
        max_length: Maximum token length for the output sequence.
        num_beams: Beam width for beam search decoding.

    Returns:
        Corrected text string.
    """
    input_text = prefix + text
    input_ids = tokenizer(
        input_text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    ).input_ids

    output_ids = model.generate(
        input_ids,
        max_length=max_length,
        num_beams=num_beams,
        early_stopping=True,
    )

    corrected = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return corrected


def batch_correct(
    sentences: list[str],
    tokenizer: T5Tokenizer,
    model: T5ForConditionalGeneration,
) -> list[dict]:
    """Run grammar correction on a list of sentences.

    Args:
        sentences: List of potentially erroneous input sentences.
        tokenizer: Tokenizer compatible with the model.
        model: Sequence-to-sequence correction model.

    Returns:
        List of dicts with 'original' and 'corrected' keys.
    """
    results = []
    for sentence in sentences:
        corrected = correct_grammar(sentence, tokenizer, model)
        results.append({"original": sentence, "corrected": corrected})
    return results


def display_results(results: list[dict]) -> None:
    """Pretty-print correction results to stdout.

    Args:
        results: List of dicts returned by batch_correct.
    """
    separator = "-" * 60
    for i, item in enumerate(results, start=1):
        print(f"\nExample {i}:")
        print(f"  Original : {item['original']}")
        print(f"  Corrected: {item['corrected']}")
        print(separator)


def main():
    """Entry point: load model, correct sample sentences, display results."""
    sample_sentences = [
        "She don't like the movie what we watched yesterday.",
        "He goed to the market and buyed some apples.",
        "They was very happy when they heared the news.",
        "I have catched the ball before it falled on the ground.",
        "The team are playing good and they scores many goal.",
        "Me and my friend goes to school everyday by bus.",
    ]

    print("Grammar Correction Demo")
    print("=" * 60)
    print(f"Loading model...")

    tokenizer, model = load_model()

    print("Model loaded. Running corrections...\n")
    print("=" * 60)

    results = batch_correct(sample_sentences, tokenizer, model)
    display_results(results)

    print("\nDone.")


if __name__ == "__main__":
    main()
