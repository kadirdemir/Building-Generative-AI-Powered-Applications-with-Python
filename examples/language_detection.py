"""
Language Detection using Transformers

This module demonstrates how to identify the language of a given text
using a pre-trained classification model from Hugging Face. It covers:
- Loading a multilingual text classification pipeline
- Detecting language with confidence scores
- Handling multiple input texts in batch
- Displaying results in a readable format

Model used: papluca/xlm-roberta-base-language-detection
Supports 20 languages including English, German, French, Spanish,
Italian, Portuguese, Dutch, Polish, Russian, Arabic, Chinese, and more.
"""

from transformers import pipeline


def build_detector() -> pipeline:
    """
    Load and return the language detection pipeline.

    Returns:
        pipeline: A text classification pipeline configured for
                  language detection.
    """
    return pipeline(
        "text-classification",
        model="papluca/xlm-roberta-base-language-detection",
        top_k=3,          # return top-3 candidate languages
    )


def detect_language(detector: pipeline, text: str) -> list[dict]:
    """
    Predict the language of the given text.

    Args:
        detector: The pre-loaded classification pipeline.
        text: The input string whose language is to be detected.

    Returns:
        A list of dicts with keys 'label' (ISO 639-1 code) and
        'score' (confidence between 0 and 1), sorted by confidence.
    """
    results = detector(text)
    # pipeline returns a nested list when top_k > 1
    if isinstance(results[0], list):
        return results[0]
    return results


def print_predictions(text: str, predictions: list[dict]) -> None:
    """
    Display detection results in a formatted table.

    Args:
        text:        The original input text.
        predictions: Sorted list of language-score pairs.
    """
    print(f"\nInput : {text!r}")
    print(f"{'Rank':<6}{'Language':^12}{'Confidence':>12}")
    print("-" * 32)
    for rank, pred in enumerate(predictions, start=1):
        label = pred["label"]
        score = pred["score"]
        print(f"{rank:<6}{label:^12}{score:>11.2%}")


def batch_detect(detector: pipeline, texts: list[str]) -> None:
    """
    Run language detection on a list of texts and print each result.

    Args:
        detector: The pre-loaded classification pipeline.
        texts:    Texts to analyse.
    """
    for text in texts:
        preds = detect_language(detector, text)
        print_predictions(text, preds)


def main() -> None:
    """
    Entry point: load the detector and run on a diverse set of samples.
    """
    print("Loading language detection model …")
    detector = build_detector()
    print("Model ready.\n")

    sample_texts = [
        # English
        "The quick brown fox jumps over the lazy dog.",
        # German
        "Die Sonne scheint hell und der Himmel ist blau.",
        # French
        "Le chat dort sur le canapé tout l'après-midi.",
        # Spanish
        "El conocimiento es poder y la educación es la llave.",
        # Turkish
        "Bugün hava çok güzel, dışarı çıkmak için ideal bir gün.",
        # Arabic (Latin script approximation for demonstration)
        "مرحبا بكم في عالم معالجة اللغة الطبيعية.",
        # Italian
        "La pizza napoletana è famosa in tutto il mondo.",
        # Mixed / ambiguous short text
        "OK",
    ]

    batch_detect(detector, sample_texts)

    # Interactive loop
    print("\n--- Interactive mode (type 'quit' to exit) ---")
    while True:
        user_input = input("\nEnter text: ").strip()
        if user_input.lower() in {"quit", "exit", "q"}:
            print("Goodbye!")
            break
        if not user_input:
            continue
        preds = detect_language(detector, user_input)
        print_predictions(user_input, preds)


if __name__ == "__main__":
    main()
