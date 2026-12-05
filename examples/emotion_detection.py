"""
Emotion Detection from Text
============================
This module demonstrates fine-grained emotion detection from text using the
Hugging Face `transformers` library. Unlike binary or ternary sentiment
analysis, emotion detection classifies text into distinct emotional categories
such as joy, sadness, anger, fear, surprise, and disgust.

The example uses a pre-trained pipeline with the
`j-hartmann/emotion-english-distilroberta-base` model, which outputs a
probability score for each of seven Ekman-inspired emotion classes.

Requirements:
    pip install transformers torch
"""

from transformers import pipeline


def load_emotion_detector(model_name: str = "j-hartmann/emotion-english-distilroberta-base"):
    """
    Load a text-classification pipeline configured for emotion detection.

    Args:
        model_name: The Hugging Face model identifier to use.

    Returns:
        A transformers pipeline object ready for inference.
    """
    return pipeline(
        task="text-classification",
        model=model_name,
        top_k=None,          # return scores for all emotion labels
        truncation=True,
        max_length=512,
    )


def detect_emotions(detector, texts: list[str]) -> list[dict]:
    """
    Run emotion detection over a list of input strings.

    Each result is a dictionary with:
        - text   : the original input sentence
        - emotions: a list of {label, score} pairs sorted by score descending
        - dominant: the emotion with the highest probability

    Args:
        detector: The transformers pipeline returned by :func:`load_emotion_detector`.
        texts: One or more strings to analyse.

    Returns:
        A list of result dictionaries, one per input string.
    """
    raw_outputs = detector(texts)
    results = []
    for text, preds in zip(texts, raw_outputs):
        # preds is a list of dicts: [{"label": ..., "score": ...}, ...]
        sorted_preds = sorted(preds, key=lambda x: x["score"], reverse=True)
        results.append(
            {
                "text": text,
                "emotions": sorted_preds,
                "dominant": sorted_preds[0]["label"],
            }
        )
    return results


def format_results(results: list[dict]) -> str:
    """
    Render detection results as a human-readable string.

    Args:
        results: Output from :func:`detect_emotions`.

    Returns:
        A formatted multi-line string.
    """
    lines = []
    for item in results:
        lines.append(f"\nText     : {item['text']}")
        lines.append(f"Dominant : {item['dominant'].upper()}")
        lines.append("Scores   :")
        for entry in item["emotions"]:
            bar = "#" * int(entry["score"] * 20)
            lines.append(f"  {entry['label']:<10} {entry['score']:.4f}  {bar}")
    return "\n".join(lines)


def main():
    sample_sentences = [
        "I just got the job offer — this is the best day of my life!",
        "I can't believe he said that; I'm absolutely furious right now.",
        "She passed away last night. I still can't process it.",
        "There was a loud bang outside and I froze, heart pounding.",
        "Wait, you're moving to another country? I had no idea!",
        "The meeting was fine, nothing special happened.",
    ]

    print("Loading emotion detection model...")
    detector = load_emotion_detector()
    print("Model loaded.\n")

    results = detect_emotions(detector, sample_sentences)
    print(format_results(results))

    # --- Demonstrate single-sentence use ---
    print("\n--- Single sentence demo ---")
    custom = "I feel so proud watching my daughter walk across that stage."
    single_result = detect_emotions(detector, [custom])
    print(format_results(single_result))


if __name__ == "__main__":
    main()
