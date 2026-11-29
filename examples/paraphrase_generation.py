"""
Paraphrase Generation using Sequence-to-Sequence Models

This module demonstrates how to generate alternative phrasings of input text
using a pre-trained sequence-to-sequence transformer model. Paraphrase
generation rewrites a sentence while preserving its original meaning, which
is useful for data augmentation, style normalization, and question expansion
in search applications.

The example uses the Hugging Face `transformers` library with a T5-based
model fine-tuned for paraphrase generation tasks.
"""

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch


def load_model(model_name: str = "Vamsi/T5_Paraphrase_Paws"):
    """Load the tokenizer and model for paraphrase generation.

    Args:
        model_name: Hugging Face model identifier.

    Returns:
        Tuple of (tokenizer, model).
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    model.eval()
    return tokenizer, model


def generate_paraphrases(
    text: str,
    tokenizer,
    model,
    num_return_sequences: int = 3,
    num_beams: int = 10,
    max_length: int = 128,
) -> list[str]:
    """Generate paraphrases for the given input text.

    Args:
        text: The source sentence to paraphrase.
        tokenizer: Pre-loaded tokenizer.
        model: Pre-loaded seq2seq model.
        num_return_sequences: How many distinct paraphrases to produce.
        num_beams: Beam width used during beam-search decoding.
        max_length: Maximum token length of generated output.

    Returns:
        A list of paraphrase strings (may include the original phrasing).
    """
    # T5 models expect a task prefix; this prefix is from the PAWS fine-tuning
    input_text = f"paraphrase: {text} </s>"

    encoding = tokenizer(
        input_text,
        return_tensors="pt",
        max_length=max_length,
        truncation=True,
        padding="max_length",
    )

    with torch.no_grad():
        output_ids = model.generate(
            input_ids=encoding["input_ids"],
            attention_mask=encoding["attention_mask"],
            max_length=max_length,
            num_beams=num_beams,
            num_return_sequences=num_return_sequences,
            no_repeat_ngram_size=2,
            early_stopping=True,
        )

    paraphrases = [
        tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        for ids in output_ids
    ]

    # Deduplicate while preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for phrase in paraphrases:
        normalised = phrase.strip().lower()
        if normalised not in seen:
            seen.add(normalised)
            unique.append(phrase.strip())

    return unique


def print_results(original: str, paraphrases: list[str]) -> None:
    """Pretty-print the original sentence and its paraphrases."""
    print(f"\nOriginal  : {original}")
    print("Paraphrases:")
    for i, phrase in enumerate(paraphrases, start=1):
        print(f"  {i}. {phrase}")


def main() -> None:
    """Run paraphrase generation on a small set of example sentences."""
    sample_sentences = [
        "The researchers published their findings in a peer-reviewed journal.",
        "She completed the assignment ahead of the deadline.",
        "The new software update fixed several critical bugs.",
        "He decided to take a different route to avoid the heavy traffic.",
    ]

    print("Loading model — this may take a moment on first run...")
    tokenizer, model = load_model()
    print("Model loaded.\n")

    for sentence in sample_sentences:
        paraphrases = generate_paraphrases(
            text=sentence,
            tokenizer=tokenizer,
            model=model,
            num_return_sequences=3,
            num_beams=10,
        )
        print_results(sentence, paraphrases)

    # Interactive mode
    print("\n--- Interactive Mode (type 'quit' to exit) ---")
    while True:
        user_input = input("\nEnter a sentence: ").strip()
        if user_input.lower() in {"quit", "exit", "q"}:
            print("Exiting.")
            break
        if not user_input:
            continue
        paraphrases = generate_paraphrases(
            text=user_input,
            tokenizer=tokenizer,
            model=model,
            num_return_sequences=4,
            num_beams=12,
        )
        print_results(user_input, paraphrases)


if __name__ == "__main__":
    main()
