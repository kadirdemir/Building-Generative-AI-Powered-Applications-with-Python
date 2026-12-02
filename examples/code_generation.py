"""
Code Generation with Transformers

This module demonstrates automatic code generation using sequence-to-sequence
models from the Hugging Face transformers library. Given a natural-language
description, the model produces a corresponding Python function.

The example uses Salesforce CodeT5+ (or a compatible code-focused checkpoint)
to convert plain-English docstrings into runnable Python snippets. The pipeline
abstraction handles tokenisation, inference, and decoding automatically.

Requirements:
    pip install transformers torch sentencepiece
"""

from transformers import pipeline


def build_code_generator(model_name: str = "Salesforce/codet5p-220m") -> pipeline:
    """Return a text-to-code generation pipeline.

    Args:
        model_name: Hugging Face hub identifier for the code model.

    Returns:
        A transformers pipeline configured for code generation.
    """
    return pipeline(
        task="text2text-generation",
        model=model_name,
        max_new_tokens=128,
    )


def generate_code(generator, prompt: str) -> str:
    """Generate a code snippet from a natural-language prompt.

    Args:
        generator: A transformers text-to-code pipeline.
        prompt: Plain-English description of the desired function.

    Returns:
        Generated source code as a string.
    """
    results = generator(prompt, num_return_sequences=1)
    return results[0]["generated_text"].strip()


def print_result(prompt: str, code: str) -> None:
    """Display a prompt-code pair in a readable format."""
    separator = "-" * 60
    print(separator)
    print(f"Prompt : {prompt}")
    print(separator)
    print("Generated code:")
    print(code)
    print()


def main() -> None:
    """Run code generation on a set of sample prompts."""
    prompts = [
        "def bubble_sort(arr): # sort a list using bubble sort",
        "def fibonacci(n): # return the nth Fibonacci number recursively",
        "def count_words(text): # count the number of words in a string",
        "def is_palindrome(s): # check whether a string is a palindrome",
    ]

    print("=== Code Generation Demo ===\n")
    print("Loading model — this may take a moment on the first run.\n")

    generator = build_code_generator()

    for prompt in prompts:
        code = generate_code(generator, prompt)
        print_result(prompt, code)

    print("Done.")


if __name__ == "__main__":
    main()
