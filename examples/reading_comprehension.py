"""
Reading Comprehension with Extractive Question Answering

This module demonstrates extractive reading comprehension: given a passage of text
and a question, the model identifies and extracts the answer span directly from
the passage. It uses a fine-tuned transformer model from the Hugging Face Hub.

Key concepts:
  - Extractive vs. abstractive answering
  - Start/end token logits for span extraction
  - Confidence scoring via softmax over logits
  - Handling multi-sentence passages
"""

from transformers import pipeline, AutoTokenizer, AutoModelForQuestionAnswering
import torch


def load_qa_pipeline(model_name: str = "deepset/roberta-base-squad2"):
    """
    Load a question-answering pipeline for extractive reading comprehension.

    Args:
        model_name: Hugging Face model identifier fine-tuned on SQuAD-style data.

    Returns:
        A Hugging Face QA pipeline instance.
    """
    qa_pipeline = pipeline(
        "question-answering",
        model=model_name,
        tokenizer=model_name,
    )
    return qa_pipeline


def answer_question(
    qa_pipeline,
    context: str,
    question: str,
    top_k: int = 3,
) -> list[dict]:
    """
    Extract the top-k answer spans from a context passage for a given question.

    Args:
        qa_pipeline: Loaded QA pipeline.
        context: The reference passage from which answers are extracted.
        question: The question to answer using information in the context.
        top_k: Number of candidate answer spans to return.

    Returns:
        A list of dicts with keys 'answer', 'score', 'start', and 'end'.
    """
    results = qa_pipeline(
        question=question,
        context=context,
        top_k=top_k,
    )
    # Normalise to list in case top_k=1 returns a single dict
    if isinstance(results, dict):
        results = [results]
    return results


def batch_answer(
    qa_pipeline,
    context: str,
    questions: list[str],
) -> list[dict]:
    """
    Answer multiple questions over the same context passage.

    Args:
        qa_pipeline: Loaded QA pipeline.
        context: Shared reference passage.
        questions: List of questions to answer.

    Returns:
        A list of best-answer dicts, one per question.
    """
    answers = []
    for q in questions:
        top = answer_question(qa_pipeline, context, q, top_k=1)
        answers.append({"question": q, **top[0]})
    return answers


def evaluate_confidence(score: float) -> str:
    """
    Map a model confidence score to a human-readable label.

    Args:
        score: Softmax confidence returned by the QA model (0–1).

    Returns:
        One of 'High', 'Medium', or 'Low'.
    """
    if score >= 0.70:
        return "High"
    if score >= 0.40:
        return "Medium"
    return "Low"


def main():
    print("=== Extractive Reading Comprehension ===\n")

    # --- Single passage, multiple questions ---
    passage = (
        "The Amazon rainforest, also known as Amazonia, is a moist broadleaf tropical "
        "rainforest in the Amazon biome that covers most of the Amazon basin of South America. "
        "This basin encompasses 7,000,000 km² (2,700,000 sq mi), of which "
        "5,500,000 km² (2,100,000 sq mi) are covered by the rainforest. "
        "The majority of the forest is contained within Brazil, with 60% of the "
        "rainforest, followed by Peru with 13%, Colombia with 10%, and with minor amounts "
        "in Bolivia, Ecuador, French Guiana, Guyana, Suriname, and Venezuela. "
        "The Amazon represents over half of the planet's remaining rainforests and comprises "
        "the largest and most biodiverse tract of tropical rainforest in the world."
    )

    questions = [
        "How large is the Amazon basin?",
        "Which country contains the most Amazon rainforest?",
        "What percentage of the rainforest is in Colombia?",
        "What is another name for the Amazon rainforest?",
    ]

    print("Loading question-answering model …")
    qa = load_qa_pipeline()

    print(f"\nPassage:\n{passage}\n")
    print("-" * 60)

    results = batch_answer(qa, passage, questions)
    for item in results:
        confidence = evaluate_confidence(item["score"])
        print(f"Q: {item['question']}")
        print(f"A: {item['answer']}")
        print(f"   Score: {item['score']:.4f}  Confidence: {confidence}")
        print(f"   Span : characters [{item['start']}–{item['end']}]")
        print()

    # --- Top-k candidates for a single question ---
    print("-" * 60)
    print("Top-3 candidate spans for an ambiguous question:\n")
    ambiguous_q = "Where is the Amazon located?"
    candidates = answer_question(qa, passage, ambiguous_q, top_k=3)
    print(f"Q: {ambiguous_q}")
    for rank, c in enumerate(candidates, start=1):
        print(f"  Rank {rank}: '{c['answer']}'  (score={c['score']:.4f})")

    print("\nDone.")


if __name__ == "__main__":
    main()
