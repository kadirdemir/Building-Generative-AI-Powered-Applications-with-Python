"""
Table Question Answering
========================
Demonstrates how to query structured tabular data using natural language questions.
The pipeline converts a table (represented as a dictionary of lists) and a natural
language query into a predicted answer by applying a transformer-based model fine-tuned
on table-QA tasks (e.g., TAPAS or TAPEX).

Dependencies:
    pip install transformers torch pandas

Usage:
    python table_question_answering.py
"""

from __future__ import annotations

import pandas as pd
from transformers import pipeline


def build_pipeline(model_name: str = "google/tapas-base-finetuned-wtq"):
    """Return a table-question-answering pipeline backed by *model_name*."""
    return pipeline(
        task="table-question-answering",
        model=model_name,
    )


def answer_questions(
    tqa_pipeline,
    table: dict[str, list],
    questions: list[str],
) -> list[dict]:
    """
    Run each question against the table and return the raw pipeline outputs.

    Parameters
    ----------
    tqa_pipeline:
        A Hugging Face table-question-answering pipeline.
    table:
        Column-oriented dict representing the data (column → list of cell values).
        All lists must have the same length.
    questions:
        Natural-language questions to answer from the table.

    Returns
    -------
    list[dict]
        One result dict per question (keys: ``answer``, ``coordinates``,
        ``cells``, ``aggregator``).
    """
    return tqa_pipeline(table=table, query=questions)


def pretty_print(questions: list[str], results: list[dict]) -> None:
    """Display questions and their answers in a human-readable format."""
    print("\n" + "=" * 60)
    print("Table Question Answering — Results")
    print("=" * 60)
    for question, result in zip(questions, results):
        aggregator = result.get("aggregator", "NONE")
        answer = result.get("answer", "—")
        cells = result.get("cells", [])
        print(f"\nQ: {question}")
        print(f"   Aggregator : {aggregator}")
        print(f"   Answer     : {answer}")
        if cells and cells != [answer]:
            print(f"   Raw cells  : {cells}")
    print("=" * 60 + "\n")


def main() -> None:
    # ------------------------------------------------------------------ #
    # Sample dataset: quarterly sales figures for three product categories
    # ------------------------------------------------------------------ #
    table: dict[str, list] = {
        "Quarter":  ["Q1", "Q2", "Q3", "Q4"],
        "Category": ["Electronics", "Clothing", "Electronics", "Clothing"],
        "Units Sold": ["1200", "850", "1540", "920"],
        "Revenue ($)": ["240000", "42500", "308000", "46000"],
        "Returns":  ["34", "12", "41", "9"],
    }

    df = pd.DataFrame(table)
    print("\nInput table:")
    print(df.to_string(index=False))

    questions: list[str] = [
        "What is the total revenue?",
        "Which quarter had the highest units sold?",
        "How many returns were there in Q3?",
        "What is the average revenue?",
    ]

    print("\nLoading table-QA pipeline (first run downloads the model) …")
    tqa = build_pipeline()

    results = answer_questions(tqa, table, questions)
    pretty_print(questions, results)


if __name__ == "__main__":
    main()
