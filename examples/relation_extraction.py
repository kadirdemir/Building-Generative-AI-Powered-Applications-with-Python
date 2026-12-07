"""
Relation Extraction Example
============================
Demonstrates how to identify and extract semantic relationships between
named entities in text using token classification and rule-based patterns.

Relation extraction is the task of detecting and classifying semantic
relationships between entities (e.g., WORKS_AT, BORN_IN, PART_OF).

Dependencies:
    pip install transformers torch spacy
    python -m spacy download en_core_web_sm
"""

from transformers import pipeline, AutoTokenizer, AutoModelForTokenClassification
import re
from typing import Optional


def extract_entities(text: str, ner_pipeline) -> list[dict]:
    """
    Extract named entities from text using a NER pipeline.

    Args:
        text: Input text to process.
        ner_pipeline: Hugging Face NER pipeline.

    Returns:
        List of entity dicts with 'word', 'label', 'start', 'end'.
    """
    raw_entities = ner_pipeline(text)
    merged = []
    for ent in raw_entities:
        # Merge subword tokens (B- / I- scheme)
        if merged and ent["entity"].startswith("I-") and merged[-1]["end"] == ent["start"]:
            merged[-1]["word"] += ent["word"].lstrip("##")
            merged[-1]["end"] = ent["end"]
        else:
            merged.append({
                "word": ent["word"].lstrip("##"),
                "label": ent["entity"].replace("B-", "").replace("I-", ""),
                "start": ent["start"],
                "end": ent["end"],
            })
    return merged


def find_relations_rule_based(text: str, entities: list[dict]) -> list[dict]:
    """
    Apply rule-based patterns to infer relations between entity pairs.

    Patterns covered:
        - WORKS_AT  : "<PER> works at / joined / is employed at <ORG>"
        - BORN_IN   : "<PER> was born in / born in <LOC>"
        - LOCATED_IN: "<ORG> is located in / headquartered in <LOC>"
        - FOUNDED_BY: "<ORG> was founded by <PER>"

    Args:
        text: Original sentence.
        entities: List of extracted entities.

    Returns:
        List of relation dicts with 'subject', 'relation', 'object'.
    """
    relations = []
    lower = text.lower()

    persons = [e for e in entities if e["label"] in ("PER", "PERSON")]
    orgs    = [e for e in entities if e["label"] in ("ORG", "ORGANIZATION")]
    locs    = [e for e in entities if e["label"] in ("LOC", "GPE", "LOCATION")]

    # WORKS_AT
    work_patterns = [r"works? at", r"joined", r"is employed (at|by)", r"works? for"]
    for pat in work_patterns:
        for per in persons:
            for org in orgs:
                snippet_start = min(per["start"], org["start"])
                snippet_end   = max(per["end"],   org["end"])
                snippet = lower[snippet_start:snippet_end]
                if re.search(pat, snippet):
                    relations.append({
                        "subject":  per["word"],
                        "relation": "WORKS_AT",
                        "object":   org["word"],
                    })

    # BORN_IN
    born_patterns = [r"was born in", r"born in"]
    for pat in born_patterns:
        for per in persons:
            for loc in locs:
                snippet_start = min(per["start"], loc["start"])
                snippet_end   = max(per["end"],   loc["end"])
                snippet = lower[snippet_start:snippet_end]
                if re.search(pat, snippet):
                    relations.append({
                        "subject":  per["word"],
                        "relation": "BORN_IN",
                        "object":   loc["word"],
                    })

    # LOCATED_IN
    loc_patterns = [r"is located in", r"headquartered in", r"based in"]
    for pat in loc_patterns:
        for org in orgs:
            for loc in locs:
                snippet_start = min(org["start"], loc["start"])
                snippet_end   = max(org["end"],   loc["end"])
                snippet = lower[snippet_start:snippet_end]
                if re.search(pat, snippet):
                    relations.append({
                        "subject":  org["word"],
                        "relation": "LOCATED_IN",
                        "object":   loc["word"],
                    })

    # FOUNDED_BY
    found_patterns = [r"was founded by", r"founded by"]
    for pat in found_patterns:
        for org in orgs:
            for per in persons:
                snippet_start = min(org["start"], per["start"])
                snippet_end   = max(org["end"],   per["end"])
                snippet = lower[snippet_start:snippet_end]
                if re.search(pat, snippet):
                    relations.append({
                        "subject":  org["word"],
                        "relation": "FOUNDED_BY",
                        "object":   per["word"],
                    })

    return relations


def process_sentences(sentences: list[str], ner_pipeline) -> None:
    """
    Run entity extraction and relation detection on a list of sentences.

    Args:
        sentences: Input sentences to analyse.
        ner_pipeline: Initialised NER pipeline.
    """
    for idx, sentence in enumerate(sentences, 1):
        print(f"\n[{idx}] Sentence: {sentence}")
        entities  = extract_entities(sentence, ner_pipeline)
        relations = find_relations_rule_based(sentence, entities)

        print("  Entities:")
        for ent in entities:
            print(f"    - {ent['word']!r:30s}  [{ent['label']}]")

        if relations:
            print("  Relations:")
            for rel in relations:
                print(f"    {rel['subject']!r}  --[{rel['relation']}]-->  {rel['object']!r}")
        else:
            print("  Relations: none detected by rule patterns")


def main() -> None:
    """Entry point: load NER model and run relation extraction on sample sentences."""
    print("Loading NER model …")
    model_name = "dslim/bert-base-NER"
    tokenizer  = AutoTokenizer.from_pretrained(model_name)
    model      = AutoModelForTokenClassification.from_pretrained(model_name)
    ner        = pipeline("ner", model=model, tokenizer=tokenizer)

    sample_sentences = [
        "Marie Curie was born in Warsaw and later joined the University of Paris.",
        "Elon Musk founded SpaceX, which is headquartered in Hawthorne.",
        "Tim Cook works at Apple, which is based in Cupertino.",
        "Ada Lovelace was born in London and collaborated with Charles Babbage.",
        "Microsoft was founded by Bill Gates and is located in Redmond.",
    ]

    process_sentences(sample_sentences, ner)
    print("\nRelation extraction complete.")


if __name__ == "__main__":
    main()
