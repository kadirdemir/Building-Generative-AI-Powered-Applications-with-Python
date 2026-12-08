"""
Dependency Parsing with spaCy

This module demonstrates syntactic dependency parsing: analysing the grammatical
structure of sentences by identifying directed relationships between words (tokens).
Each token is assigned a dependency label describing its role relative to its head,
forming a tree rooted at the main verb (ROOT).

Key concepts:
  - Universal Dependency (UD) labels (nsubj, dobj, amod, prep, …)
  - Head–dependent relationships and dependency trees
  - Noun chunk extraction derived from parse structure
  - Visualising parse trees as ASCII representations
  - Passive voice and subject detection heuristics
"""

import spacy
from spacy import displacy
from collections import defaultdict


def load_model(model_name: str = "en_core_web_sm") -> spacy.language.Language:
    """
    Load a spaCy pipeline that includes a dependency parser.

    Args:
        model_name: spaCy model identifier. Must include the 'parser' component.

    Returns:
        A loaded spaCy Language object.
    """
    try:
        nlp = spacy.load(model_name)
    except OSError:
        import subprocess, sys
        subprocess.run(
            [sys.executable, "-m", "spacy", "download", model_name], check=True
        )
        nlp = spacy.load(model_name)
    return nlp


def parse_sentence(nlp: spacy.language.Language, text: str):
    """
    Run the spaCy pipeline on a sentence and return the Doc object.

    Args:
        nlp: Loaded spaCy Language object.
        text: Input sentence string.

    Returns:
        spacy.tokens.Doc with dependency annotations.
    """
    return nlp(text)


def extract_dependencies(doc) -> list[dict]:
    """
    Extract token-level dependency information from a parsed Doc.

    Args:
        doc: spaCy Doc with dependency annotations.

    Returns:
        A list of dicts with keys: token, pos, dep, head, children.
    """
    records = []
    for token in doc:
        records.append(
            {
                "token": token.text,
                "lemma": token.lemma_,
                "pos": token.pos_,
                "dep": token.dep_,
                "head": token.head.text,
                "head_pos": token.head.pos_,
                "children": [c.text for c in token.children],
            }
        )
    return records


def find_root(doc) -> str:
    """Return the ROOT token (main verb) of the sentence."""
    for token in doc:
        if token.dep_ == "ROOT":
            return token.text
    return ""


def extract_noun_chunks(doc) -> list[str]:
    """
    Return base noun phrases identified from the dependency structure.

    Args:
        doc: Parsed spaCy Doc.

    Returns:
        List of noun chunk strings.
    """
    return [chunk.text for chunk in doc.noun_chunks]


def group_by_dep_label(doc) -> dict[str, list[str]]:
    """
    Group tokens by their dependency label for a quick overview.

    Args:
        doc: Parsed spaCy Doc.

    Returns:
        Dict mapping dependency label → list of token texts.
    """
    groups: dict[str, list[str]] = defaultdict(list)
    for token in doc:
        groups[token.dep_].append(token.text)
    return dict(groups)


def is_passive(doc) -> bool:
    """
    Heuristic check for passive voice: looks for an 'auxpass' or 'nsubjpass' dep.

    Args:
        doc: Parsed spaCy Doc.

    Returns:
        True if the sentence appears to be in passive voice.
    """
    passive_labels = {"auxpass", "nsubjpass"}
    return any(token.dep_ in passive_labels for token in doc)


def ascii_tree(doc) -> str:
    """
    Render a simple ASCII dependency tree showing each token's head.

    Args:
        doc: Parsed spaCy Doc.

    Returns:
        Multi-line string representation of the dependency structure.
    """
    lines = ["Token          Dep       Head"]
    lines.append("-" * 40)
    for token in doc:
        lines.append(
            f"{token.text:<15} {token.dep_:<10} {token.head.text}"
        )
    return "\n".join(lines)


def main():
    print("=== Dependency Parsing ===\n")

    sentences = [
        "The quick brown fox jumps over the lazy dog.",
        "Scientists at the university discovered a new species of deep-sea fish.",
        "The ancient manuscript was carefully restored by a team of conservators.",
        "She promised him that she would return the borrowed books before Friday.",
        "High-altitude winds carry dust particles from the Sahara to the Amazon.",
    ]

    print("Loading spaCy model …")
    nlp = load_model()

    for sentence in sentences:
        print(f"\nSentence: {sentence}")
        print("-" * 60)
        doc = parse_sentence(nlp, sentence)

        # Dependency table
        print(ascii_tree(doc))

        # Summary information
        root = find_root(doc)
        chunks = extract_noun_chunks(doc)
        passive = is_passive(doc)
        by_label = group_by_dep_label(doc)

        print(f"\nRoot verb   : {root}")
        print(f"Passive     : {passive}")
        print(f"Noun chunks : {chunks}")

        # Highlight subjects and objects if present
        subjects = by_label.get("nsubj", []) + by_label.get("nsubjpass", [])
        objects = by_label.get("dobj", []) + by_label.get("obj", [])
        if subjects:
            print(f"Subject(s)  : {subjects}")
        if objects:
            print(f"Object(s)   : {objects}")

    # --- Detailed token view for a single sentence ---
    print("\n" + "=" * 60)
    print("Detailed token breakdown:")
    sample = "The engineer designed a robust bridge across the river."
    print(f"Sentence: {sample}\n")
    doc = parse_sentence(nlp, sample)
    records = extract_dependencies(doc)
    for r in records:
        children_str = ", ".join(r["children"]) if r["children"] else "—"
        print(
            f"  {r['token']!r:15} pos={r['pos']:<6} dep={r['dep']:<10} "
            f"head={r['head']!r:<12} children=[{children_str}]"
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
