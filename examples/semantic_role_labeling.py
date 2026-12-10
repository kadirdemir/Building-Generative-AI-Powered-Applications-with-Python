"""
Semantic Role Labeling (Dependency-Based Approximation)

This module extracts predicate-argument structures ("who did what to whom,
when, and where") from sentences. Full semantic role labeling normally relies
on a model trained on PropBank-style annotations; here we approximate the main
roles using the dependency parse produced by spaCy, which is enough to
illustrate the concept and works without extra downloads beyond the small
English pipeline.

Roles produced:
  - ARG0: agent (active subject or passive "by"-phrase)
  - ARG1: patient / theme (direct object or passive subject)
  - ARG2: recipient (dative or "to"-phrase)
  - ARGM-LOC / ARGM-TMP: location and time modifiers (from entity labels)
  - ARGM-NEG: negation

Requires:
    pip install spacy
    python -m spacy download en_core_web_sm
"""

import spacy

TIME_LABELS = {"DATE", "TIME"}
PLACE_LABELS = {"GPE", "LOC", "FAC"}


def load_model(name: str = "en_core_web_sm") -> spacy.language.Language:
    """Load the spaCy pipeline, downloading it first if it is missing."""
    try:
        return spacy.load(name)
    except OSError:
        from spacy.cli import download

        download(name)
        return spacy.load(name)


def span_text(token) -> str:
    """Return the full phrase headed by a token (its subtree)."""
    return " ".join(t.text for t in token.subtree)


def extract_frames(doc):
    """
    Build one frame per verbal predicate in the document.

    Returns:
        A list of dicts with the predicate lemma and a mapping of role -> text.
    """
    frames = []
    for token in doc:
        if token.pos_ != "VERB":
            continue

        frame = {"predicate": token.text, "lemma": token.lemma_, "roles": {}}
        roles = frame["roles"]
        passive = any(c.dep_ == "nsubjpass" for c in token.children)

        for child in token.children:
            if child.dep_ == "nsubj":
                roles["ARG0"] = span_text(child)
            elif child.dep_ == "nsubjpass":
                roles["ARG1"] = span_text(child)
            elif child.dep_ in {"dobj", "obj"} and not passive:
                roles["ARG1"] = span_text(child)
            elif child.dep_ == "dative":
                roles["ARG2"] = span_text(child)
            elif child.dep_ == "neg":
                roles["ARGM-NEG"] = child.text
            elif child.dep_ == "agent":
                # Passive "by"-phrase marks the agent
                pobj = [c for c in child.children if c.dep_ == "pobj"]
                if pobj:
                    roles["ARG0"] = span_text(pobj[0])
            elif child.dep_ == "prep":
                pobj = [c for c in child.children if c.dep_ == "pobj"]
                if not pobj:
                    continue
                obj = pobj[0]
                if child.text.lower() == "to" and "ARG2" not in roles:
                    roles["ARG2"] = span_text(obj)
                elif obj.ent_type_ in PLACE_LABELS:
                    roles["ARGM-LOC"] = span_text(child)
                elif obj.ent_type_ in TIME_LABELS:
                    roles["ARGM-TMP"] = span_text(child)

        # Bare temporal noun phrases such as "yesterday" or "last week"
        for child in token.children:
            if child.dep_ == "npadvmod" and child.ent_type_ in TIME_LABELS:
                roles.setdefault("ARGM-TMP", span_text(child))
            elif child.dep_ == "advmod" and child.lower_ in {"yesterday", "today", "tomorrow"}:
                roles.setdefault("ARGM-TMP", child.text)

        if roles:
            frames.append(frame)
    return frames


def main():
    nlp = load_model()
    sentences = [
        "Maria gave the report to her manager in Berlin on Monday.",
        "The bridge was designed by a team of engineers in 1998.",
        "The committee did not approve the proposal yesterday.",
        "Researchers collected samples from the river and analysed them in Ankara.",
    ]

    for sentence in sentences:
        doc = nlp(sentence)
        print(f"\nSentence: {sentence}")
        for frame in extract_frames(doc):
            print(f"  Predicate: {frame['predicate']} (lemma: {frame['lemma']})")
            for role, text in frame["roles"].items():
                print(f"    {role:<9} -> {text}")


if __name__ == "__main__":
    main()
