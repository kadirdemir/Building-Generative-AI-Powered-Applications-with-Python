"""
Coreference Resolution Example
==============================
Links pronouns to the entity mentions they refer to and groups mentions
into coreference clusters.

This example uses a lightweight, rule-based resolver that needs only the
standard library. It combines three classic signals:

    1. Candidate mentions: capitalised noun phrases and known titles.
    2. Agreement: gender and number compatibility between pronoun and mention.
    3. Recency: closer antecedents are preferred, with a bonus for
       subjects that start a sentence.

Dependencies:
    None (standard library only)

Usage:
    python coreference_resolution.py
"""

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional


# ---------------------------------------------------------------------------
# Lexicons
# ---------------------------------------------------------------------------

PRONOUNS: Dict[str, Dict[str, str]] = {
    "he": {"gender": "male", "number": "sg"},
    "him": {"gender": "male", "number": "sg"},
    "his": {"gender": "male", "number": "sg"},
    "she": {"gender": "female", "number": "sg"},
    "her": {"gender": "female", "number": "sg"},
    "hers": {"gender": "female", "number": "sg"},
    "it": {"gender": "neutral", "number": "sg"},
    "its": {"gender": "neutral", "number": "sg"},
    "they": {"gender": "any", "number": "pl"},
    "them": {"gender": "any", "number": "pl"},
    "their": {"gender": "any", "number": "pl"},
}

MALE_NAMES = {"john", "michael", "david", "james", "robert", "ahmed", "mehmet", "tom"}
FEMALE_NAMES = {"mary", "anna", "sarah", "emma", "elif", "ayse", "linda", "alice"}
ORG_WORDS = {"inc", "corp", "company", "university", "institute", "committee",
             "team", "council", "labs", "agency"}
TITLE_MALE = {"mr", "sir"}
TITLE_FEMALE = {"mrs", "ms", "miss"}

STOP_CAPS = {"The", "A", "An", "In", "On", "At", "After", "Before", "When",
             "While", "Although", "Because", "But", "And", "However"}


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Mention:
    text: str
    start: int
    end: int
    sentence: int
    kind: str                      # "entity" or "pronoun"
    gender: str = "any"
    number: str = "sg"
    cluster: Optional[int] = None


@dataclass
class CorefResult:
    mentions: List[Mention] = field(default_factory=list)
    clusters: Dict[int, List[Mention]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Mention detection
# ---------------------------------------------------------------------------

def split_sentences(text: str) -> List[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def guess_entity_features(phrase: str) -> Dict[str, str]:
    words = [w.lower().strip(".") for w in phrase.split()]
    if any(w in TITLE_MALE or w in MALE_NAMES for w in words):
        return {"gender": "male", "number": "sg"}
    if any(w in TITLE_FEMALE or w in FEMALE_NAMES for w in words):
        return {"gender": "female", "number": "sg"}
    if any(w in ORG_WORDS for w in words):
        return {"gender": "neutral", "number": "sg"}
    if words and words[-1].endswith("s") and len(words) > 1:
        return {"gender": "any", "number": "pl"}
    return {"gender": "neutral", "number": "sg"}


def find_mentions(text: str) -> List[Mention]:
    mentions: List[Mention] = []
    offset = 0
    entity_re = re.compile(r"\b(?:(?:Mr|Mrs|Ms|Miss|Dr)\.?\s+)?[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b")
    pronoun_re = re.compile(r"\b(" + "|".join(PRONOUNS) + r")\b", re.IGNORECASE)

    for s_idx, sentence in enumerate(split_sentences(text)):
        base = text.find(sentence, offset)
        offset = base + len(sentence)
        found = []

        for m in entity_re.finditer(sentence):
            phrase = m.group(0)
            first = phrase.split()[0]
            if first in STOP_CAPS:
                phrase = phrase[len(first):].strip()
                if not phrase:
                    continue
                start = m.start() + len(first) + 1
            else:
                start = m.start()
            feats = guess_entity_features(phrase)
            found.append(Mention(phrase, base + start, base + start + len(phrase),
                                 s_idx, "entity", feats["gender"], feats["number"]))

        for m in pronoun_re.finditer(sentence):
            feats = PRONOUNS[m.group(1).lower()]
            found.append(Mention(m.group(0), base + m.start(), base + m.end(),
                                 s_idx, "pronoun", feats["gender"], feats["number"]))

        mentions.extend(sorted(found, key=lambda x: x.start))
    return mentions


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------

def compatible(pronoun: Mention, entity: Mention) -> bool:
    if pronoun.number != entity.number:
        return False
    if pronoun.gender == "any" or entity.gender == "any":
        return True
    return pronoun.gender == entity.gender


def score_candidate(pronoun: Mention, entity: Mention, first_in_sentence: bool) -> float:
    sentence_gap = pronoun.sentence - entity.sentence
    if sentence_gap > 2:
        return float("-inf")
    score = 10.0 - 3.0 * sentence_gap
    score -= (pronoun.start - entity.end) / 200.0
    if first_in_sentence:
        score += 2.0          # subject-position bonus
    return score


def resolve(text: str) -> CorefResult:
    mentions = find_mentions(text)
    result = CorefResult(mentions=mentions)
    next_cluster = 0
    seen_entities: List[Mention] = []

    for mention in mentions:
        if mention.kind == "entity":
            # Same surface form (or shared last token) joins an existing cluster.
            match = next((e for e in seen_entities
                          if e.text.lower() == mention.text.lower()
                          or e.text.split()[-1].lower() == mention.text.split()[-1].lower()),
                         None)
            if match is not None:
                mention.cluster = match.cluster
            else:
                mention.cluster = next_cluster
                next_cluster += 1
            seen_entities.append(mention)
        else:
            best, best_score = None, float("-inf")
            for ent in seen_entities:
                if ent.end > mention.start or not compatible(mention, ent):
                    continue
                first = not any(m.sentence == ent.sentence and m.start < ent.start
                                for m in mentions)
                s = score_candidate(mention, ent, first)
                if s > best_score:
                    best, best_score = ent, s
            if best is not None:
                mention.cluster = best.cluster

    clusters: Dict[int, List[Mention]] = defaultdict(list)
    for m in mentions:
        if m.cluster is not None:
            clusters[m.cluster].append(m)
    result.clusters = {k: v for k, v in clusters.items() if len(v) > 1}
    return result


def annotate(text: str, result: CorefResult) -> str:
    """Insert [cluster-id] tags after every clustered mention."""
    clustered = sorted((m for m in result.mentions
                        if m.cluster in result.clusters),
                       key=lambda m: m.start, reverse=True)
    out = text
    for m in clustered:
        out = out[:m.end] + f"[{m.cluster}]" + out[m.end:]
    return out


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def main() -> None:
    samples = [
        "Mary met John at the conference. She gave him her notes, and he thanked her.",
        "Acme Corp announced a new product. The company said it would ship in May. "
        "Critics praised its design.",
        "Dr. Sarah Lee published a paper. Lee argued that her method scales well.",
    ]

    for text in samples:
        print("=" * 70)
        print("Text     :", text)
        result = resolve(text)
        print("Annotated:", annotate(text, result))
        for cid, group in sorted(result.clusters.items()):
            surfaces = ", ".join(f"'{m.text}'" for m in group)
            print(f"  Cluster {cid}: {surfaces}")
    print("=" * 70)


if __name__ == "__main__":
    main()
