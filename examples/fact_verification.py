"""
Fact Verification Example
=========================
Checks whether a claim is SUPPORTED, REFUTED, or has NOT ENOUGH INFO given
a piece of evidence text.

The task is framed as natural language inference (NLI): the evidence acts
as the premise and the claim as the hypothesis. The model returns
probabilities for entailment, contradiction and neutral, which are mapped
to the three verification verdicts. When several evidence passages are
supplied, the strongest supporting or refuting passage decides the verdict.

Dependencies:
    pip install transformers torch
"""

from dataclasses import dataclass

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = "facebook/bart-large-mnli"

# Model label (lower-cased) -> verification verdict
LABEL_TO_VERDICT = {
    "entailment": "SUPPORTED",
    "contradiction": "REFUTED",
    "neutral": "NOT ENOUGH INFO",
}

EVIDENCE = [
    "The Eiffel Tower is located in Paris and was completed in 1889.",
    "Mount Everest, on the border of Nepal and China, is the highest mountain above sea level.",
    "Water boils at 100 degrees Celsius at standard atmospheric pressure.",
]

CLAIMS = [
    "The Eiffel Tower is in Paris.",
    "The Eiffel Tower was completed in 1925.",
    "Mount Everest is the tallest mountain above sea level.",
    "Water boils at 50 degrees Celsius at sea level.",
    "The Eiffel Tower is painted green every year.",
]


@dataclass
class Verdict:
    claim: str
    verdict: str
    confidence: float
    evidence: str


def load_model(model_name: str = MODEL_NAME):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()
    return tokenizer, model


def score_pair(tokenizer, model, evidence: str, claim: str) -> dict[str, float]:
    """Return NLI probabilities keyed by lower-cased label name."""
    inputs = tokenizer(evidence, claim, return_tensors="pt", truncation=True)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)[0].tolist()
    id2label = model.config.id2label
    return {id2label[i].lower(): p for i, p in enumerate(probs)}


def verify_claim(tokenizer, model, claim: str, evidence_passages: list[str]) -> Verdict:
    """Pick the evidence passage that is most decisive and map it to a verdict."""
    best = None  # (decisiveness, label, prob, passage)
    for passage in evidence_passages:
        scores = score_pair(tokenizer, model, passage, claim)
        # A passage is decisive if it clearly entails or contradicts the claim.
        label = max(("entailment", "contradiction"), key=lambda k: scores[k])
        decisiveness = scores[label]
        if best is None or decisiveness > best[0]:
            best = (decisiveness, label, scores, passage)

    decisiveness, label, scores, passage = best
    if decisiveness < 0.5:
        # Neither supports nor refutes strongly enough.
        return Verdict(claim, LABEL_TO_VERDICT["neutral"], scores["neutral"], passage)
    return Verdict(claim, LABEL_TO_VERDICT[label], decisiveness, passage)


def main() -> None:
    tokenizer, model = load_model()

    print("Evidence passages:")
    for passage in EVIDENCE:
        print(f"  - {passage}")

    print("\nResults")
    print("=" * 60)
    for claim in CLAIMS:
        result = verify_claim(tokenizer, model, claim, EVIDENCE)
        print(f"Claim   : {result.claim}")
        print(f"Verdict : {result.verdict} (confidence {result.confidence:.2f})")
        print(f"Evidence: {result.evidence}")
        print("-" * 60)


if __name__ == "__main__":
    main()
