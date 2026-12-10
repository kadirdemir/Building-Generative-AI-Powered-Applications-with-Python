"""
Cross-Lingual Transfer with a Multilingual NLI Encoder

This module demonstrates cross-lingual transfer: a classifier trained mostly on
one language (English natural language inference data) is applied to text in
other languages without any additional labelled data. A multilingual encoder
(XLM-RoBERTa fine-tuned on XNLI) maps sentences from many languages into a
shared representation space, so label sets written in English can be used to
classify German, Turkish, Spanish, French, and other inputs.

Key concepts:
  - Shared multilingual representation space
  - Zero-shot transfer across languages via entailment scoring
  - Per-language accuracy comparison on a small parallel test set
"""

from collections import defaultdict

from transformers import pipeline

MODEL_NAME = "joeddav/xlm-roberta-large-xnli"
CANDIDATE_LABELS = ["sports", "politics", "technology", "cooking"]

# Small parallel-style test set: (language, text, expected label)
SAMPLES = [
    ("en", "The team scored twice in the last ten minutes to win the match.", "sports"),
    ("de", "Die Mannschaft erzielte in den letzten zehn Minuten zwei Tore und gewann das Spiel.", "sports"),
    ("tr", "Takım son on dakikada iki gol atarak maçı kazandı.", "sports"),
    ("es", "El equipo marcó dos goles en los últimos diez minutos y ganó el partido.", "sports"),
    ("en", "Parliament voted on the new budget law after a long debate.", "politics"),
    ("de", "Das Parlament stimmte nach einer langen Debatte über das neue Haushaltsgesetz ab.", "politics"),
    ("tr", "Meclis uzun bir tartışmanın ardından yeni bütçe kanununu oyladı.", "politics"),
    ("fr", "Le parlement a voté la nouvelle loi budgétaire après un long débat.", "politics"),
    ("en", "The new processor has twice the memory bandwidth of its predecessor.", "technology"),
    ("de", "Der neue Prozessor hat doppelt so viel Speicherbandbreite wie sein Vorgänger.", "technology"),
    ("tr", "Yeni işlemci, öncekinin iki katı bellek bant genişliğine sahip.", "technology"),
    ("fr", "Le nouveau processeur offre deux fois plus de bande passante mémoire que son prédécesseur.", "technology"),
    ("en", "Simmer the tomatoes with garlic and basil for twenty minutes.", "cooking"),
    ("es", "Cocina los tomates a fuego lento con ajo y albahaca durante veinte minutos.", "cooking"),
    ("tr", "Domatesleri sarımsak ve fesleğenle yirmi dakika kısık ateşte pişirin.", "cooking"),
    ("fr", "Faites mijoter les tomates avec l'ail et le basilic pendant vingt minutes.", "cooking"),
]


def build_classifier(model_name: str = MODEL_NAME):
    """Create a zero-shot classification pipeline backed by a multilingual encoder."""
    return pipeline("zero-shot-classification", model=model_name)


def classify_samples(classifier, samples, labels):
    """
    Classify every sample and return a list of result dictionaries.

    The hypothesis template is kept in English; the encoder transfers it
    to the language of the input text.
    """
    results = []
    for lang, text, expected in samples:
        output = classifier(
            text,
            candidate_labels=labels,
            hypothesis_template="This text is about {}.",
        )
        results.append(
            {
                "lang": lang,
                "text": text,
                "expected": expected,
                "predicted": output["labels"][0],
                "score": output["scores"][0],
            }
        )
    return results


def accuracy_by_language(results):
    """Compute accuracy for each language in the results."""
    correct = defaultdict(int)
    total = defaultdict(int)
    for r in results:
        total[r["lang"]] += 1
        correct[r["lang"]] += int(r["predicted"] == r["expected"])
    return {lang: correct[lang] / total[lang] for lang in total}


def main():
    classifier = build_classifier()
    results = classify_samples(classifier, SAMPLES, CANDIDATE_LABELS)

    print(f"{'Lang':<5} {'Expected':<11} {'Predicted':<11} {'Score':<6} Text")
    print("-" * 80)
    for r in results:
        mark = "OK " if r["predicted"] == r["expected"] else "ERR"
        print(
            f"{r['lang']:<5} {r['expected']:<11} {r['predicted']:<11} "
            f"{r['score']:.2f}   {mark} {r['text'][:45]}"
        )

    print("\nAccuracy per language:")
    for lang, acc in sorted(accuracy_by_language(results).items()):
        print(f"  {lang}: {acc:.0%}")

    overall = sum(r["predicted"] == r["expected"] for r in results) / len(results)
    print(f"\nOverall accuracy: {overall:.0%}")


if __name__ == "__main__":
    main()
