"""
Visual Question Answering (VQA)

This module demonstrates how to answer natural-language questions about an image
using the Salesforce BLIP model via the Hugging Face transformers library.

Unlike image captioning — which produces a free-form description of an image —
VQA takes an explicit question as input and returns a concise, targeted answer.
Typical use cases include accessibility tools, automated image auditing,
and document understanding pipelines.

Requirements:
    pip install transformers torch Pillow requests

Usage:
    python visual_question_answering.py
"""

import io
import requests
from PIL import Image
from transformers import BlipProcessor, BlipForQuestionAnswering


# ---------------------------------------------------------------------------
# Public-domain sample images for offline-free testing
# ---------------------------------------------------------------------------
SAMPLE_PAIRS = [
    {
        "image_url": "https://upload.wikimedia.org/wikipedia/commons/thumb/4/47/PNG_transparency_demonstration_1.png/280px-PNG_transparency_demonstration_1.png",
        "questions": [
            "What shapes are in the image?",
            "What colors are visible?",
        ],
    },
    {
        "image_url": "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3a/Cat03.jpg/320px-Cat03.jpg",
        "questions": [
            "What animal is in the image?",
            "What color is the animal?",
            "Is the animal indoors or outdoors?",
        ],
    },
]


def load_image_from_url(url: str) -> Image.Image:
    """Download an image from *url* and return a PIL Image in RGB mode."""
    response = requests.get(url, timeout=15)
    response.raise_for_status()
    image = Image.open(io.BytesIO(response.content)).convert("RGB")
    return image


def build_vqa_pipeline(model_name: str = "Salesforce/blip-vqa-base"):
    """
    Load the BLIP processor and VQA model.

    Parameters
    ----------
    model_name : str
        Any BLIP-based VQA checkpoint available on the Hugging Face Hub.

    Returns
    -------
    tuple[BlipProcessor, BlipForQuestionAnswering]
    """
    print(f"Loading model: {model_name}")
    processor = BlipProcessor.from_pretrained(model_name)
    model = BlipForQuestionAnswering.from_pretrained(model_name)
    model.eval()
    return processor, model


def answer_question(
    processor: BlipProcessor,
    model: BlipForQuestionAnswering,
    image: Image.Image,
    question: str,
    max_new_tokens: int = 32,
) -> str:
    """
    Answer *question* about *image* using the given BLIP processor and model.

    Parameters
    ----------
    processor : BlipProcessor
        Tokeniser and feature extractor for the BLIP model family.
    model : BlipForQuestionAnswering
        Pre-trained BLIP VQA model.
    image : PIL.Image.Image
        The image to reason over.
    question : str
        A natural-language question about the image.
    max_new_tokens : int
        Maximum number of tokens to generate in the answer.

    Returns
    -------
    str
        The model's answer string.
    """
    inputs = processor(image, question, return_tensors="pt")
    output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
    answer = processor.decode(output_ids[0], skip_special_tokens=True)
    return answer.strip()


def run_demo(pairs: list[dict], processor, model) -> None:
    """
    Download each image in *pairs* and answer all associated questions.

    Parameters
    ----------
    pairs : list[dict]
        Each element should have keys ``image_url`` and ``questions``.
    processor : BlipProcessor
    model : BlipForQuestionAnswering
    """
    for idx, entry in enumerate(pairs, start=1):
        url = entry["image_url"]
        print(f"\n{'=' * 60}")
        print(f"Image {idx}: {url}")
        print("=" * 60)

        try:
            image = load_image_from_url(url)
        except Exception as exc:
            print(f"  Could not load image — skipping ({exc})")
            continue

        for question in entry["questions"]:
            answer = answer_question(processor, model, image, question)
            print(f"  Q: {question}")
            print(f"  A: {answer}")
            print()


def main() -> None:
    """Entry point: load the model and run VQA on the sample image/question pairs."""
    processor, model = build_vqa_pipeline()
    run_demo(SAMPLE_PAIRS, processor, model)
    print("Done.")


if __name__ == "__main__":
    main()
