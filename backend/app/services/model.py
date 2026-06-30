"""
LEARN: This is the inference service — loads the fine-tuned model once at startup,
then reuses it for every request. Loading a model takes ~2-3 seconds; we do NOT
want that delay on every API call.

The HuggingFace pipeline() handles tokenization + model forward pass + softmax
in one call. The model's config.json (saved during training) has all 24 label names.
"""
from transformers import pipeline
from app.core.config import settings

_classifier = None


def load_model():
    global _classifier
    if _classifier is None:
        _classifier = pipeline(
            task="text-classification",
            model=settings.model_path,
            tokenizer=settings.model_path,
            top_k=None,   # return ALL class scores, not just top-1
            device=-1,    # CPU
        )
    return _classifier


def predict(text: str) -> dict:
    classifier = load_model()
    results = classifier(text, truncation=True, max_length=256)[0]

    # Sort by score descending
    results = sorted(results, key=lambda x: x["score"], reverse=True)
    top = results[0]

    return {
        "label": top["label"],
        "confidence": round(top["score"] * 100, 1),
        "all_scores": [
            {"label": r["label"], "score": round(r["score"] * 100, 1)}
            for r in results[:5]   # top 5 to keep response manageable
        ],
    }
