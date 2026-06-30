"""
LEARN: This is the inference service — loads the fine-tuned model and runs predictions.

After training, we save the model locally. FastAPI loads it once at startup
(not on every request — that would be extremely slow).

The pipeline() function from HuggingFace wraps tokenization + model forward pass
+ softmax into a single call. Very convenient for serving.
"""
from transformers import pipeline
from app.core.config import settings

LABELS = ["World", "Sports", "Business", "Sci/Tech"]

_classifier = None


def load_model():
    global _classifier
    if _classifier is None:
        _classifier = pipeline(
            task="text-classification",
            model=settings.model_path,
            tokenizer=settings.model_path,
            top_k=None,          # return all class scores, not just top 1
            device=-1,           # -1 = CPU
        )
    return _classifier


def predict(text: str) -> dict:
    """
    LEARN: Returns all class scores so the UI can show a confidence bar.
    top_k=None means we get every label's probability, not just the winner.
    """
    classifier = load_model()
    results = classifier(text, truncation=True, max_length=512)[0]

    # Sort by score descending
    results = sorted(results, key=lambda x: x["score"], reverse=True)

    top = results[0]
    return {
        "label": top["label"],
        "confidence": round(top["score"] * 100, 1),
        "all_scores": [
            {"label": r["label"], "score": round(r["score"] * 100, 1)}
            for r in results
        ],
    }
