"""
Model loader and inference. Loads from HuggingFace Hub on first call; cached in memory.
"""

import os
from functools import lru_cache

from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

HUB_MODEL_ID = os.getenv("HUB_MODEL_ID", "distilbert-base-uncased")
MAX_LENGTH = int(os.getenv("MAX_LENGTH", "256"))

@lru_cache(maxsize=1)
def get_pipeline():
    tokenizer = AutoTokenizer.from_pretrained(HUB_MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(HUB_MODEL_ID)
    return pipeline(
        "text-classification",
        model=model,
        tokenizer=tokenizer,
        top_k=None,          # return all class scores
        device=-1,           # CPU — change to 0 for GPU
        truncation=True,
        max_length=MAX_LENGTH,
    )


def predict(text: str) -> dict:
    clf = get_pipeline()
    results = clf(text)[0]  # list of {label, score} dicts
    results_sorted = sorted(results, key=lambda x: x["score"], reverse=True)

    top = results_sorted[0]
    return {
        "prediction": top["label"],
        "confidence": round(top["score"] * 100, 2),
        "top3": [
            {"label": r["label"], "confidence": round(r["score"] * 100, 2)}
            for r in results_sorted[:3]
        ],
    }
