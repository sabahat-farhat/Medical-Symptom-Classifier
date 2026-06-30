"""
LEARN: Run this any time to evaluate a saved model checkpoint without re-training.

A confusion matrix shows WHERE the model makes mistakes:
  Rows = what the text actually was
  Cols = what the model predicted
  Diagonal = correct predictions (want these high)
  Off-diagonal = mistakes (model confused one disease for another)
"""

import os
import sys
import argparse
from transformers import pipeline
from sklearn.metrics import classification_report, accuracy_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import training.config as cfg
from training.dataset import load_data
from datasets import load_dataset


def evaluate(model_path: str, num_samples: int = 200):
    print(f"Loading model from: {model_path}")
    classifier = pipeline(
        "text-classification",
        model=model_path,
        tokenizer=model_path,
        top_k=1,
        device=-1,
    )

    print(f"Loading {num_samples} eval samples...")
    raw = load_dataset(cfg.DATASET_NAME, split="test")
    raw = raw.select(range(min(num_samples, len(raw))))

    texts = raw["input_text"]
    true_labels = raw["output_text"]

    print("Running inference...")
    preds = classifier(list(texts), truncation=True, max_length=cfg.MAX_LENGTH, batch_size=16)
    pred_labels = [p[0]["label"] for p in preds]

    acc = accuracy_score(true_labels, pred_labels)
    print(f"\nAccuracy: {acc:.4f}\n")
    print("Classification Report:")
    print(classification_report(true_labels, pred_labels, zero_division=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default=cfg.OUTPUT_DIR)
    parser.add_argument("--samples", type=int, default=200)
    args = parser.parse_args()
    evaluate(args.model_path, args.samples)
