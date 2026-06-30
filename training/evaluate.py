"""
Standalone evaluation script — run against any saved checkpoint.

Usage:
    python evaluate.py --model_path ./best_model [--sample 500]
"""

import argparse
import json

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

from dataset import get_dataset

parser = argparse.ArgumentParser()
parser.add_argument("--model_path", default="./best_model")
parser.add_argument("--sample", type=int, default=None)
args = parser.parse_args()

print(f"Loading model from {args.model_path}…")
tokenizer = AutoTokenizer.from_pretrained(args.model_path)
model = AutoModelForSequenceClassification.from_pretrained(args.model_path)

with open(f"{args.model_path}/label_map.json") as f:
    maps = json.load(f)
id2label = {int(k): v for k, v in maps["id2label"].items()}

clf = pipeline("text-classification", model=model, tokenizer=tokenizer, device=-1)

_, _, _ = get_dataset(sample_size=args.sample)  # re-uses cached dataset
dataset, label2id, _ = get_dataset(sample_size=args.sample)
test_texts = dataset["test"]["input_ids"]  # already tokenized; load raw separately

# Load raw text for pipeline
from datasets import load_dataset as _load
raw = _load("gretelai/symptom_to_diagnosis", split="test")
if args.sample:
    raw = raw.select(range(min(args.sample, len(raw))))

true_labels = [label2id[row["output_text"]] for row in raw]
preds_raw = clf([row["input_text"] for row in raw], truncation=True, max_length=256)
pred_labels = [int(p["label"].split("_")[-1]) for p in preds_raw]

print("\nClassification Report:")
print(classification_report(true_labels, pred_labels, target_names=list(label2id.keys())))
