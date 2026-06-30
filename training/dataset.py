"""
LEARN: This file handles data loading and tokenization.

The gretelai/symptom_to_diagnosis dataset has two columns:
  - input_text:  symptom description in plain English
  - output_text: diagnosis label (e.g. "Diabetes", "Migraine")

Tokenization converts raw text → token IDs a transformer can process:
  "I have a fever and sore throat" → [101, 1045, 2031, 1037, ...]
  Each number maps to a word/subword in DistilBERT's vocabulary.
"""

from datasets import load_dataset
from transformers import AutoTokenizer
import training.config as cfg

# Will be populated after loading the dataset
ID2LABEL = {}
LABEL2ID = {}


def load_data():
    print(f"Loading dataset: {cfg.DATASET_NAME}")
    raw = load_dataset(cfg.DATASET_NAME)

    # Build label maps from all unique diagnosis labels
    all_labels = sorted(set(raw["train"]["output_text"]))
    global ID2LABEL, LABEL2ID
    ID2LABEL = {i: label for i, label in enumerate(all_labels)}
    LABEL2ID = {label: i for i, label in ID2LABEL.items()}
    print(f"Found {len(all_labels)} unique diagnosis categories")

    # Subsample if configured
    if cfg.TRAIN_SAMPLES:
        raw["train"] = raw["train"].select(range(min(cfg.TRAIN_SAMPLES, len(raw["train"]))))
    if cfg.EVAL_SAMPLES:
        raw["test"] = raw["test"].select(range(min(cfg.EVAL_SAMPLES, len(raw["test"]))))

    tokenizer = AutoTokenizer.from_pretrained(cfg.MODEL_NAME)

    print(f"Tokenizing (max_length={cfg.MAX_LENGTH})...")
    def tokenize(batch):
        tokenized = tokenizer(
            batch["input_text"],
            padding="max_length",
            truncation=True,
            max_length=cfg.MAX_LENGTH,
        )
        tokenized["labels"] = [LABEL2ID[label] for label in batch["output_text"]]
        return tokenized

    tokenized = raw.map(tokenize, batched=True, remove_columns=raw["train"].column_names)
    tokenized.set_format("torch")

    print(f"  Train: {len(tokenized['train'])} samples")
    print(f"  Eval:  {len(tokenized['test'])} samples")
    return tokenized["train"], tokenized["test"], tokenizer
