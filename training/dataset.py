"""
LEARN: This file handles data loading and tokenization.

AG News is a classic 4-class news benchmark on HuggingFace.
No manual download needed — datasets.load_dataset() handles everything.

Tokenization converts raw text → token IDs a transformer can process:
  "Stock market rises" → [101, 4827, 2535, 7473, 102, 0, 0 ...]
  Each number maps to a word/subword in DistilBERT's 30,522-word vocabulary.
"""

from datasets import load_dataset
from transformers import AutoTokenizer
import training.config as cfg

ID2LABEL = {i: name for i, name in enumerate(cfg.LABEL_NAMES)}
LABEL2ID = {name: i for i, name in ID2LABEL.items()}


def get_tokenizer():
    return AutoTokenizer.from_pretrained(cfg.MODEL_NAME)


def load_data():
    print("Loading AG News dataset from HuggingFace...")
    dataset = load_dataset(cfg.DATASET_NAME)

    if cfg.TRAIN_SAMPLES:
        dataset["train"] = dataset["train"].select(range(cfg.TRAIN_SAMPLES))
    if cfg.EVAL_SAMPLES:
        dataset["test"] = dataset["test"].select(range(cfg.EVAL_SAMPLES))

    tokenizer = get_tokenizer()

    print(f"Tokenizing (max_length={cfg.MAX_LENGTH})...")
    def tokenize(batch):
        return tokenizer(
            batch["text"],
            padding="max_length",
            truncation=True,
            max_length=cfg.MAX_LENGTH,
        )

    tokenized = dataset.map(tokenize, batched=True)
    tokenized = tokenized.rename_column("label", "labels")
    tokenized.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

    print(f"  Train: {len(tokenized['train'])} samples")
    print(f"  Eval:  {len(tokenized['test'])} samples")
    return tokenized["train"], tokenized["test"], tokenizer
