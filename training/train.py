"""
Fine-tune DistilBERT with LoRA on medical symptom classification.
Logs all metrics to MLflow; pushes best checkpoint to HuggingFace Hub.

Usage:
    python train.py [--epochs 5] [--batch 16] [--lr 2e-4] [--sample 2000] [--push]
"""

import argparse
import json
import os

import mlflow
import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from dataset import MODEL_CHECKPOINT, get_dataset

# ── CLI args ──────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=5)
parser.add_argument("--batch", type=int, default=16)
parser.add_argument("--lr", type=float, default=2e-4)
parser.add_argument("--lora_r", type=int, default=8)
parser.add_argument("--lora_alpha", type=int, default=16)
parser.add_argument("--sample", type=int, default=None, help="Subset size for quick experiments")
parser.add_argument("--push", action="store_true", help="Push best model to HuggingFace Hub")
parser.add_argument("--hub_model_id", type=str, default=None, help="your-username/model-name")
args = parser.parse_args()

# ── Data ──────────────────────────────────────────────────────────────────────
print("Loading dataset…")
dataset, label2id, id2label = get_dataset(sample_size=args.sample)
num_labels = len(label2id)
print(f"  {num_labels} classes | train={len(dataset['train'])} | test={len(dataset['test'])}")

# ── Model + LoRA ──────────────────────────────────────────────────────────────
print("Loading base model and applying LoRA…")
base_model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_CHECKPOINT,
    num_labels=num_labels,
    id2label=id2label,
    label2id=label2id,
)

lora_cfg = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    r=args.lora_r,
    lora_alpha=args.lora_alpha,
    lora_dropout=0.1,
    target_modules=["q_lin", "v_lin"],  # DistilBERT attention projections
)
model = get_peft_model(base_model, lora_cfg)
model.print_trainable_parameters()

# ── Metrics ───────────────────────────────────────────────────────────────────
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro", zero_division=0),
        "f1_weighted": f1_score(labels, preds, average="weighted", zero_division=0),
    }

# ── MLflow callback ───────────────────────────────────────────────────────────
class MLflowCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            mlflow.log_metrics(
                {k: v for k, v in logs.items() if isinstance(v, (int, float))},
                step=state.global_step,
            )

# ── Training ──────────────────────────────────────────────────────────────────
tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT)
collator = DataCollatorWithPadding(tokenizer=tokenizer)

training_args = TrainingArguments(
    output_dir="./checkpoints",
    num_train_epochs=args.epochs,
    per_device_train_batch_size=args.batch,
    per_device_eval_batch_size=args.batch,
    learning_rate=args.lr,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1_macro",
    logging_steps=20,
    report_to="none",  # we handle logging via callback
    fp16=torch.cuda.is_available(),
)

mlflow.set_experiment("symptom-classification")
with mlflow.start_run():
    mlflow.log_params({
        "model": MODEL_CHECKPOINT,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "epochs": args.epochs,
        "batch_size": args.batch,
        "learning_rate": args.lr,
        "num_labels": num_labels,
        "sample_size": args.sample or "full",
    })

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        tokenizer=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics,
        callbacks=[MLflowCallback()],
    )

    print("Training…")
    trainer.train()

    # Final eval
    results = trainer.evaluate()
    mlflow.log_metrics({f"final_{k}": v for k, v in results.items() if isinstance(v, float)})
    print("Eval results:", results)

    # Save label maps alongside the model
    os.makedirs("./best_model", exist_ok=True)
    with open("./best_model/label_map.json", "w") as f:
        json.dump({"label2id": label2id, "id2label": {str(k): v for k, v in id2label.items()}}, f, indent=2)

    # Merge LoRA weights and save full model
    merged = model.merge_and_unload()
    merged.save_pretrained("./best_model")
    tokenizer.save_pretrained("./best_model")
    mlflow.log_artifacts("./best_model", artifact_path="model")
    print("Model saved to ./best_model")

    if args.push:
        if not args.hub_model_id:
            raise ValueError("Pass --hub_model_id your-username/model-name to push")
        print(f"Pushing to HuggingFace Hub: {args.hub_model_id}")
        merged.push_to_hub(args.hub_model_id)
        tokenizer.push_to_hub(args.hub_model_id)
        print("Done!")
