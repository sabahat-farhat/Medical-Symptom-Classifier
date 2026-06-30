"""
LEARN: Fine-tuning means taking a pre-trained model (DistilBERT already knows
English grammar and semantics) and training it further on your specific task
(medical symptom → diagnosis classification).

We only update the model's weights for a few epochs on our small dataset.
Without pre-training, 24-class classification would need millions of examples.
With fine-tuning, 1000 examples is enough to get decent accuracy.

MLflow tracks every experiment run so you can compare:
  "Did more epochs help? Did a lower learning rate do better?"
"""

import os
import sys
import mlflow
import numpy as np
from transformers import (
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
from sklearn.metrics import accuracy_score, f1_score

# Run from project root: python -m training.train
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import training.config as cfg
from training.dataset import load_data, ID2LABEL, LABEL2ID


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1_macro": f1_score(labels, predictions, average="macro"),
    }


def train():
    print("=" * 60)
    print("DistilBERT Fine-tuning: Symptom → Diagnosis")
    print("=" * 60)

    train_dataset, eval_dataset, tokenizer = load_data()

    # ID2LABEL / LABEL2ID are populated by load_data() above — import after calling it
    from training.dataset import ID2LABEL, LABEL2ID  # noqa: E402

    print(f"\nLoading base model: {cfg.MODEL_NAME} ({len(ID2LABEL)} classes)")
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.MODEL_NAME,
        num_labels=len(ID2LABEL),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    training_args = TrainingArguments(
        output_dir=cfg.OUTPUT_DIR,
        num_train_epochs=cfg.EPOCHS,
        per_device_train_batch_size=cfg.BATCH_SIZE,
        per_device_eval_batch_size=cfg.BATCH_SIZE,
        learning_rate=cfg.LEARNING_RATE,
        weight_decay=cfg.WEIGHT_DECAY,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        logging_steps=50,
        report_to="none",   # we log to MLflow manually
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
    )

    # --- MLflow ---
    mlflow.set_experiment(cfg.MLFLOW_EXPERIMENT)

    with mlflow.start_run() as run:
        print(f"\nMLflow run ID: {run.info.run_id}")

        mlflow.log_params({
            "model_name": cfg.MODEL_NAME,
            "dataset": cfg.DATASET_NAME,
            "num_labels": len(ID2LABEL),
            "max_length": cfg.MAX_LENGTH,
            "batch_size": cfg.BATCH_SIZE,
            "epochs": cfg.EPOCHS,
            "learning_rate": cfg.LEARNING_RATE,
            "train_samples": cfg.TRAIN_SAMPLES,
            "eval_samples": cfg.EVAL_SAMPLES,
        })

        print("\nTraining...")
        trainer.train()

        print("\nEvaluating...")
        metrics = trainer.evaluate()

        mlflow.log_metrics({
            "eval_accuracy": metrics["eval_accuracy"],
            "eval_f1_macro": metrics["eval_f1_macro"],
            "eval_loss": metrics["eval_loss"],
        })

        print(f"\nSaving model to {cfg.OUTPUT_DIR} ...")
        trainer.save_model(cfg.OUTPUT_DIR)
        tokenizer.save_pretrained(cfg.OUTPUT_DIR)
        mlflow.log_artifacts(cfg.OUTPUT_DIR, artifact_path="model")

        print("\n" + "=" * 60)
        print("TRAINING COMPLETE")
        print(f"  Accuracy : {metrics['eval_accuracy']:.4f}")
        print(f"  F1 Macro : {metrics['eval_f1_macro']:.4f}")
        print(f"  Model saved: {cfg.OUTPUT_DIR}")
        print("=" * 60)
        print("\nNext steps:")
        print("  mlflow ui          → view experiment at http://localhost:5000")
        print("  cd backend && uvicorn app.main:app --reload  → start API")


if __name__ == "__main__":
    train()
