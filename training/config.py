"""
LEARN: Centralizing all hyperparameters in one place is good MLOps practice.
When you run multiple experiments, you change values here and MLflow records
exactly which config produced which results — so you can always reproduce a run.
"""

MODEL_NAME = "distilbert-base-uncased"
DATASET_NAME = "gretelai/symptom_to_diagnosis"
NUM_LABELS = 24   # 24 diagnostic categories in the dataset

# Training hyperparameters
MAX_LENGTH = 256         # symptom texts are longer than news headlines
BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01

# How many samples to use (set to None to use full dataset)
# 1000 train + 200 eval runs in ~10 mins on CPU
TRAIN_SAMPLES = 1000
EVAL_SAMPLES = 200

OUTPUT_DIR = "./backend/trained_model"
MLFLOW_EXPERIMENT = "distilbert-symptom-diagnosis"
