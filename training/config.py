"""
LEARN: Centralizing all hyperparameters in one place is good MLOps practice.
When you run multiple experiments, you change values here and MLflow records
exactly which config produced which results — so you can always reproduce a run.
"""

MODEL_NAME = "distilbert-base-uncased"
DATASET_NAME = "ag_news"
NUM_LABELS = 4
LABEL_NAMES = ["World", "Sports", "Business", "Sci/Tech"]

# Training hyperparameters
MAX_LENGTH = 128         # max tokens per input (DistilBERT supports up to 512)
BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01

# How many samples to use (set to None to use the full dataset)
# 2000 train + 500 eval runs in ~10 mins on CPU, ~2 mins on GPU
TRAIN_SAMPLES = 2000
EVAL_SAMPLES = 500

OUTPUT_DIR = "../backend/trained_model"
MLFLOW_EXPERIMENT = "distilbert-ag-news"
