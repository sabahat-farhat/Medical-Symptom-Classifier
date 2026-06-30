# Medical Symptom Classifier — Fine-tuned DistilBERT + MLOps

> Fine-tuned DistilBERT with LoRA on the [gretelai/symptom_to_diagnosis](https://huggingface.co/datasets/gretelai/symptom_to_diagnosis) dataset.  
> Classifies plain-English symptom descriptions into 24 diagnostic categories.  
> MLflow experiment tracking · FastAPI serving · React + Tailwind UI · Docker · HuggingFace Hub

---

## Architecture

```
User text → React UI → FastAPI → DistilBERT (HuggingFace Hub) → prediction + confidence
                                                  ↑
                              Training logs → MLflow (localhost:5000)
```

## Quick Start

### 1. Train the model (one-time)

```bash
cd training
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt

# Quick smoke-test run (small sample, 2 epochs)
python train.py --epochs 2 --sample 1000

# Full training run
python train.py --epochs 5 --batch 16

# Push to HuggingFace Hub after training
python train.py --epochs 5 --push --hub_model_id your-username/symptom-classifier
```

### 2. View MLflow experiments

```bash
cd training
mlflow ui          # opens at http://localhost:5000
```

### 3. Run the backend

```bash
cd backend
pip install -r requirements.txt
HUB_MODEL_ID=your-username/symptom-classifier uvicorn app.main:app --reload
# Runs at http://localhost:8000
```

### 4. Run the frontend

```bash
cd frontend
npm install
npm run dev        # Runs at http://localhost:5173
```

### 5. Docker (backend only)

```bash
cd backend
docker build -t symptom-classifier .
docker run -p 8000:8000 -e HUB_MODEL_ID=your-username/symptom-classifier symptom-classifier
```

---

## Key decisions

| Choice | Reason |
|--------|--------|
| DistilBERT | 40% smaller than BERT, 97% of performance — runs on CPU |
| LoRA (r=8) | Only ~0.5% of parameters trained — fast fine-tuning on a laptop |
| MLflow | Industry-standard experiment tracking; compare runs visually |
| HuggingFace Hub | Free hosting; model loads from cloud at inference time |
| `gretelai/symptom_to_diagnosis` | Clean, 24-class medical dataset with symptom → diagnosis pairs |

## CV line

> Fine-tuned DistilBERT with LoRA for medical symptom classification (24 classes); MLflow experiment tracking, FastAPI serving, HuggingFace Hub deployment
