# Medical Symptom Classifier — Fine-tuned DistilBERT + MLOps

> Fine-tuned DistilBERT on the [gretelai/symptom_to_diagnosis](https://huggingface.co/datasets/gretelai/symptom_to_diagnosis) dataset.  
> Classifies plain-English symptom descriptions into **24 diagnostic categories**.  
> MLflow experiment tracking · FastAPI serving · React + Tailwind UI

---

## What this project demonstrates

| Skill | How it's shown |
|---|---|
| LLM fine-tuning | DistilBERT trained on medical symptom data with HuggingFace Trainer |
| MLOps | MLflow logs every experiment (params, metrics, model artifacts) |
| REST API | FastAPI `/predict/` endpoint with Pydantic validation |
| Frontend | React + Vite + Tailwind confidence bar UI |

---

## Architecture

```
frontend (React)  →  FastAPI backend  →  fine-tuned DistilBERT
                                      ↑
training/train.py  →  MLflow  →  backend/trained_model/
```

---

## Quick Start

### 1 — Set up Python environment (use Python 3.11)

```bash
cd 02-finetuned-nlp-mlops
py -3.11 -m venv venv
venv\Scripts\activate
pip install -r backend/requirements.txt
```

### 2 — Train the model

```bash
# From project root (02-finetuned-nlp-mlops/)
python -m training.train
```

Training takes ~10 minutes on CPU with 1000 samples. When done:
- Model saved to `backend/trained_model/`
- Run `mlflow ui` → open http://localhost:5000 to see metrics

### 3 — Start the backend

```bash
cd backend
uvicorn app.main:app --reload
# API docs at http://localhost:8000/docs
```

### 4 — Start the frontend

```bash
cd frontend
npm install
npm run dev
# Open http://localhost:5173
```

---

## API

**POST /predict/**

```json
// Request
{ "text": "I have severe headaches and sensitivity to light" }

// Response
{
  "label": "Migraine",
  "confidence": 91.3,
  "all_scores": [
    { "label": "Migraine", "score": 91.3 },
    { "label": "Hypertension", "score": 4.2 },
    ...
  ]
}
```

---

## Dataset

**gretelai/symptom_to_diagnosis** — symptom descriptions mapped to 24 diagnostic categories including Diabetes, Migraine, Pneumonia, Hypertension, and more.

We use a 1,000-sample subset for fast CPU training. Full dataset trains in ~30 min.

---

## MLflow

After training, view experiment history:

```bash
mlflow ui
```

Open http://localhost:5000 — compare runs by accuracy, F1, learning rate, etc.
