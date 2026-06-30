from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api import predict
from app.services.model import load_model

app = FastAPI(
    title="NLP Classifier API",
    description="Fine-tuned DistilBERT for news category classification",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(predict.router)


@app.on_event("startup")
async def warmup():
    # Load model at startup so first request is instant
    try:
        load_model()
    except Exception:
        pass  # Model not trained yet — will fail gracefully on predict


@app.get("/health")
async def health():
    return {"status": "ok"}
