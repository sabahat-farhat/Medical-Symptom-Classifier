from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from app.services.model import predict

router = APIRouter(prefix="/predict", tags=["predict"])


class PredictRequest(BaseModel):
    text: str


class ScoreItem(BaseModel):
    label: str
    score: float


class PredictResponse(BaseModel):
    label: str
    confidence: float
    all_scores: list[ScoreItem]


@router.post("/", response_model=PredictResponse)
async def classify_text(request: PredictRequest):
    if not request.text.strip():
        raise HTTPException(400, "Text cannot be empty")
    if len(request.text) > 5000:
        raise HTTPException(400, "Text too long — max 5000 characters")
    return predict(request.text)
