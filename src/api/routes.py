import pandas as pd
from fastapi import APIRouter, Depends

from src.api.dependencies import get_predictor
from src.api.schemas import LoanRequest, PredictionResponse

router = APIRouter()


@router.get("/")
def home():
    return {
        "message": "Loan Prediction API",
        "version": "1.0.0",
    }


@router.get("/health")
def health(predictor=Depends(get_predictor)):
    return {
        "status": "healthy",
        "model_loaded": predictor.model is not None,
        "encoder_loaded": predictor.encoder is not None,
    }


@router.post(
    "/predict",
    response_model=PredictionResponse,
)
def predict(
    request: LoanRequest,
    predictor=Depends(get_predictor),
):
    df = pd.DataFrame([request.model_dump()])

    prediction = predictor.predict(df)

    return prediction[0]
