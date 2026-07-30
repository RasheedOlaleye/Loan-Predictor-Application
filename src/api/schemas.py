from pydantic import BaseModel


class LoanRequest(BaseModel):
    Principal: float
    terms: int
    past_due_days: int
    age: int
    education: str
    Gender: str
    loan_duration: int
    days_to_pay: int


class PredictionResponse(BaseModel):
    prediction: str
    confidence: float
    probabilities: dict[str, float]
