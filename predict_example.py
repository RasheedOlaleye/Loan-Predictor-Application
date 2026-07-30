import pandas as pd

from src.model.predict import LoanPredictor

predictor = LoanPredictor()

sample = pd.DataFrame(
    {
        "Principal": [1000],
        "terms": [30],
        "past_due_days": [0],
        "age": [28],
        "education": ["college"],
        "Gender": ["male"],
        "loan_duration": [30],
        "days_to_pay": [25],
    }
)

prediction = predictor.predict(sample)

print(prediction)
