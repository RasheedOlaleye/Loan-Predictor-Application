from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)

sample = {
    "Principal": 1000,
    "terms": 30,
    "past_due_days": 0,
    "age": 25,
    "education": "High School or Below",
    "Gender": "male",
    "loan_duration": 30,
    "days_to_pay": 30,
}


def test_prediction():

    response = client.post(
        "/predict",
        json=sample,
    )

    assert response.status_code == 200

    data = response.json()

    assert "prediction" in data
    assert "confidence" in data
    assert "probabilities" in data


def test_missing_column():

    response = client.post(
        "/predict",
        json={"Principal": 1000},
    )

    assert response.status_code == 422
