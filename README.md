# 🌳 Loan Decision Tree Prediction System

An end-to-end Machine Learning application that predicts whether a customer will repay a loan using a Decision Tree Classifier.

The project demonstrates the complete ML lifecycle, including data preprocessing, model training, hyperparameter optimization, experiment tracking, API development, interactive visualization, containerization, testing, and deployment.

---

# 🚀 Features

- Decision Tree Classification
- Data Preprocessing Pipeline
- Hyperparameter Optimization using Optuna
- MLflow Experiment Tracking
- FastAPI REST API
- Interactive Streamlit Dashboard
- Batch Loan Prediction
- Prediction History
- Model Performance Visualization
- Feature Importance Analysis
- Docker Containerization
- Railway Deployment
- Automated Testing with Pytest
- Code Quality using Ruff, Black, and isort
- CI/CD with GitHub Actions

---

# 🏗️ Architecture

```
                    Dataset
                       │
                       ▼
             Data Validation
                       │
                       ▼
              Feature Engineering
                       │
                       ▼
           Decision Tree Training
                       │
                       ▼
      Hyperparameter Optimization
               (Optuna)
                       │
                       ▼
          MLflow Experiment Tracking
                       │
                       ▼
              Trained Model (.pkl)
                       │
        ┌──────────────┴──────────────┐
        ▼                             ▼
   FastAPI REST API            Streamlit Dashboard
        │                             │
        └──────────────┬──────────────┘
                       ▼
                   End Users
```

---

# 🛠 Tech Stack

## Machine Learning

- Scikit-Learn
- Pandas
- NumPy
- Optuna
- MLflow

## Backend

- FastAPI
- Uvicorn
- Pydantic

## Frontend

- Streamlit
- Plotly

## DevOps

- Docker
- Docker Compose
- GitHub Actions
- Railway

## Testing

- Pytest

## Code Quality

- Ruff
- Black
- isort

---

# 📂 Project Structure

```
Loan-Decision-Tree/
│
├── data/
├── models/
├── reports/
├── src/
│   ├── api/
│   ├── data/
│   ├── model/
│   └── utils/
│
├── pages/
├── streamlit_app/
├── tests/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

# ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Loan-Decision-Tree.git
```

Move into the project

```bash
cd Loan-Decision-Tree
```

Install dependencies

```bash
uv sync
```

or

```bash
pip install -r requirements.txt
```

---

# ▶️ Running Locally

## Train the model

```bash
python -m src.model.train
```

## Start FastAPI

```bash
uvicorn src.api.main:app --reload
```

Open

```
http://localhost:8000/docs
```

---

## Start Streamlit

```bash
streamlit run app.py
```

Open

```
http://localhost:8501
```

---

# 🐳 Docker

Build the containers

```bash
docker compose build
```

Run the application

```bash
docker compose up
```

Services

| Service | URL |
|----------|-----|
| FastAPI | http://localhost:8000 |
| Streamlit | http://localhost:8501 |
| MLflow | http://localhost:5000 |

---

# 📡 API Endpoints

## Health Check

```
GET /health
```

Returns API status.

---

## Predict Loan Status

```
POST /predict
```

Example Request

```json
{
    "Principal": 1000,
    "terms": 30,
    "past_due_days": 0,
    "age": 25,
    "education": "High School or Below",
    "Gender": "male",
    "loan_duration": 30,
    "days_to_pay": 30
}
```

Example Response

```json
{
    "prediction": "PAIDOFF",
    "confidence": 1.0,
    "probabilities": {
        "COLLECTION": 0,
        "COLLECTION_PAIDOFF": 0,
        "PAIDOFF": 1
    }
}
```

---

# 📊 Dashboard

The Streamlit dashboard includes

- Home
- Single Prediction
- Batch Prediction
- Model Performance
- MLflow Experiments
- Prediction History
- About

---

# 🧪 Testing

Run all tests

```bash
pytest
```

---

# 📸 Screenshots

## Home

> Add screenshot here

---

## Prediction

> Add screenshot here

---

## Batch Prediction

> Add screenshot here

---

## Model Performance

> Add screenshot here

---

## MLflow Dashboard

> Add screenshot here

---

## Prediction History

> Add screenshot here

---

# 🌍 Deployment

## Streamlit

https://rasheedolaleye-loan-predictor-application-app-egioiq.streamlit.app/Prediction_History
## FastAPI

https://loan-predictor-application-production.up.railway.app/

## MLflow

https://YOUR_MLFLOW_URL

---

# 👨‍💻 Author

**Olaleye Rasheed**

Mechanical Engineering Student

Machine Learning • AI • Robotics • Embedded Systems • 

---

# 📄 License

This project is licensed under the MIT License.