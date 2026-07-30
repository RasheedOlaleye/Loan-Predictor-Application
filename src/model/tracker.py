import os

import mlflow
import mlflow.sklearn

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://localhost:5000",
)


def start_run(run_name: str):
    """
    Start an MLflow run.
    """

    mlflow.set_tracking_uri(TRACKING_URI)

    mlflow.set_experiment(
        "Loan Decision Tree",
    )

    mlflow.start_run(
        run_name=run_name,
    )


def log_parameters(params: dict):
    mlflow.log_params(params)


def log_metrics(metrics: dict):
    mlflow.log_metrics(metrics)


def log_model(model):
    mlflow.sklearn.log_model(
        model,
        artifact_path="decision_tree",
    )


def log_artifact(path: str):
    mlflow.log_artifact(path)


def end_run():
    mlflow.end_run()
