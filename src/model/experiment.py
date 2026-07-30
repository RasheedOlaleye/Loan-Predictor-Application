import json
import time
from pathlib import Path

import pandas as pd
from sklearn.model_selection import ParameterGrid

from src.model.feature_importance import save_feature_importance
from src.model.reports import save_classification_report, save_confusion_matrix
from src.model.save_model import save_label_encoder, save_model
from src.model.tracker import (
    end_run,
    log_artifact,
    log_metrics,
    log_model,
    log_parameters,
    start_run,
)
from src.model.train import train_model

# ==========================================
# Hyperparameter Search Space
# ==========================================

PARAM_GRID = {
    "criterion": [
        "gini",
        "entropy",
    ],
    "max_depth": [
        3,
        5,
        7,
        10,
        None,
    ],
    "min_samples_split": [
        2,
        5,
        10,
    ],
    "min_samples_leaf": [
        1,
        2,
        4,
    ],
}

EXPERIMENTS = list(ParameterGrid(PARAM_GRID))


def run_experiments():
    """
    Run multiple Decision Tree experiments and
    keep the best-performing model.
    """

    Path("models").mkdir(
        parents=True,
        exist_ok=True,
    )

    Path("reports").mkdir(
        parents=True,
        exist_ok=True,
    )

    best_accuracy = 0.0
    best_pipeline = None
    best_label_encoder = None
    best_metrics = None
    best_params = None

    results = []

    print(f"\nRunning {len(EXPERIMENTS)} experiments...\n")

    for index, params in enumerate(EXPERIMENTS, start=1):

        print("=" * 70)
        print(f"Experiment {index}/{len(EXPERIMENTS)}")
        print("=" * 70)

        for key, value in params.items():
            print(f"{key:<25}: {value}")

        print()

        run_name = f"{params['criterion']}_" f"depth_{params['max_depth']}"

        start_run(run_name)

        start_time = time.perf_counter()

        try:

            # ======================================
            # Train Model
            # ======================================

            result = train_model(**params)

            pipeline = result["pipeline"]
            metrics = result["metrics"]
            label_encoder = result["label_encoder"]

            elapsed = round(
                time.perf_counter() - start_time,
                4,
            )

            # ======================================
            # Generate Reports
            # ======================================

            report_path = save_classification_report(
                result["y_test"],
                result["predictions"],
            )

            confusion_path = save_confusion_matrix(
                result["y_test"],
                result["predictions"],
            )

            save_feature_importance(
                pipeline,
            )

            # ======================================
            # MLflow Logging
            # ======================================

            log_parameters(
                result["parameters"],
            )

            log_metrics(metrics)

            log_model(
                pipeline,
            )

            log_artifact(report_path)

            log_artifact(confusion_path)

            log_artifact(
                "reports/feature_importance.csv",
            )

            log_artifact(
                "reports/feature_importance.png",
            )

            # ======================================
            # Save Experiment Results
            # ======================================

            row = {
                **params,
                **metrics,
                "training_time": elapsed,
            }

            results.append(row)

            # ======================================
            # Save Best Model
            # ======================================

            if metrics["accuracy"] > best_accuracy:

                best_accuracy = metrics["accuracy"]
                best_pipeline = pipeline
                best_label_encoder = label_encoder
                best_metrics = metrics
                best_params = params

                print("\n⭐ New Best Model Found")
                print(f"Accuracy : {best_accuracy:.4f}")

        finally:

            end_run()

    # ==========================================
    # Save Best Model
    # ==========================================

    save_model(
        best_pipeline,
        "best_model.pkl",
    )

    save_label_encoder(
        best_label_encoder,
        "best_label_encoder.pkl",
    )

    # ==========================================
    # Save Experiment History
    # ==========================================

    pd.DataFrame(results).to_csv(
        "reports/experiment_results.csv",
        index=False,
    )

    # ==========================================
    # Save Best Parameters
    # ==========================================

    with open(
        "reports/best_parameters.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            best_params,
            f,
            indent=4,
        )

    # ==========================================
    # Save Best Metrics
    # ==========================================

    with open(
        "reports/best_metrics.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            best_metrics,
            f,
            indent=4,
        )

    print("\n" + "=" * 70)
    print("Experiments Completed")
    print("=" * 70)

    print(f"Best Accuracy : {best_accuracy:.4f}")
    print(f"Best Parameters : {best_params}")

    print("\nArtifacts Saved")

    print("✔ models/best_model.pkl")
    print("✔ models/best_label_encoder.pkl")
    print("✔ reports/experiment_results.csv")
    print("✔ reports/best_parameters.json")
    print("✔ reports/best_metrics.json")


if __name__ == "__main__":
    run_experiments()
