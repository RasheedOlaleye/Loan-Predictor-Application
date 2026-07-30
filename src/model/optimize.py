import json
from pathlib import Path

import optuna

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
# Global Variables
# ==========================================

best_pipeline = None
best_label_encoder = None
best_accuracy = 0.0


# ==========================================
# Objective Function
# ==========================================


def objective(trial):
    """
    Objective function for Optuna.
    """

    global best_pipeline
    global best_label_encoder
    global best_accuracy

    # --------------------------------------
    # Hyperparameters
    # --------------------------------------

    params = {
        "criterion": trial.suggest_categorical(
            "criterion",
            ["gini", "entropy"],
        ),
        "max_depth": trial.suggest_int(
            "max_depth",
            3,
            20,
        ),
        "min_samples_split": trial.suggest_int(
            "min_samples_split",
            2,
            10,
        ),
        "min_samples_leaf": trial.suggest_int(
            "min_samples_leaf",
            1,
            5,
        ),
    }

    run_name = f"Trial_{trial.number}"

    start_run(run_name)

    try:

        # ======================================
        # Train Model
        # ======================================

        result = train_model(**params)

        pipeline = result["pipeline"]
        metrics = result["metrics"]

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

        log_parameters(result["parameters"])

        log_metrics(metrics)

        log_model(pipeline)

        log_artifact(report_path)

        log_artifact(confusion_path)

        log_artifact(
            "reports/feature_importance.csv",
        )

        log_artifact(
            "reports/feature_importance.png",
        )

        # ======================================
        # Keep Best Model
        # ======================================

        if metrics["accuracy"] > best_accuracy:

            best_accuracy = metrics["accuracy"]

            best_pipeline = pipeline

            best_label_encoder = result["label_encoder"]

        return metrics["accuracy"]

    finally:

        end_run()


# ==========================================
# Run Optimization
# ==========================================


def run_optimization():

    Path("models").mkdir(
        parents=True,
        exist_ok=True,
    )

    Path("reports").mkdir(
        parents=True,
        exist_ok=True,
    )

    study = optuna.create_study(
        direction="maximize",
        study_name="Decision Tree Optimization",
    )

    study.optimize(
        objective,
        n_trials=30,
        show_progress_bar=True,
    )

    # ======================================
    # Save Best Model
    # ======================================

    save_model(
        best_pipeline,
        "optuna_best_model.pkl",
    )

    save_label_encoder(
        best_label_encoder,
        "optuna_label_encoder.pkl",
    )

    print("\n========== DEBUG ==========")
    print("best_pipeline:", type(best_pipeline))
    print("best_label_encoder:", type(best_label_encoder))
    ("best_params:", best_params)
    print("===========================\n")

    # ======================================
    # Save Best Parameters
    # ======================================

    with open(
        "reports/optuna_best_parameters.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            study.best_params,
            f,
            indent=4,
        )

    # ======================================
    # Save Best Metrics
    # ======================================

    with open(
        "reports/optuna_best_metrics.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            {
                "accuracy": study.best_value,
            },
            f,
            indent=4,
        )

    # ======================================
    # Save Trial History
    # ======================================

    study.trials_dataframe().to_csv(
        "reports/optuna_results.csv",
        index=False,
    )

    print("\n" + "=" * 70)
    print("Optimization Complete")
    print("=" * 70)

    print(f"Best Accuracy : {study.best_value:.4f}")

    print("\nBest Parameters")

    for key, value in study.best_params.items():
        print(f"{key:<25}: {value}")

    print("\nGenerated Files")

    print("✔ models/optuna_best_model.pkl")
    print("✔ models/optuna_label_encoder.pkl")
    print("✔ reports/optuna_results.csv")
    print("✔ reports/optuna_best_parameters.json")
    print("✔ reports/optuna_best_metrics.json")


if __name__ == "__main__":
    study = run_optimization()

    print("\nBest Accuracy:")
    print(study.best_value)

    print("\nBest Parameters:")
    print(study.best_params)

    print("\nNumber of Trials:")
    print(len(study.trials))