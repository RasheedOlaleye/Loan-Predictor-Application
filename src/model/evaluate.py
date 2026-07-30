from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def evaluate_model(y_true, y_pred):
    """
    Calculate evaluation metrics for a classification model.

    Parameters
    ----------
    y_true : array-like
        Ground truth labels.

    y_pred : array-like
        Predicted labels.

    Returns
    -------
    dict
        Dictionary containing evaluation metrics.
    """

    metrics = {
        "accuracy": accuracy_score(
            y_true,
            y_pred,
        ),
        "precision": precision_score(
            y_true,
            y_pred,
            average="weighted",
        ),
        "recall": recall_score(
            y_true,
            y_pred,
            average="weighted",
        ),
        "f1": f1_score(
            y_true,
            y_pred,
            average="weighted",
        ),
    }

    print("\nEvaluation Metrics")
    print("-" * 40)

    for name, value in metrics.items():
        print(f"{name:<12}: {value:.4f}")

    return metrics
