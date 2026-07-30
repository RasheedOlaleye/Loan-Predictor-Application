from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import RANDOM_STATE, TEST_SIZE
from src.data.loader import load_csv
from src.data.preprocessing import (
    convert_dates,
    create_date_features,
    create_preprocessor,
    drop_columns,
    encode_target,
    fill_missing_values,
    split_features_target,
)
from src.model.evaluate import evaluate_model


def train_model(
    criterion: str = "gini",
    max_depth: int | None = 5,
    min_samples_split: int = 2,
    min_samples_leaf: int = 1,
):
    """
    Train a Decision Tree model.

    Returns
    -------
    dict
        Dictionary containing the trained model,
        predictions, evaluation metrics,
        and other useful objects.
    """

    # =====================================
    # Load Dataset
    # =====================================

    df = load_csv("data/raw/Loan_data1.csv")

    # =====================================
    # Preprocessing
    # =====================================

    df = drop_columns(df)
    df = convert_dates(df)
    df = create_date_features(df)
    df = fill_missing_values(df)

    # =====================================
    # Features & Target
    # =====================================

    X, y = split_features_target(df)

    y, label_encoder = encode_target(y)

    # =====================================
    # Train/Test Split
    # =====================================

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # =====================================
    # Preprocessor
    # =====================================

    preprocessor = create_preprocessor()

    # =====================================
    # Model
    # =====================================

    classifier = DecisionTreeClassifier(
        criterion=criterion,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        random_state=RANDOM_STATE,
    )

    # =====================================
    # Pipeline
    # =====================================

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )

    # =====================================
    # Train
    # =====================================

    pipeline.fit(X_train, y_train)

    # =====================================
    # Predict
    # =====================================

    predictions = pipeline.predict(X_test)

    # =====================================
    # Evaluate
    # =====================================

    metrics = evaluate_model(
        y_test,
        predictions,
    )

    # =====================================
    # Return Everything
    # =====================================

    return {
        "pipeline": pipeline,
        "label_encoder": label_encoder,
        "metrics": metrics,
        "predictions": predictions,
        "y_test": y_test,
        "X_test": X_test,
        "feature_names": X.columns.tolist(),
        "parameters": {
            "criterion": criterion,
            "max_depth": max_depth,
            "min_samples_split": min_samples_split,
            "min_samples_leaf": min_samples_leaf,
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
        },
    }


if __name__ == "__main__":

    result = train_model()

    print("\nTraining completed successfully.")

    print(f"Accuracy: {result['metrics']['accuracy']:.4f}")
