from pathlib import Path

import pandas as pd

from src.model.save_model import load_label_encoder, load_model


class LoanPredictor:
    """
    Prediction class for the Loan Decision Tree model.
    """

    REQUIRED_COLUMNS = [
        "Principal",
        "terms",
        "past_due_days",
        "age",
        "education",
        "Gender",
        "loan_duration",
        "days_to_pay",
    ]

    def __init__(
        self,
        model_name: str = "best_model.pkl",
        encoder_name: str = "label_encoder.pkl",  # <-- Changed here
    ):
        """
        Load the trained model and label encoder.
        """

        model_path = Path("models") / model_name
        encoder_path = Path("models") / encoder_name

        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")

        if not encoder_path.exists():
            raise FileNotFoundError(f"Label encoder not found: {encoder_path}")

        self.model = load_model(model_name)
        self.encoder = load_label_encoder(encoder_name)

    # ==========================================
    # Validate Input
    # ==========================================

    def validate(self, data: pd.DataFrame):
        """
        Ensure all required columns exist.
        """

        missing = [
            column for column in self.REQUIRED_COLUMNS if column not in data.columns
        ]

        if missing:
            raise ValueError(f"Missing required columns: {missing}")

    # ==========================================
    # Predict
    # ==========================================

    def predict(
        self,
        data: pd.DataFrame,
    ):
        """
        Predict loan status.

        Returns
        -------
        list[dict]
        """

        self.validate(data)

        predictions = self.model.predict(data)

        probabilities = self.model.predict_proba(data)

        labels = self.encoder.inverse_transform(predictions)

        results = []

        for label, probs in zip(
            labels,
            probabilities,
        ):

            probability_dict = {
                class_name: float(probability)
                for class_name, probability in zip(
                    self.encoder.classes_,
                    probs,
                )
            }

            confidence = max(probability_dict.values())

            results.append(
                {
                    "prediction": label,
                    "confidence": round(confidence, 4),
                    "probabilities": probability_dict,
                }
            )

        return results
