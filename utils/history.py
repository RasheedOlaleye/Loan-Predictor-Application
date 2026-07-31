from datetime import datetime
from pathlib import Path

import pandas as pd

HISTORY_FILE = Path("data/prediction_history.csv")


def save_prediction(payload: dict, result: dict):
    """
    Save a prediction to the history CSV.
    """

    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)

    row = {
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        **payload,
        "Prediction": result["prediction"],
        "Confidence": result["confidence"],
    }

    df = pd.DataFrame([row])

    if HISTORY_FILE.exists():
        df.to_csv(
            HISTORY_FILE,
            mode="a",
            header=False,
            index=False,
        )
    else:
        df.to_csv(
            HISTORY_FILE,
            index=False,
        )


def get_history():
    """
    Load prediction history.
    """

    if not HISTORY_FILE.exists():
        return []

    df = pd.read_csv(HISTORY_FILE)

    return df.to_dict(orient="records")