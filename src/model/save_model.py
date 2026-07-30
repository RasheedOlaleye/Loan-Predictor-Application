from pathlib import Path

import joblib

# ==========================================
# Paths
# ==========================================

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ==========================================
# Save Model
# ==========================================


def save_model(
    model,
    filename: str = "model.pkl",
):
    """
    Save a trained model.

    Parameters
    ----------
    model : Any
        Trained model or pipeline.

    filename : str
        Name of the file.
    """

    path = MODEL_DIR / filename

    joblib.dump(
        model,
        path,
    )

    print(f"✔ Model saved -> {path}")

    return path


# ==========================================
# Load Model
# ==========================================


def load_model(
    filename: str = "model.pkl",
):
    """
    Load a trained model.
    """

    path = MODEL_DIR / filename

    return joblib.load(path)


# ==========================================
# Save Label Encoder
# ==========================================


def save_label_encoder(
    encoder,
    filename: str = "label_encoder.pkl",
):
    """
    Save label encoder.
    """

    path = MODEL_DIR / filename

    joblib.dump(
        encoder,
        path,
    )

    print(f"✔ Label Encoder saved -> {path}")

    return path


# ==========================================
# Load Label Encoder
# ==========================================


def load_label_encoder(
    filename: str = "label_encoder.pkl",
):
    """
    Load label encoder.
    """

    path = MODEL_DIR / filename

    return joblib.load(path)
