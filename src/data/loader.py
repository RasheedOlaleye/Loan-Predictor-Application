from pathlib import Path

import pandas as pd


def load_csv(file_path: str | Path) -> pd.DataFrame:
    """
    Load a CSV file and return a pandas DataFrame.

    Args:
        file_path: Path to the CSV file.

    Returns:
        pd.DataFrame

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the CSV cannot be read.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    try:
        df = pd.read_csv(file_path)
        return df

    except Exception as e:
        raise ValueError(f"Failed to load dataset: {e}")
