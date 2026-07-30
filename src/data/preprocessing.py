import pandas as pd
from sklearn.compose import ColumnTransformer

# Column transformer help me to apply different preprocessing to different dataset
from sklearn.impute import SimpleImputer

# simple imputer fill the NAN values automatically
from sklearn.pipeline import Pipeline

# A pipeline connect several steps into one workflow
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

from src.config import (
    CATEGORICAL_COLUMNS,
    DATE_COLUMNS,
    ID_COLUMN,
    NUMERICAL_COLUMNS,
    TARGET,
)

# It convert label dataset into numbers, OneHotEncoder creates new column to represent the categorical value


def drop_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop columns that should not be used for training.
    """
    return df.drop(columns=[ID_COLUMN, "paid_off_time"])


def convert_dates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert string columns to datetime.
    """
    for column in DATE_COLUMNS:
        df[column] = pd.to_datetime(df[column])

    return df


def create_date_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create useful features from dates.
    """

    df["loan_duration"] = (df["due_date"] - df["effective_date"]).dt.days

    df["effective_month"] = df["effective_date"].dt.month

    df["effective_dayofweek"] = df["effective_date"].dt.dayofweek

    return df.drop(columns=DATE_COLUMNS)


def fill_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing values.
    """

    df["past_due_days"] = df["past_due_days"].fillna(0)

    return df


def split_features_target(df: pd.DataFrame):

    X = df.drop(columns=[TARGET])

    y = df[TARGET]

    return X, y


def encode_target(y):

    encoder = LabelEncoder()

    y = encoder.fit_transform(y)

    return y, encoder


def create_preprocessor():

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            )
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore"),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                numeric_pipeline,
                NUMERICAL_COLUMNS,
            ),
            (
                "cat",
                categorical_pipeline,
                CATEGORICAL_COLUMNS,
            ),
        ]
    )

    return preprocessor
