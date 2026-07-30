# ===========================
# Dataset Configuration
# ===========================

TARGET = "loan_status"

ID_COLUMN = "Loan_ID"

DROP_COLUMNS = [
    "Loan_ID",
    "paid_off_time",
]

DATE_COLUMNS = [
    "effective_date",
    "due_date",
]

NUMERICAL_COLUMNS = [
    "Principal",
    "terms",
    "past_due_days",
    "age",
]

CATEGORICAL_COLUMNS = [
    "education",
    "Gender",
]

RANDOM_STATE = 42

TEST_SIZE = 0.2
