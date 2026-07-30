from src.data.loader import load_csv
from src.data.preprocessing import (
    convert_dates,
    create_date_features,
    drop_columns,
    fill_missing_values,
)
from src.data.validation import print_validation_report, validate_dataset

df = load_csv("data/raw/loan_data1.csv")

report = validate_dataset(df)

print_validation_report(report)

print(df.columns)
df = drop_columns(df)
print(df.columns)

print(df.dtypes)
df = convert_dates(df)
print(f"DataFrame Column Data Types:\n{df.dtypes}")


d = create_date_features(df)
print(f"DataFrame Column Data Types:\n{d.dtypes}")

d = fill_missing_values(df)
print(f"Fill Missing values:\n{d.head}")
