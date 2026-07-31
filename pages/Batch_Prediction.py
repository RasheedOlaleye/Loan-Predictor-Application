import pandas as pd
import streamlit as st

from sidebar import sidebar
from utils.api import predict

sidebar()

st.title("📂 Batch Loan Prediction")

col1, col2 = st.columns([1, 5])

with col1:
    if st.button("⬅ Home"):
        st.switch_page("app.py")

st.divider()

st.write(
    "Upload a CSV file containing multiple loan applications."
)

uploaded_file = st.file_uploader(
    "Choose a CSV file",
    type=["csv"],
)

if uploaded_file:

    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")

    st.dataframe(
        df,
        use_container_width=True,
    )

    st.divider()

    if st.button(
        "🚀 Predict All",
        use_container_width=True,
        type="primary",
    ):

        predictions = []
        confidences = []

        progress_bar = st.progress(0)

        status = st.empty()

        total = len(df)

        for i, row in df.iterrows():

            status.write(
                f"Processing {i + 1} of {total}"
            )

            result = predict(
                row.to_dict()
            )

            predictions.append(
                result["prediction"]
            )

            confidences.append(
                round(
                    result["confidence"],
                    4,
                )
            )

            progress_bar.progress(
                (i + 1) / total
            )

        df["Prediction"] = predictions
        df["Confidence"] = confidences

        status.success(
            "Batch prediction completed successfully."
        )

        st.divider()

        st.subheader("Prediction Results")

        st.dataframe(
            df,
            use_container_width=True,
        )

        csv = df.to_csv(
            index=False,
        ).encode("utf-8")

        st.download_button(
            label="📥 Download Results",
            data=csv,
            file_name="loan_predictions.csv",
            mime="text/csv",
            use_container_width=True,
        )