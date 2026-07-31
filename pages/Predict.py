import pandas as pd
import plotly.express as px
import streamlit as st
from sidebar import sidebar
from utils.history import save_prediction

sidebar()


from utils.api import predict

st.set_page_config(
    page_title="Loan Prediction",
    page_icon="🔍",
    layout="wide",
)

st.title("🔍 Loan Prediction")
st.write(
    "Enter customer information to predict the loan repayment status."
)

st.divider()

with st.form("loan_prediction"):

    col1, col2 = st.columns(2)

    with col1:

        principal = st.number_input(
            "Principal",
            min_value=100,
            max_value=50000,
            value=1000,
            step=100,
        )

        terms = st.selectbox(
            "Loan Terms",
            [7, 15, 30],
        )

        age = st.slider(
            "Age",
            18,
            80,
            30,
        )

        past_due_days = st.number_input(
            "Past Due Days",
            min_value=0,
            value=0,
        )

    with col2:

        education = st.selectbox(
            "Education",
            [
                "High School or Below",
                "College",
                "Bechalor",
                "Master or Above",
            ],
        )

        gender = st.selectbox(
            "Gender",
            [
                "male",
                "female",
            ],
        )

        loan_duration = st.number_input(
            "Loan Duration",
            value=30,
        )

        days_to_pay = st.number_input(
            "Days To Pay",
            value=30,
        )

    submit = st.form_submit_button(
        " Predict Loan ",
        use_container_width=True,
    )

if submit:

    payload = {
        "Principal": principal,
        "terms": terms,
        "past_due_days": past_due_days,
        "age": age,
        "education": education,
        "Gender": gender,
        "loan_duration": loan_duration,
        "days_to_pay": days_to_pay,
    }

    with st.spinner("Making prediction..."):

        try:

            result = predict(payload)
            save_prediction(payload, result)

            st.divider()

            st.header("Prediction Result")

            prediction = result["prediction"]

            confidence = result["confidence"]

            if prediction == "PAIDOFF":
                st.success(f"✅ {prediction}")

            elif prediction == "COLLECTION":
                st.error(f"❌ {prediction}")

            else:
                st.warning(f"⚠ {prediction}")

            st.metric(
                "Confidence",
                f"{confidence:.2%}",
            )

            probabilities = result["probabilities"]

            df = pd.DataFrame(
                {
                    "Class": list(probabilities.keys()),
                    "Probability": list(probabilities.values()),
                }
            )

            fig = px.bar(
                df,
                x="Class",
                y="Probability",
                color="Probability",
                text_auto=".2f",
                title="Prediction Probabilities",
            )

            fig.update_layout(
                height=450,
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

            with st.expander("Prediction Details"):

                st.json(result)

        except Exception as e:

            st.error(f"Prediction failed: {e}")