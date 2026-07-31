import streamlit as st


def sidebar():

    with st.sidebar:

        st.title("🌳 Loan Decision Tree")

        st.success("Machine Learning Dashboard")

        st.divider()

        if st.button(
            "🏠 Home",
            use_container_width=True,
        ):
            st.switch_page("app.py")

        if st.button(
            "🔍 Prediction",
            use_container_width=True,
        ):
            st.switch_page("pages/Predict.py")

        if st.button(
            "📂 Batch Prediction",
            use_container_width=True,
        ):
            st.switch_page("pages/Batch_Prediction.py")

        if st.button(
            "📊 Model Performance",
            use_container_width=True,
        ):
            st.switch_page("pages/Model_Performance.py")

        if st.button(
            "📈 MLflow",
            use_container_width=True,
        ):
            st.switch_page("pages/MLflow.py")

        if st.button(
            "📜 Prediction History",
            use_container_width=True,
        ):
            st.switch_page("pages/Prediction_History.py")

        if st.button(
            "ℹ️ About",
            use_container_width=True,
        ):
            st.switch_page("pages/About.py")

        st.divider()

        st.subheader("System Status")

        st.success("🟢 API Online")

        st.write("🌳 Model: Decision Tree")

        st.write("📦 Version: 1.0")

        st.write("📈 Accuracy: 98%")

        st.divider()

        st.caption("Built with ❤️ using FastAPI + Streamlit")