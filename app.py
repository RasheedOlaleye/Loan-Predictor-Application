import streamlit as st
from sidebar import sidebar

sidebar()

st.set_page_config(
    page_title="Loan Decision Tree",
    page_icon="🌳",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🌳 Loan Decision Tree System")

st.markdown(
    """
Welcome to the **Loan Decision Tree Dashboard**.

This project demonstrates an end-to-end Machine Learning workflow:

- Data preprocessing
- Decision Tree Classification
- Hyperparameter Optimization with Optuna
- Experiment Tracking with MLflow
- REST API with FastAPI
- Interactive Dashboard with Streamlit
- Docker Containerization
"""
)

st.info(
    "Use the sidebar to navigate through the application."
)