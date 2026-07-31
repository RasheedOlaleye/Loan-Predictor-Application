import streamlit as st

from sidebar import sidebar

st.set_page_config(
    page_title="About",
    page_icon="ℹ️",
    layout="wide",
)

sidebar()

st.title("ℹ️ About This Project")

st.markdown(
    """
    End-to-End Machine Learning project for predicting customer loan repayment
    using a Decision Tree Classification model.
    """
)

st.divider()

# ============================================
# Project Overview
# ============================================

st.subheader("📌 Project Overview")

st.info(
    """
This application demonstrates a complete Machine Learning workflow,
from data preprocessing and model training to deployment and
interactive predictions.
"""
)

st.divider()

# ============================================
# Project Features
# ============================================

st.subheader("🚀 Features")

col1, col2 = st.columns(2)

with col1:

    st.success("✅ Decision Tree Classification")

    st.success("✅ Data Preprocessing Pipeline")

    st.success("✅ Hyperparameter Optimization")

    st.success("✅ Model Performance Dashboard")

    st.success("✅ FastAPI REST API")

with col2:

    st.success("✅ MLflow Experiment Tracking")

    st.success("✅ Streamlit Dashboard")

    st.success("✅ Docker Support")

    st.success("✅ Railway Deployment")

    st.success("✅ Automated Testing")

st.divider()

# ============================================
# Technology Stack
# ============================================

st.subheader("🛠 Technology Stack")

tech1, tech2, tech3 = st.columns(3)

with tech1:

    st.metric("Language", "Python")

    st.metric("Framework", "FastAPI")

    st.metric("Frontend", "Streamlit")

with tech2:

    st.metric("Model", "Decision Tree")

    st.metric("ML Library", "Scikit-Learn")

    st.metric("Optimization", "Optuna")

with tech3:

    st.metric("Experiment Tracking", "MLflow")

    st.metric("Deployment", "Railway")

    st.metric("Container", "Docker")

st.divider()

# ============================================
# Architecture
# ============================================

st.subheader("🏗 System Architecture")

st.code(
    """
Dataset
   │
   ▼
Preprocessing
   │
   ▼
Decision Tree Model
   │
   ▼
Optuna Optimization
   │
   ▼
MLflow Tracking
   │
   ▼
FastAPI
   │
   ▼
Streamlit Dashboard
""",
    language="text",
)

st.divider()

# ============================================
# Author
# ============================================

st.subheader("👨‍💻 Developer")

author1, author2 = st.columns([1, 2])

with author1:

    st.metric("Author", "Olaleye")

with author2:

    st.write(
        """
Mechanical Engineering student with an interest in Artificial Intelligence,
Machine Learning, Robotics

This project demonstrates an end-to-end Machine Learning deployment pipeline,
including model optimization, experiment tracking, API development,
containerization, testing, CI/CD, and interactive visualization.
"""
    )

st.divider()

st.caption("Loan Decision Tree Prediction System • Version 1.0")