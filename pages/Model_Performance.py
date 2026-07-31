import json
from pathlib import Path

import streamlit as st

from sidebar import sidebar

sidebar()

st.set_page_config(
    page_title="Model Performance",
    page_icon="📊",
    layout="wide",
)

# ==========================================
# Header
# ==========================================

col1, col2 = st.columns([1, 6])

with col1:

    if st.button(
        "🏠 Home",
        use_container_width=True,
    ):
        st.switch_page("app.py")

with col2:

    st.title("📊 Model Performance")

st.success(
    "View the evaluation metrics and performance of the Decision Tree model."
)

st.divider()

# ==========================================
# Metrics
# ==========================================

metrics_file = Path("reports/best_metrics.json")

if metrics_file.exists():

    metrics = json.loads(metrics_file.read_text())

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "🎯 Accuracy",
            f"{metrics.get('accuracy',0):.2%}",
        )

    with col2:

        st.metric(
            "📌 Precision",
            f"{metrics.get('precision',0):.2%}",
        )

    with col3:

        st.metric(
            "📈 Recall",
            f"{metrics.get('recall',0):.2%}",
        )

    with col4:

        st.metric(
            "⭐ F1 Score",
            f"{metrics.get('f1_score',0):.2%}",
        )

else:

    st.error("best_metrics.json not found.")

st.divider()

# ==========================================
# Charts
# ==========================================

left, right = st.columns(2)

with left:

    st.subheader("📊 Feature Importance")

    feature_image = Path(
        "reports/feature_importance.png"
    )

    if feature_image.exists():

        st.image(
            str(feature_image),
            use_container_width=True,
        )

    else:

        st.warning("Feature importance image not found.")

with right:

    st.subheader("🎯 Confusion Matrix")

    confusion_image = Path(
        "reports/confusion_matrix.png"
    )

    if confusion_image.exists():

        st.image(
            str(confusion_image),
            use_container_width=True,
        )

    else:

        st.warning("Confusion matrix image not found.")

st.divider()

# ==========================================
# Classification Report
# ==========================================

st.subheader("📄 Classification Report")

report_file = Path(
    "reports/classification_report.txt"
)

if report_file.exists():

    st.code(
        report_file.read_text(),
        language="text",
    )

else:

    st.warning("Classification report not found.")

st.divider()

# ==========================================
# Summary
# ==========================================

st.success(
    """
### ✅ Model Summary

- Decision Tree Classifier
- Hyperparameter Optimization with Optuna
- Experiment Tracking using MLflow
- FastAPI REST API
- Streamlit Dashboard
- Dockerized Deployment
"""
)